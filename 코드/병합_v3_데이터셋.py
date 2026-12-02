#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ⑦ 합동 3DGS 데이터셋 — A 실사 · 생성 다리 · B 실사를 대리 세계 좌표 하나로 (계획 v3.7 12/06).

원칙 (계획 v3.12 '결정 — 연쇄 그림의 두 역할과 데이터 흐름')
  - 포즈는 전 구간 설계값/측정값 — 추정하지 않는다. 생성 그림 = 사양의 설계 카메라, A·B = 장면_정렬.py 의
    norm_to_spec (스케일·위쪽·이음새 프레임만으로, 실사 사진 대조로 검증). 학습은 카메라 최적화를 끈다.
  - 남는 불일치는 포즈가 아니라 화소의 문제 → 마스크로 가중 (nerfstudio mask: 0 = 손실에서 뺀다).
  - 대리 세계 좌표 (x = 길 진행, y = 왼쪽, z = 위, m). transforms.json 은 OpenGL c2w.

구역 소유권 (12/02: A 영상은 같은 길을 갔다 돌아와 A 3DGS 가 출구 앞 x ≈ 43 m 까지 실사로 덮는다)
  A 화소   학습된 A 3DGS 깊이로 되돌린 점이 x ≤ 0 + 겹침 인 것만     (출구 앞 실제 길은 다리와 충돌)
  B 화소   학습된 B 3DGS 깊이로 되돌린 점이 x ≥ L − 겹침 인 것만
  생성 화소 연쇄와 같은 깊이 일치 마스크 (MoGe·땅 축척 vs 대리 깊이, --agree 배 안 또는 둘 다 하늘) 이고,
           대리 점이 −겹침 ≤ x ≤ L + 겹침 인 것 (하늘은 남긴다)
  하늘: A·B 실사 하늘은 깊이가 멀어 구역 판정이 흔들리므로 '먼 점(> --sky-m)' 은 A·B 둘 다 버리고 하늘은
        생성 그림이 맡는다.

초기 점 (ply_file_path): A·B 는 자기 구역의 가우시안 중심(불투명도 > 0.5, 색 = SH DC), 다리는 일치 마스크
  안 대리 깊이 점 + 생성 색. 깊이 감독은 계획에 있지만 splatfacto 1.1.5 에 깊이 손실이 없어 넣지 않는다.

출력 --out (기본 ~/data/scenes_v3/M): images/ masks/ transforms.json init.ply summary.json
실행 (WSL gs 환경 — A·B 깊이를 학습된 모델로 렌더한다, GPU 사용):
  source 코드/환경.sh
  python 코드/병합_v3_데이터셋.py --gen-tag t3b_full
"""
import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SH_C0 = 0.28209479177387814


def load_mod(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def write_ply(path, xyz, rgb):
    with open(path, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(xyz), [("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = xyz, np.clip(rgb, 0, 255)
        fh.write(rec.tobytes())


def scene_frames(run, M, own, overlap, sky_m, stride_img, device):
    """학습된 장면 모델로 프레임마다 깊이를 렌더해 구역 마스크를 만든다. 반환: 프레임 목록 (사양 c2w·내부값·마스크)."""
    import torch
    from nerfstudio.utils.eval_utils import eval_setup
    cfg_path = Path(run).expanduser() / "config.yml"
    _, pipe, _, _ = eval_setup(cfg_path, test_mode="inference")
    pipe.model.eval()
    dpo = []
    for split in ("train", "val"):
        o = pipe.datamanager.dataparser.get_dataparser_outputs(split=split)
        for i, fn in enumerate(o.image_filenames):
            dpo.append((Path(fn), o.cameras[i:i + 1]))
    dpo.sort(key=lambda t: t[0].name)
    s = float(np.linalg.norm(M[:3, 0]))
    Rn = M[:3, :3] / s
    out = []
    for k, (fn, cam) in enumerate(dpo[::stride_img]):
        # 데이터 파서는 images/ (원본 해상도) 경로를 주지만 디스크에는 images_4 만 있다 → 그 크기로 카메라를 줄인다
        f4 = fn.parent.parent / "images_4" / fn.name
        fn = f4 if f4.exists() else fn
        w4 = Image.open(fn).size[0]
        if int(cam.width[0]) != w4:
            cam.rescale_output_resolution(w4 / float(cam.width[0]))
        with torch.no_grad():
            r = pipe.model.get_outputs_for_camera(cam.to(device))
        d = r["depth"][..., 0].cpu().numpy().astype(np.float64)          # z 깊이 (정규화 단위)
        acc = r.get("accumulation")
        acc = acc[..., 0].cpu().numpy() if acc is not None else np.ones_like(d)
        c2w = np.eye(4)
        c2w[:3, :] = cam.camera_to_worlds[0].cpu().numpy()
        fx, fy, cx, cy = (float(getattr(cam, k_)[0]) for k_ in ("fx", "fy", "cx", "cy"))
        H, W = d.shape
        vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
        xc = np.stack([(uu + 0.5 - cx) / fx, -(vv + 0.5 - cy) / fy, -np.ones_like(uu)], -1) * d[..., None]
        Pn = xc @ c2w[:3, :3].T + c2w[:3, 3]
        P = Pn @ M[:3, :3].T + M[:3, 3]                                    # 사양 좌표 (m)
        dist = d * s
        lo, hi = own
        m = (P[..., 0] >= lo - overlap) & (P[..., 0] <= hi + overlap) & (dist < sky_m) & (acc > 0.5)
        C = np.eye(4)
        C[:3, :3] = Rn @ c2w[:3, :3]
        C[:3, 3] = c2w[:3, 3] @ M[:3, :3].T + M[:3, 3]
        out.append({"src": fn, "c2w": C, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "w": W, "h": H, "mask": m})
    del pipe
    torch.cuda.empty_cache()
    return out


def gaussian_points(ply, M, own, overlap, n_max, rng):
    pc = load_mod("crop", "스플랫_자르기.py")
    _, props, data = pc.read_ply(Path(ply).expanduser())
    xyz = data[:, [props.index(k) for k in ("x", "y", "z")]].astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    op = 1 / (1 + np.exp(-data[:, props.index("opacity")]))
    dc = data[:, [props.index(f"f_dc_{i}") for i in range(3)]]
    keep = (op > 0.5) & (xyz[:, 0] >= own[0] - overlap) & (xyz[:, 0] <= own[1] + overlap)
    idx = np.where(keep)[0]
    if len(idx) > n_max:
        idx = rng.choice(idx, n_max, replace=False)
    return xyz[idx], (0.5 + SH_C0 * dc[idx]) * 255


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-tag", required=True, help="unity/out/kf/<태그> — 연쇄 결과 (정면 + 좌·우)")
    ap.add_argument("--side-list", default=None, help="옆 뷰를 이 selection.json 의 chosen 만 (좌우뷰_선택.py)")
    ap.add_argument("--align", default=str(ROOT / "결과/v3/대리세계/정렬.json"))
    ap.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    ap.add_argument("--renders", default=str(ROOT / "unity/out"))
    ap.add_argument("--ply-a", default="~/data/ply_v3/G_A/splat.ply")
    ap.add_argument("--ply-b", default="~/data/ply_v3/G_B/splat.ply")
    ap.add_argument("--overlap-m", type=float, default=2.0, help="구역 경계 겹침 (m)")
    ap.add_argument("--sky-m", type=float, default=150.0, help="A·B 화소 중 이보다 먼 것(하늘·먼 배경)은 뺀다 (m)")
    ap.add_argument("--agree", type=float, default=1.35)
    ap.add_argument("--stride-a", type=int, default=1, help="A 프레임 간격")
    ap.add_argument("--stride-b", type=int, default=1)
    ap.add_argument("--init-n", type=int, default=200000, help="구역마다 초기 점 최대 개수")
    ap.add_argument("--out", default="~/data/scenes_v3/M")
    ap.add_argument("--sky-masks", default="~/data/sky_v3/mask", help="신경하늘.py mask 의 A·B 하늘 마스크")
    ap.add_argument("--ground-tex", default=str(ROOT / "unity/out/ground_tex"), help="지면_텍스처.py project 의 <이름>_m.png")
    ap.add_argument("--field", default=str(ROOT / "결과/v3/필드/대리세계/field.json"))
    ap.add_argument("--sky-comp", default="화풍")
    a = ap.parse_args()

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    al = json.load(open(a.align, encoding="utf-8"))
    spec = json.load(open(a.spec, encoding="utf-8"))
    L = float(spec["terrain"]["path_x1"])
    fld = json.load(open(a.field, encoding="utf-8"))
    wsky = lambda x: float(np.interp(x, fld["x_m"], fld["w_comp_center"][a.sky_comp], left=1.0, right=0.0))
    out = Path(a.out).expanduser()
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    frames, pts, cols, stat = [], [], [], {}

    def add(name, img_src, c2w, fx, fy, cx, cy, w, h, mask, extra=None):
        ext = Path(img_src).suffix if not isinstance(img_src, np.ndarray) else ".png"
        ip, mp = f"images/{name}{ext}", f"masks/{name}.png"
        if isinstance(img_src, np.ndarray):
            Image.fromarray(img_src).save(out / ip)
        else:
            shutil.copy(img_src, out / ip)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / mp)
        fr_ = {"file_path": ip, "mask_path": mp, "transform_matrix": c2w.tolist(),
               "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": int(w), "h": int(h)}
        # 12/03 gsplat 학습기(v3_gsplat_학습.py)용 — nerfstudio 는 모르는 키라 무시한다
        for k_, v_ in (extra or {}).items():
            if isinstance(v_, np.ndarray):
                fn_ = f"extra/{name}_{k_}.png"
                (out / "extra").mkdir(exist_ok=True)
                Image.fromarray((v_ * 255).astype(np.uint8)).save(out / fn_)
                fr_[k_] = fn_
            else:
                fr_[k_] = v_
        frames.append(fr_)

    # ── A · B 실사 ──
    for sc, own, stride, ply in (("A", (-1e9, 0.0), a.stride_a, a.ply_a), ("B", (L, 1e9), a.stride_b, a.ply_b)):
        r = al["scenes"][sc]
        M = np.array(r["norm_to_spec"])
        fr = scene_frames(r["run"], M, own, a.overlap_m, a.sky_m, stride, dev)
        keep = [f_ for f_ in fr if f_["mask"].mean() > 0.05]               # 거의 다 가려진 프레임은 뺀다
        for f_ in keep:
            ex = {"world": sc, "w_sky": 1.0 if sc == "A" else 0.0}
            skp = Path(a.sky_masks).expanduser() / sc / (f_["src"].stem + ".png")   # 신경하늘.py mask 의 Mask2Former 하늘
            if skp.exists():
                ex["sky_mask"] = np.asarray(Image.open(skp)) > 127
            add(f"{sc}_{f_['src'].stem}", f_["src"], f_["c2w"], f_["fx"], f_["fy"], f_["cx"], f_["cy"], f_["w"], f_["h"], f_["mask"], ex)
        p, c = gaussian_points(ply, M, own, a.overlap_m, a.init_n, rng)
        pts.append(p)
        cols.append(c)
        stat[sc] = {"frames_rendered": len(fr), "frames_used": len(keep), "mask_mean": float(np.mean([f_["mask"].mean() for f_ in keep])),
                    "init_points": len(p)}
        print(f"{sc}: 프레임 {len(keep)}/{len(fr)} (구역 마스크 평균 {stat[sc]['mask_mean']:.0%}), 초기 점 {len(p)}", flush=True)

    # ── 생성 다리 ──
    gdir = Path(a.renders) / "kf" / a.gen_tag
    rd = Path(a.renders)
    W, H, vf = spec["intrinsics"]["width"], spec["intrinsics"]["height"], spec["intrinsics"]["vfov_deg"]
    f = (H / 2) / np.tan(np.radians(vf / 2))
    views = [dict(v, name=f"wp{v['k']:02d}") for v in spec["cameras"]] + list(spec.get("substeps", []))
    sides = list(spec.get("sides", []))
    if a.side_list:
        ch = set(json.load(open(a.side_list, encoding="utf-8"))["chosen"])
        sides = [v for v in sides if v["name"] in ch]
    views += sides
    pal = {p["name"]: np.array([p["r"], p["g"], p["b"]]) for p in spec["palette"]}
    ground = [pal[k] for k in ("earth", "sand", "path", "grass") if k in pal]
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([np.ones_like(uu), -(uu - W / 2) / f, -(vv - H / 2) / f], -1)
    ng, gm = 0, []
    for v in views:
        n = v["name"]
        ip = gdir / f"{n}.png"
        if not ip.exists():
            continue
        dp = np.fromfile(rd / f"{n}_depth.f32", "<f4").reshape(H, W)[::-1].astype(np.float64)
        seg = np.asarray(Image.open(rd / f"{n}_seg.png").convert("RGB")).astype(np.int16)
        prx_sky = dp <= 0
        mz = Path(str(ip) + ".moge.npz")
        if mz.exists():                                                    # 연쇄와 같은 일치 마스크
            z = np.load(mz)
            dm, valid = z["depth"].astype(np.float64), z["mask"]
            g_ = np.zeros((H, W), bool)
            for c in ground:
                g_ |= np.abs(seg - c).sum(-1) == 0
            g_ &= valid & (dp > 0) & (dm > 0)
            g_[: H // 2] = False
            dm = dm * (float(np.median(dp[g_] / dm[g_])) if g_.sum() > 500 else 1.0)
            img_sky = ~valid | (dm <= 0) | (dm > 300)
            ratio = np.where((dm > 0) & (dp > 0), dm / np.maximum(dp, 1e-6), 0)
            agree = (~img_sky & ~prx_sky & (np.abs(np.log(np.maximum(ratio, 1e-6))) < np.log(a.agree))) | (img_sky & prx_sky)
        else:
            agree = np.ones((H, W), bool)
        R = np.array([[np.cos(np.radians(v.get("yaw_deg", 0))), -np.sin(np.radians(v.get("yaw_deg", 0))), 0],
                      [np.sin(np.radians(v.get("yaw_deg", 0))), np.cos(np.radians(v.get("yaw_deg", 0))), 0], [0, 0, 1]])
        Cc = np.array([v["x"], v["y"], v["z"]])
        P = Cc + (rays * dp[..., None]) @ R.T
        inzone = prx_sky | ((P[..., 0] >= -a.overlap_m) & (P[..., 0] <= L + a.overlap_m))
        m = agree & inzone
        c2w = np.eye(4)                                                    # OpenGL: 열 = 오른쪽, 위, 뒤
        c2w[:3, 0] = R @ np.array([0, -1.0, 0])
        c2w[:3, 1] = np.array([0, 0, 1.0])
        c2w[:3, 2] = -(R @ np.array([1.0, 0, 0]))
        c2w[:3, 3] = Cc
        ex = {"world": "G", "w_sky": wsky(v["x"]), "sky_mask": prx_sky}
        dpath = f"extra/G_{n}_depth.npy"                                    # 대리 z 깊이 (m, 0 = 하늘)
        (out / "extra").mkdir(exist_ok=True)
        np.save(out / dpath, dp.astype(np.float16))
        ex["depth_path"] = dpath
        gt_m = Path(a.ground_tex) / f"{n}_m.png"
        if gt_m.exists():                                                   # 지면 텍스처 마스크 ∧ 일치 = 깊이 손실 자리
            ex["ground_mask"] = (np.asarray(Image.open(gt_m)) > 127) & agree
        add(f"G_{n}", ip, c2w, f, f, W / 2, H / 2, W, H, m, ex)
        img = np.asarray(Image.open(ip).convert("RGB"))
        sel = np.where((m & ~prx_sky).ravel())[0]
        if len(sel):
            sel = rng.choice(sel, min(len(sel), max(1, a.init_n // len(views))), replace=False)
            pts.append(P.reshape(-1, 3)[sel])
            cols.append(img.reshape(-1, 3)[sel].astype(np.float64))
        ng += 1
        gm.append(m.mean())
    stat["G"] = {"frames_used": ng, "mask_mean": float(np.mean(gm)) if gm else 0.0, "gen_tag": a.gen_tag, "side_list": a.side_list}
    print(f"생성: 프레임 {ng} (마스크 평균 {stat['G']['mask_mean']:.0%})", flush=True)

    xyz, rgb = np.concatenate(pts), np.concatenate(cols)
    write_ply(out / "init.ply", xyz, rgb)
    tf = {"camera_model": "OPENCV", "frames": frames, "ply_file_path": "init.ply",
          "note": "대리 세계 사양 좌표 (x 길, y 왼쪽, z 위, m). 병합_v3_데이터셋.py"}
    json.dump(tf, open(out / "transforms.json", "w"), indent=1)
    stat.update({"frames": len(frames), "init_points": len(xyz), "args": vars(a)})
    json.dump(stat, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(f"→ {out}: 프레임 {len(frames)}, 초기 점 {len(xyz)}")


if __name__ == "__main__":
    main()
