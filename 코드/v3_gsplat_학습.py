#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 12/02 리뷰 실행 순서 4 — 합동 3DGS 학습기를 splatfacto → gsplat 으로 (하늘 합성·빈 공간·깊이·이미지별 외관).

왜 (계획 '12/02 리뷰' 문제 1·2·4)
  splatfacto 1.1.5 에는 깊이 손실이 없고 하늘을 따로 둘 수 없다. 그 결과 (결과/v3/지표/run2.json, v3_지표.py):
  길 중심선에서도 지면 앞막힘 55–87 %, 통로 빈 공간 위반 19.8 % — 생성 그림끼리 안 맞는 것을 '카메라 앞 가우시안' 으로
  설명했고 (학습 뷰에서는 색이 맞아 손실에 안 잡힌다), 하늘은 유한 거리 가우시안으로 내려왔다.

한 걸음의 손실 (이미지 하나)
  색   C = A_i · C_gs + b_i + (1 − α) · sky(d, w_i)        A_i, b_i = 이미지별 외관 (단위 행렬 근처로 묶음, 렌더 때 끔)
       L1 0.8 + (1 − SSIM) 0.2, 화소 가중 = 데이터셋 마스크 (구역·일치), 하늘 화소는 --w-sky-gen (생성) / 1 (실사)
  하늘 α   하늘 화소(생성 = 대리 하늘, 실사 = Mask2Former) 에서 mean(α) · --l-sky-alpha → 하늘을 가우시안이 막지 않게
  깊이     생성 뷰의 지면 ∧ 일치 화소에서 |log z_ED − log z_대리| · --l-depth (α > 0.5 만 — 대리 나무는 거칠어 안 쓴다)
  빈 공간  생성 뷰에서 가우시안 중심을 투영해, 다리 구역(−2 ≤ x ≤ L+2) 안이고 카메라 깊이 < (1 − --margin) · 대리 깊이
           (대리 하늘이면 --free-far m 안) 인 것의 불투명도 합 / 보인 수 · --l-empty
  sky(d, w) = 신경하늘.py 의 모델 (고정, 미리 이미지마다 구워 둔다). w = 실사 A 1 · B 0 · 생성 = 필드 성분 (카메라 x).

밀도화: gsplat DefaultStrategy. 문턱은 scene_scale 배수라 --scene-scale 32 m (run2 의 스케일 0.031 = 1 단위 32 m 와 같은
  절대 문턱 — run1 의 auto-scale 실패를 되풀이하지 않는다).

출력 --out (~/data/runs_v3/gs_<태그>): splat.ply (사양 좌표 m, 표준 3DGS PLY — Unity·v3_지표.py 가 읽는다),
  dp_identity.json (v3_지표.py --dp 용), log.txt
실행 (WSL gs, setsid nohup 권장):
  source 코드/환경.sh && python 코드/v3_gsplat_학습.py --data ~/data/scenes_v3/S --tag s1
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SH_C0 = 0.28209479177387814


def read_init(path):
    with open(path, "rb") as fh:
        n = 0
        while True:
            line = fh.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        rec = np.frombuffer(fh.read(), dtype=[("p", "<f4", 3), ("c", "u1", 3)], count=n)
    return rec["p"].astype(np.float32), rec["c"].astype(np.float32) / 255


def ssim(x, y):
    import torch.nn.functional as F
    import torch
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = torch.exp(-((torch.arange(11, device=x.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    k = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda t: F.conv2d(t, k, padding=5, groups=3)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    return ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))


def save_ply(path, p):
    import torch
    with torch.no_grad():
        means = p["means"].cpu().numpy()
        sh0 = p["sh0"].cpu().numpy().reshape(len(means), -1)
        shN = p["shN"].cpu().numpy().transpose(0, 2, 1).reshape(len(means), -1)   # 채널 우선 (3DGS 표준)
        op = p["opacities"].cpu().numpy()[:, None]
        sc = p["scales"].cpu().numpy()
        q = p["quats"].cpu().numpy()
    names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(shN.shape[1])] \
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.concatenate([means, np.zeros_like(means), sh0, shN, op, sc, q], 1).astype("<f4")
    with open(path, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(data)}\n"
                  + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode())
        fh.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--scene-scale", type=float, default=32.0)
    ap.add_argument("--sh", type=int, default=3)
    ap.add_argument("--sky", default=str(ROOT / "결과/v3/하늘/sky.pt"), help="'' 이면 하늘 모델 없이 (배경 검정)")
    ap.add_argument("--w-sky-gen", type=float, default=0.3, help="생성 그림 하늘 화소의 색 손실 가중 (틀린 쪽)")
    ap.add_argument("--l-sky-alpha", type=float, default=0.1)
    ap.add_argument("--l-depth", type=float, default=0.05)
    ap.add_argument("--l-empty", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--free-far", type=float, default=60.0)
    ap.add_argument("--l-app", type=float, default=1e-3, help="이미지별 외관 변환을 단위로 묶는 세기")
    ap.add_argument("--max-gauss", type=int, default=2_500_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    torch.manual_seed(a.seed)
    dev = "cuda"
    data = Path(a.data).expanduser()
    out = Path(a.out or f"~/data/runs_v3/gs_{a.tag}").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a", encoding="utf-8")

    def say(*s):
        msg = f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in s)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    tf = json.load(open(data / "transforms.json"))
    frames = tf["frames"]
    spec = json.load(open(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json", encoding="utf-8"))
    L = float(spec["terrain"]["path_x1"])

    # 하늘 모델 (고정)
    sky_model = None
    if a.sky:
        sys.path.insert(0, str(HERE))
        import importlib.util
        s_ = importlib.util.spec_from_file_location("nsky", HERE / "신경하늘.py")
        nsky = importlib.util.module_from_spec(s_)
        s_.loader.exec_module(nsky)
        ck = torch.load(a.sky, map_location=dev)
        sky_model = nsky.build_model(**ck["cfg"]).to(dev).eval()
        sky_model.load_state_dict(ck["state"])
        for p_ in sky_model.parameters():
            p_.requires_grad_(False)

    # 이미지 적재 (CPU uint8), 하늘 렌더도 미리 구워 둔다
    I = []
    for j, f in enumerate(frames):
        img = np.asarray(Image.open(data / f["file_path"]).convert("RGB"))
        H, W = img.shape[:2]
        mask = np.asarray(Image.open(data / f["mask_path"]).convert("L")) > 127
        skym = (np.asarray(Image.open(data / f["sky_mask"]).convert("L")) > 127) if "sky_mask" in f else np.zeros((H, W), bool)
        c2w = np.array(f["transform_matrix"], np.float64)
        R = c2w[:3, :3] @ np.diag([1, -1, -1])                          # OpenGL → OpenCV
        vm = np.eye(4)
        vm[:3, :3] = R.T
        vm[:3, 3] = -R.T @ c2w[:3, 3]
        K = np.array([[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]], [0, 0, 1]])
        e = {"img": torch.from_numpy(img.copy()), "mask": torch.from_numpy(mask), "sky": torch.from_numpy(skym),
             "vm": torch.tensor(vm, dtype=torch.float32), "K": torch.tensor(K, dtype=torch.float32), "W": W, "H": H,
             "world": f.get("world", "G" if Path(f["file_path"]).name.startswith("G_") else "A"), "c2w": c2w}
        if "depth_path" in f:
            e["depth"] = torch.from_numpy(np.load(data / f["depth_path"]).astype(np.float32))
        if "ground_mask" in f:
            e["ground"] = torch.from_numpy(np.asarray(Image.open(data / f["ground_mask"]).convert("L")) > 127)
        if sky_model is not None:
            vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
            d = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
            d = d / np.linalg.norm(d, axis=-1, keepdims=True)
            d = d @ R.astype(np.float32).T                              # 세계 방향 = R · d_카메라
            with torch.no_grad():
                dt = torch.from_numpy(d.reshape(-1, 3)).to(dev)
                wv = torch.full((len(dt),), float(f.get("w_sky", 1.0 if e["world"] == "A" else 0.0)), device=dev)
                sk = torch.cat([sky_model(dt[i:i + 262144], wv[i:i + 262144]) for i in range(0, len(dt), 262144)])
            e["skyrgb"] = (sk.reshape(H, W, 3) * 255).clamp(0, 255).byte().cpu()
        I.append(e)
    nG = sum(e["world"] == "G" for e in I)
    say(f"프레임 {len(I)} (생성 {nG}), 하늘 모델 {'있음' if sky_model else '없음'}")

    # 가우시안 초기화
    pts, rgb = read_init(data / tf.get("ply_file_path", "init.ply"))
    N = len(pts)
    pt = torch.from_numpy(pts).to(dev)
    # 이웃 3 개 평균 거리로 크기 (KNN — 덩어리로 나눠 계산)
    with torch.no_grad():
        dists = []
        for i in range(0, N, 4096):
            dd = torch.cdist(pt[i:i + 4096], pt[torch.randint(0, N, (min(N, 200000),), device=dev)])
            dists.append(dd.topk(4, largest=False).values[:, 1:].mean(-1))
        dist = torch.cat(dists).clamp(0.01, 2.0)
    nsh = (a.sh + 1) ** 2
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pt),
        "scales": torch.nn.Parameter(torch.log(dist)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=dev))),
        "sh0": torch.nn.Parameter(((torch.from_numpy(rgb).to(dev) - 0.5) / SH_C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, nsh - 1, 3, device=dev)),
    })
    ss = a.scene_scale
    lrs = {"means": 1.6e-4 * ss, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.steps))
    strategy = DefaultStrategy(refine_stop_iter=min(15000, a.steps // 2), verbose=False)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=ss)
    app = torch.nn.Parameter(torch.zeros(len(I), 12, device=dev))        # 3×3 (단위 + Δ) + 치우침 3
    app_opt = torch.optim.Adam([app], lr=1e-3)
    say(f"초기 가우시안 {N}, scene_scale {ss}")

    t0 = time.time()
    order = torch.randperm(len(I)).tolist()
    stats = {"l1": 0, "sky_a": 0, "depth": 0, "empty": 0, "n": 0}
    for step in range(a.steps):
        if not order:
            order = torch.randperm(len(I)).tolist()
        j = order.pop()
        e = I[j]
        H, W = e["H"], e["W"]
        gt = e["img"].to(dev).float() / 255
        sh_deg = min(a.sh, step // 1000)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        rc, ra, info = rasterization(params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
                                     colors, e["vm"][None].to(dev), e["K"][None].to(dev), W, H, sh_degree=sh_deg,
                                     near_plane=0.05, far_plane=1e4, render_mode="RGB+ED", packed=False)
        strategy.step_pre_backward(params, opts, state, step, info)
        C = rc[0, ..., :3]
        z = rc[0, ..., 3]
        al = ra[0, ..., 0]
        A = torch.eye(3, device=dev) + app[j, :9].view(3, 3)
        C = C @ A.T + app[j, 9:]
        if "skyrgb" in e:
            C = C + (1 - al)[..., None] * (e["skyrgb"].to(dev).float() / 255)
        m = e["mask"].to(dev).float()
        sk = e["sky"].to(dev)
        if e["world"] == "G":
            wpx = torch.where(sk, torch.full_like(m, a.w_sky_gen), m)
        else:
            wpx = torch.where(sk, torch.ones_like(m), m)
        l1 = ((C - gt).abs().mean(-1) * wpx).sum() / wpx.sum().clamp_min(1)
        ss_ = ssim(C.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])[0].mean(0)
        lss = ((1 - ss_) * wpx).sum() / wpx.sum().clamp_min(1)
        loss = 0.8 * l1 + 0.2 * lss + a.l_app * app[j].pow(2).sum()
        if sk.any():
            la = al[sk].mean()
            loss = loss + a.l_sky_alpha * la
            stats["sky_a"] += la.item()
        if "ground" in e and a.l_depth > 0:
            gm = e["ground"].to(dev) & (al > 0.5)
            if gm.sum() > 100:
                zp = e["depth"].to(dev)
                ld = (torch.log(z[gm].clamp_min(0.05)) - torch.log(zp[gm].clamp_min(0.05))).abs().mean()
                loss = loss + a.l_depth * ld
                stats["depth"] += ld.item()
        if e["world"] == "G" and a.l_empty > 0 and "depth" in e:
            Rw = e["vm"][:3, :3].to(dev)
            pc = params["means"].detach() @ Rw.T + e["vm"][:3, 3].to(dev)
            K = e["K"].to(dev)
            zc = pc[:, 2]
            u = K[0, 0] * pc[:, 0] / zc.clamp_min(1e-3) + K[0, 2]
            v = K[1, 1] * pc[:, 1] / zc.clamp_min(1e-3) + K[1, 2]
            xm = params["means"][:, 0].detach()
            ins = (zc > 0.2) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & (xm >= -2) & (xm <= L + 2)
            if ins.any():
                zp = e["depth"].to(dev)[v[ins].long(), u[ins].long()]
                zi = zc[ins]
                bad = torch.where(zp > 0, zi < (1 - a.margin) * zp, zi < a.free_far)
                if bad.any():
                    op = torch.sigmoid(params["opacities"])[ins][bad]
                    le = op.sum() / ins.sum()
                    loss = loss + a.l_empty * le * 100
                    stats["empty"] += le.item()
        loss.backward()
        stats["l1"] += l1.item()
        stats["n"] += 1
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        app_opt.step()
        app_opt.zero_grad(set_to_none=True)
        mean_sched.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if len(params["means"]) > a.max_gauss and step < strategy.refine_stop_iter:
            strategy.refine_stop_iter = step                              # 메모리 상한: 밀도화를 멈춘다
            say(f"가우시안 {len(params['means'])} > 상한 → 밀도화 멈춤")
        if step % 1000 == 0 or step == a.steps - 1:
            n_ = max(stats["n"], 1)
            say(f"[{step}] L1 {stats['l1'] / n_:.4f} 하늘α {stats['sky_a'] / n_:.4f} 깊이 {stats['depth'] / n_:.4f} "
                f"빈공간 {stats['empty'] / n_:.5f} 가우시안 {len(params['means'])} ({time.time() - t0:.0f}s)")
            stats = {k: 0 for k in stats}
    save_ply(out / "splat.ply", params)
    json.dump({"transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], "scale": 1.0}, open(out / "dp_identity.json", "w"))
    json.dump({"args": vars(a), "gaussians": len(params["means"]), "minutes": (time.time() - t0) / 60}, open(out / "summary.json", "w"), indent=1)
    say(f"→ {out / 'splat.ply'} ({len(params['means'])} 가우시안, {(time.time() - t0) / 60:.0f} 분)")


if __name__ == "__main__":
    main()
