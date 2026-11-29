#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 가설 R4 — 인접 키프레임이 '같은 세계' 를 그렸는가 (기하로 옮겨 겹쳐 본다).

키프레임은 웨이포인트마다 따로 샘플링된다. 대리 세계는 거친 배치만, IP-Adapter 는 분위기만 공유한다.
LTX 연결·3DGS 복원은 키프레임끼리 같은 3D 세계일 때만 된다 (v2 의 '섞기'·등록 실패).

방법 (proxy 모드)
  k 의 대리 세계 깊이(m)와 알고 있는 카메라로 k 의 화소를 3D 로 올리고 k+1 로 투영한다.
  k+1 의 대리 깊이와 5% 안에서 맞는 점만 (가림 제거) → k+1 키프레임을 k 시점으로 옮긴다.
  겹친 영역에서 국소 ZNCC(회색조, 15 px 창) — 같은 세계면 높다.
  하한: 옮기지 않고 그대로 비교. 대리 세계 자체(분할 렌더)로도 같은 측정 → 기하 자체의 일관성 확인용.
기준 (real 모드)
  실제 A 영상에서 비슷한 거리만큼 떨어진 프레임 쌍을 A 3DGS 깊이로 똑같이 옮긴다 → '진짜 같은 세계' 의 값.

실행 (gs 환경 — cv2·nerfstudio):
  python 코드/키프레임_일관성.py proxy --tags text,text_cn05,ipa_cn05
  python 코드/키프레임_일관성.py real --run ~/data/runs_v3/G_A/splatfacto/run2 --gaps 5,20
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def local_zncc(a, b, mask, win=15):
    k = (win, win)
    ma, mb = cv2.blur(a, k), cv2.blur(b, k)
    va = cv2.blur(a * a, k) - ma * ma
    vb = cv2.blur(b * b, k) - mb * mb
    z = (cv2.blur(a * b, k) - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-6))
    good = mask & (va > 1e-4) & (vb > 1e-4)
    return float(z[good].mean()) if good.sum() > 1000 else float("nan")


def gray(path_or_arr, size=None):
    im = cv2.imread(str(path_or_arr)) if not isinstance(path_or_arr, np.ndarray) else path_or_arr
    if size:
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def warp_pair(dep_i, dep_j, Ki, Kj, cam_i, cam_j, to_world, to_cam, img_j, tol=0.05):
    """i 의 깊이로 i 화소를 j 에 투영, j 깊이로 가림 제거, j 이미지를 i 시점으로 옮긴다."""
    H, W = dep_i.shape
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    d = dep_i
    ok = d > 0
    P = to_world(cam_i, uu, vv, d, Ki)                              # (H,W,3)
    u2, v2, z2 = to_cam(cam_j, P, Kj)
    inb = ok & (z2 > 0) & (u2 >= 0) & (u2 < W - 1) & (v2 >= 0) & (v2 < H - 1)
    dj = cv2.remap(dep_j.astype(np.float32), u2.astype(np.float32), v2.astype(np.float32), cv2.INTER_NEAREST)
    vis = inb & (np.abs(dj - z2) < tol * z2)
    wj = cv2.remap(img_j, u2.astype(np.float32), v2.astype(np.float32), cv2.INTER_LINEAR)
    return wj, vis


# ── 대리 세계 (사양 좌표: x 앞, y 왼쪽, z 위; 카메라 yaw/pitch 0) ──
def proxy_mode(a):
    spec = json.load(open(a.spec, encoding="utf-8"))
    R = json.load(open(Path(a.renders) / "renders.json"))
    W, H = R["width"], R["height"]
    fy = (H / 2) / np.tan(np.radians(R["vfov_deg"] / 2))
    K = (fy, fy, W / 2, H / 2)
    views = []
    for c in sorted(spec["cameras"], key=lambda c: c["k"]):
        views.append((f"wp{c['k']:02d}", c))
        if a.substeps:      # 중간 걸음 연쇄: 웨이포인트 사이 카메라까지 이웃 쌍으로 잰다 (≈2 m)
            views += [(s_["name"], s_) for s_ in spec.get("substeps", []) if s_["k0"] == c["k"]]
    cams = {n: np.array([c["x"], c["y"], c["z"]]) for n, c in views}
    fwd, right, down = np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, -1.0])

    def to_world(C, uu, vv, d, K):
        fx, fy_, cx, cy = K
        xc, yc = (uu - cx) / fx * d, (vv - cy) / fy_ * d
        return C + d[..., None] * fwd + xc[..., None] * right + yc[..., None] * down

    def to_cam(C, P, K):
        fx, fy_, cx, cy = K
        rel = P - C
        z = rel @ fwd
        return fx * (rel @ right) / np.maximum(z, 1e-6) + cx, fy_ * (rel @ down) / np.maximum(z, 1e-6) + cy, z

    def dep(k):
        return np.fromfile(Path(a.renders) / f"{k}_depth.f32", dtype="<f4").reshape(H, W)[::-1]

    ks = [n for n, _ in views]
    rows = []
    for tag in ["proxy"] + a.tags.split(","):
        for k0, k1 in zip(ks[:-1], ks[1:]):
            if tag == "proxy":
                ii, jj = (Path(a.renders) / f"{k0}_seg.png", Path(a.renders) / f"{k1}_seg.png")
            else:
                ii, jj = (Path(a.renders) / "kf" / tag / f"{k0}.png", Path(a.renders) / "kf" / tag / f"{k1}.png")
            gi, gj = gray(ii, (W, H)), gray(jj, (W, H))
            wj, vis = warp_pair(dep(k0), dep(k1), K, K, cams[k0], cams[k1], to_world, to_cam, gj)
            z_w = local_zncc(gi, wj, vis)
            z_0 = local_zncc(gi, gj, vis)
            dist = float(np.linalg.norm(cams[k1] - cams[k0]))
            rows.append({"tag": tag, "pair": f"{k0}-{k1}", "dist_m": dist, "overlap": float(vis.mean()),
                         "zncc_warp": z_w, "zncc_nowarp": z_0})
    out = Path(a.renders) / "kf" / ("consistency_sub.json" if a.substeps else "consistency.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)
    for tag in dict.fromkeys(r["tag"] for r in rows):
        rs = [r for r in rows if r["tag"] == tag]
        print(f"### {tag}: 평균 ZNCC 옮김 {np.nanmean([r['zncc_warp'] for r in rs]):.3f} / 안 옮김 {np.nanmean([r['zncc_nowarp'] for r in rs]):.3f}")
        print("   " + " | ".join(f"{r['pair'].replace('wp', '')} {r['dist_m']:.0f}m 겹침{r['overlap']:.0%} {r['zncc_warp']:.2f}/{r['zncc_nowarp']:.2f}" for r in rs))
    print("→", out)


# ── 실제 A 영상 (nerfstudio 정규화 좌표, OpenGL 카메라) ──
def real_mode(a):
    import torch
    from nerfstudio.utils.eval_utils import eval_setup
    _, pipe, _, _ = eval_setup(Path(a.run).expanduser() / "config.yml", test_mode="inference")
    model = pipe.model.eval()
    dev = next(model.parameters()).device
    ds = pipe.datamanager.train_dataset
    cams = ds.cameras
    cams.rescale_output_resolution(960 / float(cams.width[0]))
    W, H = int(cams.width[0]), int(cams.height[0])
    dpj = json.load(open(Path(a.run).expanduser() / "dataparser_transforms.json"))
    scale_m = json.load(open(a.scale_json))["scale_m_per_unit"]
    c2w = cams.camera_to_worlds.numpy().astype(np.float64)

    def K_of(i):
        return float(cams.fx[i]), float(cams.fy[i]), float(cams.cx[i]), float(cams.cy[i])

    def render_depth(i):
        with torch.no_grad():
            o = model.get_outputs_for_camera(cams[i:i + 1].to(dev))
        return np.squeeze(o["depth"].cpu().numpy()).astype(np.float64)

    def real_img(i):
        f = Path(ds.image_filenames[i])
        g = f.parent.parent / "images_4" / f.name
        im = cv2.resize(cv2.imread(str(g)), (W, H), interpolation=cv2.INTER_AREA)
        fx, fy, cx, cy = K_of(i)
        dp = cams.distortion_params[i].numpy()
        Kc = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        return cv2.undistort(im, Kc, np.array([dp[0], dp[1], dp[4], dp[5], dp[2]]))

    def to_world(M, uu, vv, d, K):
        fx, fy, cx, cy = K
        Xc = np.stack([(uu - cx) / fx * d, -(vv - cy) / fy * d, -d], -1)
        return Xc @ M[:3, :3].T + M[:3, 3]

    def to_cam(M, P, K):
        fx, fy, cx, cy = K
        Xc = (P - M[:3, 3]) @ M[:3, :3]
        z = -Xc[..., 2]
        return fx * Xc[..., 0] / np.maximum(z, 1e-6) + cx, -fy * Xc[..., 1] / np.maximum(z, 1e-6) + cy, z

    rows = []
    for gap in [int(g) for g in a.gaps.split(",")]:
        for i in range(10, len(cams) - gap, max(1, (len(cams) - gap) // 8)):
            j = i + gap
            gi, gj = gray(real_img(i)), gray(real_img(j))
            wj, vis = warp_pair(render_depth(i), render_depth(j), K_of(i), K_of(j), c2w[i], c2w[j], to_world, to_cam, gj)
            dist = float(np.linalg.norm(c2w[j][:3, 3] - c2w[i][:3, 3])) * scale_m
            rows.append({"gap": gap, "i": i, "dist_m": dist, "overlap": float(vis.mean()),
                         "zncc_warp": local_zncc(gi, wj, vis), "zncc_nowarp": local_zncc(gi, gj, vis)})
    for gap in [int(g) for g in a.gaps.split(",")]:
        rs = [r for r in rows if r["gap"] == gap]
        print(f"### 실제 A, 간격 {gap}프레임 (평균 {np.mean([r['dist_m'] for r in rs]):.1f} m): "
              f"ZNCC 옮김 {np.nanmean([r['zncc_warp'] for r in rs]):.3f} / 안 옮김 {np.nanmean([r['zncc_nowarp'] for r in rs]):.3f}, "
              f"겹침 {np.mean([r['overlap'] for r in rs]):.0%}")
    json.dump(rows, open(a.out, "w", encoding="utf-8"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("proxy")
    p.add_argument("--renders", default="unity/out")
    p.add_argument("--spec", default="unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json")
    p.add_argument("--tags", default="text,text_cn05,ipa_cn05")
    p.add_argument("--substeps", action="store_true", help="중간 걸음 카메라까지 이웃 쌍으로 (키프레임_연쇄.py --substeps 결과용)")
    r = sub.add_parser("real")
    r.add_argument("--run", required=True)
    r.add_argument("--scale-json", default="결과/v3/지면/A/sweep_scale.json")
    r.add_argument("--gaps", default="5,20")
    r.add_argument("--out", default="unity/out/kf/consistency_real_A.json")
    a = ap.parse_args()
    proxy_mode(a) if a.mode == "proxy" else real_mode(a)


if __name__ == "__main__":
    main()
