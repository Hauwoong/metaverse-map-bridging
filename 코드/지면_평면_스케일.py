#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ② 보조 — 카메라 '앞쪽' 지면에 평면을 맞춰 카메라 높이(→ 미터 스케일)를 잰다.

`지면_고도_측정.py` 는 카메라 '바로 아래' 가우시안으로 스케일을 잡는다. 그런데 걸으며
앞을 보고 찍은 영상에서 발밑은 거의 찍히지 않고, B(마른 평원)에서는 그 자리에 3DGS 가
만든 가짜 층이 있어 가로 단면이 뒤집힌 V 자로 나왔다 (평원인데 옆 4 m 가 4 m 낮다).
여기서는 여러 프레임이 반복해서 본 **카메라 앞쪽 지면**을 쓴다.

  1. 카메라를 --every 대마다 골라 3DGS 깊이를 렌더한다 (작은 해상도).
  2. 화면 아래쪽 띠(--rows, 기본 아래 45%)·가운데(--cols) 화소를 카메라 좌표 3D 점으로 편다.
     카메라에서 --dmin~--dmax 배(카메라-지면 대략 거리 단위가 아니라 정규화 단위의 깊이 분위)
     밖은 버린다.
  3. RANSAC 평면. 법선이 세계 위쪽(+z)과 --max-tilt 도 이내인 것만 지면으로 받는다 (나무·벽 거부).
  4. 카메라 원점에서 평면까지 거리 = 그 카메라의 높이(정규화 단위). 중앙값으로 스케일
     = 1.6 m / 중앙값. 평면 법선과 +z 의 각도 분포도 적는다 — 평원이면 작아야 한다.

출력: stdout 요약 + --out JSON (카메라별 높이·법선 기울기, 스케일).

실행 (gs 환경):
  source 코드/환경.sh
  python 코드/지면_평면_스케일.py --run ~/data/runs_v3/G_B/splatfacto/run1 --out 결과/v3/지면/B/plane_scale.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def ransac_plane(X, thr, iters=300, rng=np.random.default_rng(0)):
    best, best_in = None, None
    n = len(X)
    for _ in range(iters):
        p = X[rng.choice(n, 3, replace=False)]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        nrm /= ln
        d = -nrm @ p[0]
        inl = np.abs(X @ nrm + d) < thr
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (nrm, d), inl
    if best is None:
        return None, None
    Y = X[best_in]
    c = Y.mean(0)
    nrm = np.linalg.svd(Y - c)[2][-1]
    return (nrm, -nrm @ c), best_in


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--rows", type=float, default=0.45, help="화면 아래쪽 몇 할을 쓸지")
    ap.add_argument("--cols", type=float, default=0.6, help="가운데 몇 할을 쓸지")
    ap.add_argument("--max-tilt", type=float, default=25.0)
    ap.add_argument("--min-inlier", type=float, default=0.4)
    ap.add_argument("--cam-height", type=float, default=1.6)
    a = ap.parse_args()

    from nerfstudio.utils.eval_utils import eval_setup
    _, pipe, _, _ = eval_setup(Path(a.run).expanduser() / "config.yml", test_mode="inference")
    model = pipe.model.eval()
    dev = next(model.parameters()).device
    cams = pipe.datamanager.train_dataset.cameras
    cams.rescale_output_resolution(a.width / float(cams.width[0]))
    W, H = int(cams.width[0]), int(cams.height[0])
    up = cams.camera_to_worlds[:, :3, 1].mean(0).numpy()
    up /= np.linalg.norm(up)

    v0 = int(H * (1 - a.rows))
    u0, u1 = int(W * (1 - a.cols) / 2), int(W * (1 + a.cols) / 2)
    vv, uu = np.mgrid[v0:H, u0:u1]
    rows = []
    for i in range(0, len(cams), a.every):
        cam = cams[i:i + 1].to(dev)
        with torch.no_grad():
            o = model.get_outputs_for_camera(cam)
        dep = np.squeeze(o["depth"].cpu().numpy())[v0:H, u0:u1]
        fx, fy, cx, cy = (float(cams.fx[i]), float(cams.fy[i]), float(cams.cx[i]), float(cams.cy[i]))
        x = (uu - cx) / fx * dep
        y = -(vv - cy) / fy * dep                                   # OpenGL 카메라: y 위, -z 앞
        X = np.stack([x, y, -dep], -1).reshape(-1, 3)
        dd = dep.ravel()
        ok = np.isfinite(dd) & (dd > 0)
        lo, hi = np.percentile(dd[ok], [5, 95])
        X = X[ok & (dd >= lo) & (dd <= hi)]
        if len(X) < 200:
            continue
        Rw = cams.camera_to_worlds[i, :3, :3].numpy()
        Xw = X @ Rw.T                                               # 회전만 (원점 = 카메라)
        plane, inl = ransac_plane(Xw, thr=0.02 * np.median(np.linalg.norm(Xw, axis=1)))
        if plane is None:
            continue
        nrm, d = plane
        if nrm @ up < 0:
            nrm, d = -nrm, -d
        tilt = float(np.degrees(np.arccos(np.clip(nrm @ up, -1, 1))))
        frac = float(inl.mean())
        h = float(abs(d))                                           # 원점(카메라)~평면 거리
        good = tilt <= a.max_tilt and frac >= a.min_inlier and d > 0  # 평면이 카메라 '아래'
        rows.append({"cam": i, "h": h, "d": float(d), "tilt": tilt, "inlier": frac, "good": bool(good)})

    if not any(r["good"] for r in rows):
        import collections
        print("채택 0 — 거부 사유 분포:")
        print("  tilt 중앙/10%/90%:", np.percentile([r["tilt"] for r in rows], [50, 10, 90]).round(1))
        print("  inlier 중앙:", round(float(np.median([r["inlier"] for r in rows])), 2))
        print("  d>0 비율:", np.mean([r["d"] > 0 for r in rows]).round(2))
        raise SystemExit(1)
    hs = np.array([r["h"] for r in rows if r["good"]])
    tl = np.array([r["tilt"] for r in rows if r["good"]])
    scale = a.cam_height / float(np.median(hs))
    res = {"run": a.run, "n_cams": len(rows), "n_good": int(len(hs)), "scale_m_per_unit": scale,
           "h_units": {"median": float(np.median(hs)), "p10": float(np.percentile(hs, 10)), "p90": float(np.percentile(hs, 90))},
           "cam_height_m_spread": {"p10": float(np.percentile(hs, 10) * scale), "p90": float(np.percentile(hs, 90) * scale)},
           "plane_tilt_deg": {"median": float(np.median(tl)), "p90": float(np.percentile(tl, 90))},
           "cams": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"카메라 {len(rows)}대 중 지면 평면 채택 {len(hs)}대")
    print(f"스케일 {scale:.3f} m/단위 (카메라 높이 10~90%: {res['cam_height_m_spread']['p10']:.2f}~{res['cam_height_m_spread']['p90']:.2f} m)")
    print(f"평면 기울기 중앙 {res['plane_tilt_deg']['median']:.1f}°, 90% {res['plane_tilt_deg']['p90']:.1f}°")


if __name__ == "__main__":
    main()
