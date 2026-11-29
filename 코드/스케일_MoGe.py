#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ② 스케일 — MoGe-2 미터 점지도로 B 의 미터 스케일을 잰다 (A 로 먼저 검증).

배경 (11/29): B 는 카메라 높이 1.6 m 가정에 기대는 방법(3DGS 발밑·앞쪽 평면, SfM 지면 평면)이
모두 실패했고, Depth Anything V2 Metric 의 깊이 비율은 A 에서 정답(32.0)보다 64% 커서 탈락했다.
MoGe-2 는 사진 한 장에서 미터 단위 3D 점지도를 낸다. 알고 있는 화각(fov_x)을 넣어 준다.

두 가지를 잰다
  (나) 스케일  = median( MoGe 미터 깊이(SfM 점이 투영된 화소) / SfM 점의 카메라 깊이(저장 단위) )
               → 정규화 단위로는 dataparser scale 로 나눈다.
  (가) 검증    = 프레임마다 MoGe 점지도의 화면 아래쪽에 RANSAC 평면 → 카메라~평면 거리(m).
               평면 법선은 세계 위쪽(카메라 위쪽 축 평균)을 이 카메라 좌표로 옮긴 것과
               --max-tilt 도 이내일 때만 받는다. 1.4~1.7 m 근처면 MoGe 의 미터 값이 이 장면에서
               맞다는 근거가 된다 (가정이 아니라 측정으로 '사람이 들고 찍었다' 를 확인).
  둘을 묶은 셋째 추정: (가) 의 카메라 높이(m) 를 SfM 의 카메라 높이(단위)로 나누는 것은
  B 의 SfM 지면이 약해 쓰지 않는다.

실행 (~/venv/moge — gs 의 torch 를 빌린 별도 venv):
  ~/venv/moge/bin/python 코드/스케일_MoGe.py --run ~/data/runs_v3/G_A/splatfacto/run2 \
      --data ~/data/dl3dv/4K/1dd87b9e... --out 결과/v3/지면/A/moge_scale.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL = "Ruicheng/moge-2-vitl-normal"


def read_ply_xyz(path):
    with open(path, "rb") as fh:
        n = None
        while True:
            line = fh.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        rec = np.frombuffer(fh.read(n * 15), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                                      ("r", "u1"), ("g", "u1"), ("b", "u1")])
    return np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64)


def ransac_plane(X, thr, iters=200, rng=np.random.default_rng(0)):
    best_in = None
    for _ in range(iters):
        p = X[rng.choice(len(X), 3, replace=False)]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        nrm /= ln
        inl = np.abs((X - p[0]) @ nrm) < thr
        if best_in is None or inl.sum() > best_in.sum():
            best_in = inl
    Y = X[best_in]
    c = Y.mean(0)
    return np.linalg.svd(Y - c)[2][-1], c, best_in


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="dataparser_transforms.json 이 있는 run (정규화 단위 환산용)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--dmin", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=60.0)
    ap.add_argument("--rows", type=float, default=0.4, help="지면 평면: 화면 아래쪽 비율")
    ap.add_argument("--max-tilt", type=float, default=15.0)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    run, data = Path(a.run).expanduser(), Path(a.data).expanduser()
    tf = json.load(open(data / "transforms.json"))
    dp = json.load(open(run / "dataparser_transforms.json"))
    X = read_ply_xyz(data / tf["ply_file_path"])                    # 저장 좌표 (transforms.json 과 같다)
    Xh = np.c_[X, np.ones(len(X))]

    from moge.model.v2 import MoGeModel
    net = MoGeModel.from_pretrained(a.model).cuda().eval()

    frames = sorted(tf["frames"], key=lambda f: f["file_path"])
    up_w = np.mean([np.array(f["transform_matrix"])[:3, 1] for f in frames], 0)
    up_w /= np.linalg.norm(up_w)
    ratios, heights, per = [], [], []
    for f in frames[:: a.every]:
        img = Image.open(data / "images_4" / Path(f["file_path"]).name).convert("RGB")
        W, H = img.size
        sx = W / tf["w"]
        fx, fy, cx, cy = tf["fl_x"] * sx, tf["fl_y"] * sx, tf["cx"] * sx, tf["cy"] * sx
        fov_x = math.degrees(2 * math.atan(W / (2 * fx)))
        t = torch.tensor(np.asarray(img) / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
        with torch.no_grad():
            o = net.infer(t, fov_x=fov_x)
        pts = o["points"].cpu().numpy()                             # (H,W,3) OpenCV 카메라, m
        msk = o["mask"].cpu().numpy().astype(bool)
        dep = o["depth"].cpu().numpy()

        # (나) SfM 깊이 비율
        c2w = np.array(f["transform_matrix"])
        Xc = (Xh @ np.linalg.inv(c2w).T)[:, :3]                     # OpenGL 카메라: -z 앞
        z = -Xc[:, 2]
        ok = z > 1e-6
        u = fx * Xc[ok, 0] / z[ok] + cx
        v = -fy * Xc[ok, 1] / z[ok] + cy
        zi = z[ok]
        inb = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        ui, vi, zi = np.round(u[inb]).astype(int), np.round(v[inb]).astype(int), zi[inb]
        d = dep[vi, ui]
        m = msk[vi, ui] & np.isfinite(d) & (d > a.dmin) & (d < a.dmax)
        rec = {"frame": Path(f["file_path"]).name, "n_pts": int(m.sum())}
        if m.sum() >= 20:
            r = d[m] / zi[m]
            ratios.append(r)
            rec["ratio_median"] = float(np.median(r))

        # (가) 카메라 높이
        R = c2w[:3, :3]
        up_gl = R.T @ up_w                                          # OpenGL 카메라 좌표의 위쪽
        up_cv = np.array([up_gl[0], -up_gl[1], -up_gl[2]])          # OpenCV 카메라 좌표
        v0 = int(H * (1 - a.rows))
        P = pts[v0:][msk[v0:]]
        P = P[np.isfinite(P).all(1)]
        if len(P) > 500:
            P = P[np.random.default_rng(0).choice(len(P), min(len(P), 20000), replace=False)]
            nrm, c, inl = ransac_plane(P, thr=0.05)
            if nrm @ up_cv < 0:
                nrm = -nrm
            tilt = float(np.degrees(np.arccos(np.clip(nrm @ up_cv, -1, 1))))
            h = float(-(c @ nrm))                                   # 원점(카메라)이 평면 위면 양수
            rec |= {"plane_tilt": tilt, "plane_inlier": float(inl.mean()), "cam_height_m": h}
            if tilt <= a.max_tilt and inl.mean() >= 0.4 and h > 0:
                heights.append(h)
        per.append(rec)

    r = np.concatenate(ratios)
    pf = np.array([p["ratio_median"] for p in per if "ratio_median" in p])
    s_saved = float(np.median(r))
    scale = s_saved / float(dp["scale"])
    hs = np.array(heights)
    res = {"run": str(run), "model": a.model, "frames": len(per), "n_pairs": int(len(r)),
           "scale_m_per_unit": scale,
           "frame_ratio_p10_p90_m_per_unit": [float(np.percentile(pf, 10) / dp["scale"]), float(np.percentile(pf, 90) / dp["scale"])],
           "cam_height_m": None if not len(hs) else {"n": int(len(hs)), "median": float(np.median(hs)),
                                                      "p10": float(np.percentile(hs, 10)), "p90": float(np.percentile(hs, 90))},
           "per_frame": per}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"프레임 {len(per)}장, 점-화소 쌍 {len(r)}개")
    print(f"(나) 스케일 {scale:.3f} m/단위 (프레임별 중앙값 10~90%: {res['frame_ratio_p10_p90_m_per_unit'][0]:.2f}~{res['frame_ratio_p10_p90_m_per_unit'][1]:.2f})")
    if len(hs):
        print(f"(가) 카메라 높이 {np.median(hs):.2f} m (10~90%: {np.percentile(hs, 10):.2f}~{np.percentile(hs, 90):.2f}, 평면 채택 {len(hs)}/{len(per)})")
    else:
        print("(가) 지면 평면 채택 0")


if __name__ == "__main__":
    main()
