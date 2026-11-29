#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ② 스케일 — SfM 점(3DGS 와 무관한 기하)으로 카메라 높이를 재고, 걷는 속도로 따로 확인한다.

🔴 왜 (11/29): 3DGS 로 스케일을 재는 두 방법이 B 에서 4배 넘게 어긋났다 (발밑 가우시안
   9.5 vs 앞쪽 지면 평면 40.4 m/단위). B 의 땅은 run2(SfM 초기화)에서도 깊이가 잡티투성이다
   — 무늬가 잘고 반복되는 마른 풀에서 3DGS 가 기하를 제대로 못 세운다. 반면 SfM 점은 여러
   장에서 기하적으로 검증된 점이다 (B 재삼각측량: 재투영 1.46 px, 트랙 길이 29).

방법
  1. sparse_pc.ply(transforms 좌표)를 학습 때와 같은 dataparser 변환·스케일로 nerfstudio
     정규화 좌표로 옮긴다 (렌더·가우시안과 같은 좌표).
  2. 위쪽 = 카메라 위쪽 축 평균 → +z.
  3. 카메라마다 수평 거리 [--rmin, --rmax] 걸음(프레임 간격 중앙값의 배수) 안, 카메라보다
     낮은 SfM 점에 RANSAC 평면을 맞춘다. 법선이 위쪽과 --max-tilt 도 이내일 때만 지면으로
     받고, 카메라~평면 거리를 그 카메라의 높이(정규화 단위)로 쓴다.
  4. 스케일 = 1.6 m / 높이 중앙값.
  5. 확인: 포즈 있는 첫·끝 프레임 번호와 --duration(영상 길이 s)·사진 수로 그 구간의 시간을
     구하고, 경로 수평 길이 × 스케일 / 시간 = 걷는 속도. 보통 걸음 0.6~1.5 m/s 면 그럴듯하다.

실행 (gs 환경):
  python 코드/지면_SfM_스케일.py --run ~/data/runs_v3/G_B/splatfacto/run2 --duration 61.25 \
      --out 결과/v3/지면/B/sfm_scale.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree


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


def ransac_plane(X, thr, iters=300, rng=np.random.default_rng(0)):
    best, best_in = None, None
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
    if best_in is None or best_in.sum() < 3:
        return None, None
    Y = X[best_in]
    c = Y.mean(0)
    nrm = np.linalg.svd(Y - c)[2][-1]
    return (nrm, c), best_in


def ply_ground_normal(data_dir, c2w_saved, frac=0.6):
    """저장 좌표(transforms.json)에서 SfM 점의 지면 평면 법선(위쪽, 단위벡터)과 채택률을 낸다.

    🔴 '위쪽 = 카메라 위쪽 축 평균' 은 카메라가 체계적으로 위나 아래를 보는 촬영에서 기운다.
       B(207 해변)는 건물을 올려다본 프레임이 많아 11.4° 기울었고, 그 위쪽으로 재면 평지 해변이
       −5.9° 내리막으로 보였다 (SfM 평면 기준으로는 −0.2°). 반대로 A(비탈길)는 지면 전체가
       평면이 아니어서(채택 67%) 이 법선은 비탈의 기울기다 — A 는 카메라 위쪽 평균을 쓴다.
    """
    tf = json.load(open(Path(data_dir) / "transforms.json"))
    X = read_ply_xyz(Path(data_dir) / tf["ply_file_path"])
    C = c2w_saved[:, :3, 3]
    up0 = c2w_saved[:, :3, 1].mean(0)
    up0 /= np.linalg.norm(up0)
    ext = float(np.ptp(C, 0).max())
    dist = cKDTree(C).query(X)[0]
    below = (X - C.mean(0)) @ up0 < np.median((C - C.mean(0)) @ up0)
    P = X[(dist < frac * ext) & below]
    (n, _c), inl = ransac_plane(P, thr=0.01 * ext, iters=500)
    if n @ up0 < 0:
        n = -n
    return n, float(inl.mean()), float(np.degrees(np.arccos(np.clip(n @ up0, -1, 1))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, default=None, help="원본 영상 길이 (s) — 걷는 속도 확인용")
    ap.add_argument("--rmin", type=float, default=2.0, help="걸음 배수")
    ap.add_argument("--rmax", type=float, default=25.0, help="걸음 배수")
    ap.add_argument("--max-tilt", type=float, default=20.0)
    ap.add_argument("--min-pts", type=int, default=25)
    ap.add_argument("--cam-height", type=float, default=1.6)
    a = ap.parse_args()
    run = Path(a.run).expanduser()

    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from importlib import import_module
    G = import_module("지면_고도_측정")
    c2w, names, cfg = G.load_poses(run)
    data = Path(cfg.pipeline.datamanager.data)
    tf = json.load(open(data / "transforms.json"))
    dp = json.load(open(run / "dataparser_transforms.json"))
    # 🔴 dataparser_transforms.json 의 "transform" 은 transform_matrix @ applied_transform —
    #    '원본(COLMAP) 좌표 → 정규화 좌표' 다. ply 는 이미 applied_transform 을 적용한
    #    transforms.json 좌표이므로 applied_transform 을 먼저 되돌려야 한다. 안 되돌리면 같은
    #    변환을 두 번 곱한다 (11/29: 점이 카메라에서 수십 단위 떨어졌다. 앞서 transforms.json
    #    포즈를 손으로 읽다가 위쪽이 97° 틀렸던 것도 같은 원인).
    #    학습 자체는 nerfstudio 가 ply 에 transform_matrix 만 곱하므로 올바르게 초기화됐다.
    T = np.eye(4)
    T[:3, :4] = np.array(dp["transform"])
    Ap = np.eye(4)
    if "applied_transform" in tf:
        Ap[:3, :4] = np.array(tf["applied_transform"])
    X = read_ply_xyz(data / tf["ply_file_path"])
    X = (np.c_[X, np.ones(len(X))] @ (T @ np.linalg.inv(Ap)).T)[:, :3] * float(dp["scale"])

    up = c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    R = G.rot_to_z(up)
    P = c2w[:, :3, 3] @ R.T
    X = X @ R.T
    step = float(np.median(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)))
    tree = cKDTree(X[:, :2])
    print(f"SfM 점 {len(X)}개, 카메라 {len(P)}대, 걸음 {step:.4f} 단위")

    hs, tilts = [], []
    for p in P:
        idx = tree.query_ball_point(p[:2], a.rmax * step)
        if not idx:
            continue
        Q = X[idx]
        d = np.linalg.norm(Q[:, :2] - p[:2], axis=1)
        Q = Q[(d >= a.rmin * step) & (Q[:, 2] < p[2])]
        if len(Q) < a.min_pts:
            continue
        plane, inl = ransac_plane(Q, thr=0.15 * step * a.rmax / 10)
        if plane is None:
            continue
        nrm, c = plane
        if nrm[2] < 0:
            nrm = -nrm
        tilt = float(np.degrees(np.arccos(np.clip(nrm[2], -1, 1))))
        if tilt > a.max_tilt or inl.mean() < 0.3:
            continue
        hs.append(float((p - c) @ nrm))
        tilts.append(tilt)
    hs, tilts = np.array(hs), np.array(tilts)
    hs = hs[hs > 0]
    scale = a.cam_height / float(np.median(hs))
    s_len = float(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum()) * scale
    print(f"지면 평면 채택 {len(hs)}/{len(P)}대, 기울기 중앙 {np.median(tilts):.1f}°")
    print(f"스케일 {scale:.3f} m/단위 (카메라 높이 10~90%: {np.percentile(hs, 10) * scale:.2f}~{np.percentile(hs, 90) * scale:.2f} m)")

    res = {"run": str(run), "n_sfm": len(X), "n_cams": len(P), "n_good": int(len(hs)),
           "scale_m_per_unit": scale, "plane_tilt_deg_median": float(np.median(tilts)),
           "cam_height_m_p10_p90": [float(np.percentile(hs, 10) * scale), float(np.percentile(hs, 90) * scale)],
           "path_length_m": s_len}
    if a.duration:
        nums = [int(re.findall(r"\d+", n)[-1]) for n in names]
        n_img = len(list((data / "images_4").glob("*.png")))
        t = (max(nums) - min(nums)) / max(n_img - 1, 1) * a.duration
        v = s_len / t
        print(f"확인: 포즈 구간 프레임 {min(nums)}~{max(nums)} / {n_img} → {t:.1f} s, 경로 {s_len:.1f} m, 걷는 속도 {v:.2f} m/s")
        res |= {"posed_span_s": t, "walk_speed_mps": v}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
