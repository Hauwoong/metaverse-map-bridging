#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ② 스케일 — 평면 유도 호모그래피 스윕으로 '땅 위 카메라 높이' 를 포즈 단위로 잰다.

🔴 왜 (11/29): B(마른 평원)는 3DGS 땅 깊이가 잡티이고, SfM 지면 점이 적고, 단안 미터 깊이
   (Depth Anything V2 Metric, MoGe-2)는 A 검증에서 떨어졌다 (거리 범위를 바꿀 때마다 비율이 움직였다).
   B 가 어려운 까닭은 '평평하고 무늬가 잔 땅' 인데, 이 방법은 그 평평함을 쓴다.

원리
   땅 평면 위 점은 두 사진 사이에서 하나의 호모그래피로 옮겨진다.
       H = K (R + t nᵀ / d) K⁻¹         (카메라 i → j, OpenCV 카메라 좌표, nᵀX = d 가 땅)
   R, t 는 DL3DV 포즈로 안다. n 은 중력(카메라 위쪽 축 평균)의 반대 — 아래쪽 단위벡터.
   남는 미지수는 카메라 높이 d 하나 → 1차원 스윕. 경사 있는 땅(A)을 위해 n 을 ±--tilt 안에서
   조금씩 돌려 보는 작은 격자도 함께 훑는다.
   각 d 에서 j 사진을 i 로 옮겨 화면 아래쪽 땅 영역의 국소 ZNCC 를 재고, 가장 잘 겹치는 d 를 고른다.
   3DGS·SfM 삼각측량·단안 깊이를 하나도 쓰지 않는다.

출력
   d 는 '저장 좌표(transforms.json) 단위'. 정규화 단위 = d × dataparser scale.
   미터 스케일(카메라가 땅 위 --cam-height m 라는 A 와 같은 기준) = cam_height / (d × scale).
   A 와 같은 기준이라 Unity 이음새에서 눈높이가 맞는다.

실행 (gs 환경 — cv2):
  python 코드/스케일_평면스윕.py --run ~/data/runs_v3/G_A/splatfacto/run2 \
      --data ~/data/dl3dv/4K/1dd87b9e... --out 결과/v3/지면/A/sweep_scale.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

FLIP = np.diag([1.0, -1.0, -1.0])                                   # OpenGL ↔ OpenCV 카메라 축


def rot(axis, deg):
    a = np.deg2rad(deg)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def local_zncc(a, b, mask, win=11):
    """국소 창 ZNCC 의 마스크 평균. a, b: float32 회색조."""
    k = (win, win)
    ma, mb = cv2.blur(a, k), cv2.blur(b, k)
    va = cv2.blur(a * a, k) - ma * ma
    vb = cv2.blur(b * b, k) - mb * mb
    cov = cv2.blur(a * b, k) - ma * mb
    z = cov / np.sqrt(np.maximum(va * vb, 1e-6))
    good = mask & (va > 1e-4) & (vb > 1e-4)
    return float(z[good].mean()) if good.sum() > 500 else -1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="없으면 정규화 대신 저장 좌표(포즈) 단위로만 낸다 — 학습 전 후보 거르기용")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=480, help="계산 해상도")
    ap.add_argument("--gaps", default="2,3,4", help="프레임 쌍 간격(포즈 순서 기준)")
    ap.add_argument("--every", type=int, default=3, help="기준 프레임 간격")
    ap.add_argument("--roi", default="0.55,0.95,0.15,0.85", help="땅 영역: 위,아래,왼,오른 (비율)")
    ap.add_argument("--dmin", type=float, default=0.3, help="d/|t| 탐색 하한")
    ap.add_argument("--dmax", type=float, default=60.0, help="d/|t| 탐색 상한")
    ap.add_argument("--nd", type=int, default=160)
    ap.add_argument("--tilt", type=float, default=6.0, help="법선 보정 범위 (도)")
    ap.add_argument("--tilt-step", type=float, default=3.0)
    ap.add_argument("--max-rot", type=float, default=20.0, help="쌍의 상대 회전 상한 (도)")
    ap.add_argument("--min-sharp", type=float, default=0.05, help="최고점 − 중앙값 ZNCC 하한")
    ap.add_argument("--cam-height", type=float, default=1.6)
    ap.add_argument("--min-down", type=float, default=2.0, help="비교 영역 맨 위 줄이 지평선 아래로 몇 도 이상")
    ap.add_argument("--up", choices=["camera", "ply"], default="camera",
                    help="위쪽: 카메라 위쪽 축 평균(앞을 보고 걸은 촬영, A) / SfM 지면 평면 법선(평평한 땅을 올려다본 촬영, B)")
    a = ap.parse_args()
    run, data = (Path(a.run).expanduser() if a.run else None), Path(a.data).expanduser()
    tf = json.load(open(data / "transforms.json"))
    dp = json.load(open(run / "dataparser_transforms.json")) if run else {"scale": 1.0}
    frames = sorted(tf["frames"], key=lambda f: f["file_path"])
    if len(frames) < 3:
        raise SystemExit("포즈가 너무 적다")

    img0 = cv2.imread(str(data / "images_4" / Path(frames[0]["file_path"]).name))
    H0, W0 = img0.shape[:2]
    s4 = W0 / tf["w"]
    K4 = np.array([[tf["fl_x"] * s4, 0, tf["cx"] * s4], [0, tf["fl_y"] * s4, tf["cy"] * s4], [0, 0, 1]])
    dist = np.array([tf.get("k1", 0), tf.get("k2", 0), tf.get("p1", 0), tf.get("p2", 0)])
    sc = a.width / W0
    W, H = a.width, int(round(H0 * sc))
    K = K4.copy()
    K[:2] *= sc
    Ki = np.linalg.inv(K)
    t0, t1, l0, l1 = (float(v) for v in a.roi.split(","))
    mask = np.zeros((H, W), bool)
    mask[int(H * t0):int(H * t1), int(W * l0):int(W * l1)] = True

    cache = {}

    def gray(i):
        if i not in cache:
            im = cv2.imread(str(data / "images_4" / Path(frames[i]["file_path"]).name))
            im = cv2.undistort(im, K4, dist)
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            cache[i] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        return cache[i]

    c2w = [np.array(f["transform_matrix"]) for f in frames]
    Rc = [M[:3, :3] @ FLIP for M in c2w]                             # OpenCV cam→world
    C = [M[:3, 3] for M in c2w]
    up_w = np.mean([M[:3, 1] for M in c2w], 0)
    up_w /= np.linalg.norm(up_w)
    if a.up == "ply":
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from importlib import import_module
        up_w, frac, dev = import_module("지면_SfM_스케일").ply_ground_normal(data, np.array(c2w))
        print(f"위쪽 = SfM 지면 평면 법선 (채택 {frac:.0%}, 카메라 위쪽 평균과 {dev:.1f}° 차이)")
    tilts = np.arange(-a.tilt, a.tilt + 1e-9, a.tilt_step)

    rows = []
    gaps = [int(g) for g in a.gaps.split(",")]
    for i in range(0, len(frames), a.every):
        for g in gaps:
            j = i + g
            if j >= len(frames):
                continue
            R = Rc[j].T @ Rc[i]
            t = Rc[j].T @ (C[i] - C[j])
            ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            bl = float(np.linalg.norm(t))
            if ang > a.max_rot or bl < 1e-9:
                continue
            n0 = -(Rc[i].T @ up_w)                                   # 카메라 i 의 아래쪽
            # 🔴 비교 영역 맨 위 줄이 지평선 아래를 볼 때만 쓴다. 건물을 올려다보는 프레임은
            #    영역에 땅 대신 건물 밑동이 들어가 d 가 몇 배로 튄다 (11/29, 후보 207·205 에서 두 무리로 갈렸다).
            ray = Ki @ np.array([W / 2, H * t0, 1.0])
            if ray @ n0 / np.linalg.norm(ray) < np.sin(np.deg2rad(a.min_down)):
                continue
            gi, gj = gray(i), gray(j)
            ds = bl * np.geomspace(a.dmin, a.dmax, a.nd)
            best = (-2.0, None, None)
            curve = np.full(len(ds), -2.0)
            for ax_i, ax in enumerate((np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))):
                for tl in tilts:
                    if ax_i == 1 and tl == 0:
                        continue                                    # 0° 는 한 번만
                    n = rot(ax, tl) @ n0
                    for k, d in enumerate(ds):
                        Hm = K @ (R + np.outer(t, n) / d) @ Ki
                        wj = cv2.warpPerspective(gj, Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                 borderValue=-1)
                        m = mask & (wj >= 0)
                        z = local_zncc(gi, np.where(wj >= 0, wj, 0).astype(np.float32), m)
                        curve[k] = max(curve[k], z)
                        if z > best[0]:
                            best = (z, d, tl)
            sharp = best[0] - float(np.median(curve))
            rows.append({"i": i, "j": j, "rot_deg": ang, "baseline": bl, "d_saved": best[1], "tilt": best[2],
                         "zncc": best[0], "sharp": sharp, "d_over_baseline": best[1] / bl})
    good = [r for r in rows if r["sharp"] >= a.min_sharp and a.dmin * 1.05 < r["d_over_baseline"] < a.dmax * 0.95]
    d = np.array([r["d_saved"] for r in good])
    d_ns = d * float(dp["scale"])
    med = float(np.median(d_ns))
    scale = a.cam_height / med
    res = {"run": str(run) if run else None, "units": "normalized" if run else "saved", "pairs": len(rows), "good": len(good),
           "cam_height_ns_units": {"median": med, "p25": float(np.percentile(d_ns, 25)), "p75": float(np.percentile(d_ns, 75)),
                                   "cv": float(np.std(d_ns) / np.mean(d_ns))},
           "scale_m_per_unit": scale,
           "scale_p25_p75": [a.cam_height / float(np.percentile(d_ns, 75)), a.cam_height / float(np.percentile(d_ns, 25))],
           "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"쌍 {len(rows)}개 중 채택 {len(good)}개 (뾰족함 ≥ {a.min_sharp}, 탐색 경계 아님)")
    print(f"카메라 높이 {med:.4f} 정규화 단위 (25~75%: {np.percentile(d_ns, 25):.4f}~{np.percentile(d_ns, 75):.4f}, CV {res['cam_height_ns_units']['cv']:.2f})")
    print(f"스케일 {scale:.2f} m/단위 (25~75%: {res['scale_p25_p75'][0]:.2f}~{res['scale_p25_p75'][1]:.2f})")


if __name__ == "__main__":
    main()
