#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ⑦ A·B 장면 → 대리 세계 좌표 — 추정하지 않고 아는 값의 조합으로 (계획 v3.12 '결정 — 연쇄 그림의 두 역할').

A·B 3DGS(nerfstudio 정규화 좌표)를 대리 세계 사양 좌표(x = 길 진행, y = 왼쪽, z = 위, m)로 옮기는 닮음 변환
    X_spec = Rw · (s · R_up · p − c) + w
  s, R_up   지면_고도_측정.py 의 scale_m_per_unit, up_rotation (ground.json)
  c         이음새 카메라 위치 (A = 마지막 프레임 = 출구, B = 첫 프레임 = 입구), 미터·위쪽 정렬 좌표
  Rw        이음새 구간(--edge-m, ground.json 과 같은 10 m)의 수평 진행 방향 → +x, 위쪽 → +z
  w         대리 세계의 이음새 카메라 = A: 첫 웨이포인트(wp00), B: 마지막 웨이포인트
대리 지형·환경 필드가 같은 측정값(고도 단면·경사·스케일)으로 지어졌으므로 이 변환이 맞으면 A·B 카메라가
대리 지형 위 1.6 m 에, 길 위(y ≈ 0)에 놓인다 → 그것을 **검사**한다 (카메라 중심 일치 검사, 계획 12/06).

출력 (--out, 기본 결과/v3/대리세계/정렬.json)
  scenes.{A,B}.norm_to_spec   4×4 — nerfstudio 정규화 좌표 → 사양 좌표 (PLY·포즈에 그대로 곱한다)
  scenes.{A,B}.check          이음새 구간 카메라의 y·지면 위 높이·진행 방향 오차, 장면 전체 카메라의 x 범위
  spec_to_unity               4×4 — 사양 → Unity (X = −y, Y = z, Z = x, 거울 변환 — 빌더와 같다)

실행 (WSL gs 환경 — 학습 때와 같은 nerfstudio 데이터 파서로 포즈를 읽는다):
  source 코드/환경.sh
  python 코드/장면_정렬.py --run-a ~/data/runs_v3/G_A/splatfacto/run2 --run-b ~/data/runs_v3/G_B/splatfacto/run2
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_g = importlib.util.spec_from_file_location("ground", HERE / "지면_고도_측정.py")
ground_mod = importlib.util.module_from_spec(_g)
_g.loader.exec_module(ground_mod)

SPEC_TO_UNITY = np.array([[0, -1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)


def terrain_sampler(spec_path):
    spec = json.load(open(spec_path, encoding="utf-8"))
    t = spec["terrain"]
    Z = np.fromfile(Path(spec_path).parent / t["heights_file"], "<f4").reshape(t["ny"], t["nx"]).astype(np.float64)

    def at(x, y):
        ix = np.clip(np.round((np.asarray(x) - t["x0"]) / t["dx"]).astype(int), 0, t["nx"] - 1)
        iy = np.clip(np.round((np.asarray(y) - t["y0"]) / t["dy"]).astype(int), 0, t["ny"] - 1)
        return Z[iy, ix]
    return spec, at


def align(run, ground_json, head, cam, edge_m, terr_at, eye):
    g = json.load(open(ground_json, encoding="utf-8"))
    c2w, names, cfg = ground_mod.load_poses(Path(run).expanduser())
    R, s = np.array(g["up_rotation"]), float(g["scale_m_per_unit"])
    P = (c2w[:, :3, 3] @ R.T) * s                                  # 미터, 위쪽 정렬
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
    m = arc <= arc[0] + edge_m if head else arc >= arc[-1] - edge_m
    idx = np.where(m)[0]
    d = P[idx[-1], :2] - P[idx[0], :2]                              # 진행 방향 (영상 순서 = 걸은 방향)
    t = np.array([d[0], d[1], 0.0]) / np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    Rw = np.stack([t, np.cross(z, t), z])                           # 행 = 사양 x, y, z
    c = P[0] if head else P[-1]
    w = np.array([cam["x"], cam["y"], cam["z"]])
    M = np.eye(4)
    M[:3, :3] = s * Rw @ R
    M[:3, 3] = w - Rw @ c
    # 검사 — 이음새 구간 카메라가 대리 지형 위 eye m, 길 위에 있는가
    X = c2w[:, :3, 3] @ M[:3, :3].T + M[:3, 3]
    fwd = -(c2w[:, :3, 2] @ M[:3, :3].T)
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    Xe = X[idx]
    hgt = Xe[:, 2] - terr_at(Xe[:, 0], Xe[:, 1])
    yaw = np.degrees(np.arctan2(fwd[idx, 1], fwd[idx, 0]))
    chk = {"edge_frames": int(len(idx)), "edge_x_m": [float(Xe[:, 0].min()), float(Xe[:, 0].max())],
           "y_abs_median_m": float(np.median(np.abs(Xe[:, 1]))), "y_abs_max_m": float(np.abs(Xe[:, 1]).max()),
           "height_above_proxy_median_m": float(np.median(hgt)), "height_above_proxy_p10_p90_m": [float(np.percentile(hgt, 10)), float(np.percentile(hgt, 90))],
           "eye_m": eye, "camera_yaw_median_deg": float(np.median(yaw)), "all_x_m": [float(X[:, 0].min()), float(X[:, 0].max())],
           "all_y_m": [float(X[:, 1].min()), float(X[:, 1].max())], "frames": len(names)}
    ia = 0 if head else len(names) - 1                              # 이음새 프레임의 실제 카메라 (OpenGL c2w, 사양 좌표)
    C = np.eye(4)
    C[:3, :3] = (M[:3, :3] / s) @ c2w[ia, :3, :3]
    C[:3, 3] = X[ia]
    return {"run": str(run), "ground": str(ground_json), "scale_m_per_unit": s, "anchor_frame": names[ia],
            "anchor_spec": w.tolist(), "anchor_c2w_spec": C.tolist(), "vfov_deg": float(g.get("vfov_deg", 50.0)),
            "data_dir": str(cfg.pipeline.datamanager.data or cfg.pipeline.datamanager.dataparser.data),
            "heading_up_aligned": t.tolist(), "norm_to_spec": M.tolist(), "check": chk}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--ground-a", default=str(ROOT / "결과/v3/지면/A/ground.json"))
    ap.add_argument("--ground-b", default=str(ROOT / "결과/v3/지면/B/ground.json"))
    ap.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    ap.add_argument("--edge-m", type=float, default=10.0)
    ap.add_argument("--eye", type=float, default=1.6)
    ap.add_argument("--out", default=str(ROOT / "결과/v3/대리세계/정렬.json"))
    a = ap.parse_args()

    spec, terr_at = terrain_sampler(a.spec)
    cams = sorted(spec["cameras"], key=lambda c: c["x"])
    res = {"spec": a.spec, "spec_to_unity": SPEC_TO_UNITY.tolist(),
           "scenes": {"A": align(a.run_a, a.ground_a, False, cams[0], a.edge_m, terr_at, a.eye),
                      "B": align(a.run_b, a.ground_b, True, cams[-1], a.edge_m, terr_at, a.eye)}}
    for k, r in res["scenes"].items():
        c = r["check"]
        print(f"{k}: 이음새 {r['anchor_frame']} → 사양 ({r['anchor_spec'][0]:.1f}, {r['anchor_spec'][1]:.1f}, {r['anchor_spec'][2]:.2f}), "
              f"스케일 {r['scale_m_per_unit']:.2f} m/단위, 프레임 {c['frames']}")
        print(f"   이음새 구간 {c['edge_frames']}대 x {c['edge_x_m'][0]:.1f}~{c['edge_x_m'][1]:.1f} m: |y| 중앙 {c['y_abs_median_m']:.2f} (최대 {c['y_abs_max_m']:.2f}) m, "
              f"대리 지형 위 높이 중앙 {c['height_above_proxy_median_m']:.2f} m (10~90% {c['height_above_proxy_p10_p90_m'][0]:.2f}~{c['height_above_proxy_p10_p90_m'][1]:.2f}, 기대 {a.eye}), "
              f"카메라 방향 중앙 {c['camera_yaw_median_deg']:+.1f}°")
        print(f"   장면 전체 카메라 x {c['all_x_m'][0]:.0f}~{c['all_x_m'][1]:.0f} m, y {c['all_y_m'][0]:.0f}~{c['all_y_m'][1]:.0f} m")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→", a.out)


if __name__ == "__main__":
    main()
