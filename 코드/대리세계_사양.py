#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④ 대리 세계 사양 — 환경 필드 하나에서 Unity 가 그대로 짓는 3D 세계의 사양(JSON)을 만든다.

Unity 는 이 JSON 을 읽기만 한다 (`unity/ProxyWorld/Assets/Editor/ProxyWorldBuilder.cs`).
세계를 정하는 숫자는 모두 여기서 나오므로, 키프레임·평가·Unity 시연이 같은 세계를 본다.

담는 것
  terrain   높이맵 z(x, y) = h(x) + c(x)·y            c = 가로 경사, A 출구 → B 입구 선형 보간
            (y 는 왼쪽 +, 지면_고도_측정.py 의 가로 경사와 같은 부호)
  ground    칸마다 지면 종류. w ≥ 0.5 → A 쪽 지면(숲 바닥 = ADE20K earth), 아니면 B 쪽(sand)
            — w 에는 노이즈 η 가 이미 들어 있어 경계가 모자이크다
  trees     Poisson disk 후보 중 확률 w 로 남긴다 → 개수가 w 에 비례한다.
            키도 w 로 줄인다 (전이대의 나무는 낮다). 걷는 길(|y| < --path-half) 은 비운다.
            모양 (v3, 11/30 진단): 부품 목록 — 원기둥(cyl)과 타원체(ell)를 위치·축·크기로. 빌더는 놓기만 한다.
              숲 쪽  기울어진 줄기(가늘어지는 3마디) + 위로 뻗는 가지 3~5개 + 가지 끝마다 작은 잎 덩어리 1~3개
                     → 실루엣이 울퉁불퉁하고 덩어리 사이로 하늘이 보인다.
              해변 쪽 야자수: 휜 가는 줄기 5마디 + 납작한 잎자루 7~10개(처진다). 고를 확률 = (1 − w)^2.
              잎 덩어리가 작으면 화면 속 나무 비율이 필드 목표의 절반으로 떨어진다 (첫 시도 wp04 0.11 vs 0.36) — 덩어리 2~4개, 너비 0.16~0.26 H.
            🔴 v2 의 '굵은 줄기 + 공 2~3개' 는 ControlNet 을 세게 걸면 우산·빗자루 나무를 강제했고(R1),
               약하게 걸면 그림 나무와 대리 나무가 어긋나 연쇄가 그 자리를 보존하지 못했다 (전이 구간 나무 일치 0.05~0.22).
  cameras   웨이포인트마다 길 위 --eye m 높이, 진행 방향(+x)을 본다. field.json 의 웨이포인트 그대로.
  substeps  웨이포인트 사이 중간 카메라 (--substep m 이하 간격, 이름 wpKK_sJ). 키프레임 연쇄가 8 m 를 한 번에
            건너면 화면 대부분이 새로 보이거나 2 배 넘게 늘어난다 (11/30) — 짧은 걸음으로 나눠 건넌다.
  palette   분할 렌더 색 = ADE20K 색표 (ControlNet union 'segment' 가 이 색표로 학습됐다)

좌표 (🔴 좌표계가 셋이라 여기 한 곳에서만 정한다 — 계획 v3.11 위험 2)
  사양(오른손, z 위):  x = 경로 진행(A 출구 → B 입구), y = 왼쪽, z = 위.  단위 m.
  Unity(왼손, Y 위):   X = −y (오른쪽), Y = z, Z = x.  → 빌더가 이 변환만 한다.

실행:
  python 코드/환경필드.py ... --width 40 --grid 0.5 --out 결과/v3/필드/대리세계
  python 코드/대리세계_사양.py --field 결과/v3/필드/대리세계/field.json \
      --ground-a 결과/v3/지면/A/ground.json --ground-b 결과/v3/지면/B/ground.json \
      --out unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

# ADE20K (mmsegmentation ade.py) 색표 중 쓰는 것
ADE = {"sky": [6, 230, 230], "tree": [4, 200, 3], "earth": [120, 120, 70], "sand": [160, 150, 20],
       "grass": [4, 250, 7], "path": [255, 31, 0], "rock": [255, 41, 10], "plant": [204, 255, 4]}


def poisson_disk(x0, x1, y0, y1, r, rng, k=30):
    """Bridson 방식 2D Poisson disk 표본."""
    cell = r / np.sqrt(2)
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    grid = -np.ones((nx, ny), int)
    pts, active = [], []

    def add(p):
        pts.append(p)
        active.append(len(pts) - 1)
        grid[int((p[0] - x0) / cell), int((p[1] - y0) / cell)] = len(pts) - 1

    add(np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)]))
    while active:
        i = active[rng.integers(len(active))]
        ok = False
        for _ in range(k):
            ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(r, 2 * r)
            q = pts[i] + rad * np.array([np.cos(ang), np.sin(ang)])
            if not (x0 <= q[0] < x1 and y0 <= q[1] < y1):
                continue
            gx, gy = int((q[0] - x0) / cell), int((q[1] - y0) / cell)
            near = grid[max(0, gx - 2):gx + 3, max(0, gy - 2):gy + 3].ravel()
            if all(np.linalg.norm(pts[j] - q) >= r for j in near if j >= 0):
                add(q)
                ok = True
                break
        if not ok:
            active.remove(i)
    return np.array(pts)


def _unit(v):
    return v / np.linalg.norm(v)


def _perp(axis, rng):
    """axis 에 수직인 단위 벡터 (임의 방향)."""
    r = _unit(rng.normal(size=3))
    return _unit(np.cross(axis, r))


def _part(kind, center, axis, fwd, size):
    """size = (축에 수직 너비, 축 방향 길이, fwd 방향 두께) — 모두 전체 길이(지름), m."""
    return {"kind": kind, "cx": float(center[0]), "cy": float(center[1]), "cz": float(center[2]),
            "ax": float(axis[0]), "ay": float(axis[1]), "az": float(axis[2]),
            "fx": float(fwd[0]), "fy": float(fwd[1]), "fz": float(fwd[2]),
            "sx": float(size[0]), "sy": float(size[1]), "sz": float(size[2])}


def _seg(p0, p1, r, rng):
    ax = _unit(p1 - p0)
    return _part("cyl", (p0 + p1) / 2, ax, _perp(ax, rng), (2 * r, float(np.linalg.norm(p1 - p0)), 2 * r))


def broadleaf_parts(base, H, rng):
    """사이프러스·유칼립투스·소나무 풍: 기운 줄기, 위로 갈라지는 가지, 가지 끝의 작은 잎 덩어리들."""
    parts = []
    r0 = 0.12 + 0.025 * H
    lean = np.radians(rng.uniform(0, 7))
    az = rng.uniform(0, 2 * np.pi)
    up = _unit(np.array([np.sin(lean) * np.cos(az), np.sin(lean) * np.sin(az), np.cos(lean)]))
    ht = H * rng.uniform(0.45, 0.62)
    p = base - np.array([0, 0, 0.3])                 # 비탈에서 뜨지 않게 묻는다
    for i in range(3):                               # 가늘어지는 3마디, 마디마다 살짝 꺾인다
        q = p + up * (ht + 0.3) / 3
        parts.append(_seg(p, q, r0 * (1 - 0.15 * i), rng))
        p = q
        up = _unit(up + rng.normal(scale=0.06, size=3) * np.array([1, 1, 0]))
    top = p
    tips = [top + up * H * rng.uniform(0.12, 0.2)]
    parts.append(_seg(top, tips[0], r0 * 0.5, rng))
    for _ in range(int(rng.integers(3, 6))):         # 가지: 줄기 위쪽 절반에서 30~60° 로 뻗는다
        s0 = base + (top - base) * rng.uniform(0.6, 1.0)
        a_ = rng.uniform(0, 2 * np.pi)
        el = np.radians(rng.uniform(30, 60))
        d = _unit(np.array([np.cos(a_) * np.sin(el), np.sin(a_) * np.sin(el), np.cos(el)]))
        tip = s0 + d * H * rng.uniform(0.2, 0.35)
        parts.append(_seg(s0, tip, r0 * 0.35, rng))
        tips.append(tip)
    for t in tips:                                   # 잎 덩어리: 작고 납작하고 제각각 돌아간 타원체
        for _ in range(int(rng.integers(2, 5))):
            c = t + rng.normal(scale=H * 0.07, size=3)
            ax = _unit(np.array([0, 0, 1.0]) + rng.normal(scale=0.35, size=3))
            wd = H * rng.uniform(0.16, 0.26)
            parts.append(_part("ell", c, ax, _perp(ax, rng), (wd, wd * rng.uniform(0.5, 0.8), wd * rng.uniform(0.7, 1.1))))
    return parts


def palm_parts(base, rng):
    """야자수: 휜 가는 줄기 + 처진 납작한 잎자루. 실제 B 해변의 야자수·덤불 쪽."""
    parts = []
    H = rng.uniform(4.5, 8.0)
    az = rng.uniform(0, 2 * np.pi)
    bend = np.array([np.cos(az), np.sin(az), 0.0]) * rng.uniform(0.1, 0.3)
    p = base - np.array([0, 0, 0.3])
    n = 5
    for i in range(n):
        d = _unit(np.array([0, 0, 1.0]) + bend * (i + 1) / n)
        q = p + d * (H + 0.3) / n
        parts.append(_seg(p, q, 0.17 - 0.015 * i, rng))
        p = q
    top = p
    for j in range(int(rng.integers(7, 11))):
        a_ = 2 * np.pi * j / 9 + rng.uniform(-0.3, 0.3)
        el = np.radians(rng.uniform(-40, 25))        # 위로 조금 ~ 아래로 처짐
        d = _unit(np.array([np.cos(a_) * np.cos(el), np.sin(a_) * np.cos(el), np.sin(el)]))
        Lf = rng.uniform(2.0, 3.2)
        side = _unit(np.cross(d, np.array([0, 0, 1.0])))
        thin = _unit(np.cross(side, d))              # 대체로 위아래 — 잎이 납작하게 눕는다
        parts.append(_part("ell", top + d * Lf * 0.5 - np.array([0, 0, 0.15 * Lf]) * max(0, -np.sin(el)),
                           d, thin, (rng.uniform(0.6, 0.9), Lf, 0.06)))
    return parts, H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", required=True)
    ap.add_argument("--ground-a", required=True)
    ap.add_argument("--ground-b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eye", type=float, default=1.6, help="카메라 높이 (m) — 스케일 기준과 같다")
    ap.add_argument("--path-half", type=float, default=1.2, help="나무를 두지 않는 길 반폭 (m)")
    ap.add_argument("--tree-r", type=float, default=3.0, help="나무 사이 최소 거리 (m)")
    ap.add_argument("--tree-h", type=float, default=10.0, help="숲(w=1) 나무 키 (m)")
    ap.add_argument("--tree-h-min", type=float, default=0.35, help="w→0 일 때 키 비율")
    # 🔴 11/30 첫 렌더: 세계가 60 m × 40 m 라 wp04 부터 지형 끝이 지평선이 됐고 wp09 는 하늘뿐이었다.
    #    A 뒤·B 너머·좌우로 늘린다. 늘린 곳은 A 쪽 = 숲(w=1), B 쪽 = 모래(w=0), 경사는 이어 간다.
    ap.add_argument("--pad-back", type=float, default=30.0, help="A 출구 뒤로 늘릴 길이 (m)")
    ap.add_argument("--pad-front", type=float, default=60.0, help="B 입구 너머로 늘릴 길이 (m)")
    ap.add_argument("--ground-up", type=int, default=4, help="지면 종류 지도 해상도 배수 (경계 계단 줄이기)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--substep", type=float, default=2.0, help="웨이포인트 사이 중간 카메라 최대 간격 (m), 0 이면 없음")
    a = ap.parse_args()

    from scipy.ndimage import zoom
    F = json.load(open(a.field, encoding="utf-8"))
    gA = json.load(open(a.ground_a, encoding="utf-8"))
    gB = json.load(open(a.ground_b, encoding="utf-8"))
    x0f = np.array(F["x_m"])
    h0f = np.array(F["h_m"])
    y = np.array(F["grid"]["y_m"])
    W0 = np.array(F["grid"]["w"])                                   # (ny, nx) — [0, L] 구간
    dx = float(F["grid"]["step_m"])
    L = float(x0f[-1])
    sA, sB = F["params"]["s_A"], F["params"]["s_B"]
    cA = gA["edges"]["tail"]["cross_slope_left_up"]                 # A 출구 가로 경사
    cB = gB["edges"]["head"]["cross_slope_left_up"]                 # B 입구 가로 경사

    nb, nf = int(round(a.pad_back / dx)), int(round(a.pad_front / dx))
    x = np.concatenate([x0f[0] - dx * np.arange(nb, 0, -1), x0f, x0f[-1] + dx * np.arange(1, nf + 1)])
    h = np.concatenate([h0f[0] + sA * (x[:nb] - x0f[0]), h0f, h0f[-1] + sB * (x[nb + len(x0f):] - x0f[-1])])
    W = np.concatenate([np.ones((len(y), nb)), W0, np.zeros((len(y), nf))], 1)
    c = cA + (cB - cA) * np.clip(x / L, 0, 1)
    Z = h[None, :] + c[None, :] * y[:, None]                        # (ny, nx)
    # 지면 종류: w 를 ground-up 배 해상도로 선형 보간한 뒤 0.5 에서 자른다 (0.5 m 칸 계단 줄이기)
    Wg = np.clip(zoom(W, a.ground_up, order=1), 0, 1)
    ground = np.where(Wg >= 0.5, 0, 1).astype(np.uint8)             # 0 = A 지면(earth), 1 = B 지면(sand)

    def at(px, py):
        ix = int(np.clip(np.round((px - x[0]) / dx), 0, len(x) - 1))
        iy = int(np.clip(np.round((py - y[0]) / dx), 0, len(y) - 1))
        return float(W[iy, ix]), float(Z[iy, ix])

    p_tree_B = float(np.clip(F["e_B_head"]["나무"] / max(F["e_A_tail"]["나무"], 1e-6), 0, 1))
    rng = np.random.default_rng(a.seed)
    cand = poisson_disk(float(x[0]), float(x[-1]), float(y[0]), float(y[-1]), a.tree_r, rng)
    trees = []
    for px, py in cand:
        if abs(py) < a.path_half + 1.0:
            continue
        w, z = at(px, py)
        # 남길 확률 = 그 자리 환경값의 나무 비율 / A 의 나무 비율 = w + (1−w)·(e_B 나무 / e_A 나무).
        # 🔴 확률을 w 로만 두면 B 쪽(w=0)에 나무가 0 이 된다 — 실제 B(해변)에는 야자수·덤불이 있어 나무 0.08.
        if rng.uniform() >= w + (1 - w) * p_tree_B:
            continue
        scale = a.tree_h_min + (1 - a.tree_h_min) * w
        if rng.uniform() < (1 - w) ** 2:
            parts, H = palm_parts(np.array([px, py, z]), rng)
            kind = "palm"
        else:
            H = a.tree_h * scale * rng.uniform(0.8, 1.2)
            parts = broadleaf_parts(np.array([px, py, z]), H, rng)
            kind = "broadleaf"
        trees.append({"x": float(px), "y": float(py), "z": z, "w": w, "height": float(H), "kind": kind, "parts": parts})

    cams = []
    iy0 = int(np.argmin(np.abs(y)))
    for wp in F["waypoints"]:
        xk = wp["x_m"]
        ix = int(np.clip(np.round((xk - x[0]) / dx), 0, len(x) - 1))
        cams.append({"k": wp["k"], "x": xk, "y": 0.0, "z": float(Z[iy0, ix]) + a.eye,
                     "yaw_deg": 0.0, "pitch_deg": 0.0, "w_center": wp["w_center"], "w_mean": wp["w_mean"],
                     "e": wp["e"]})

    subs = []
    if a.substep > 0:
        for c0, c1 in zip(cams[:-1], cams[1:]):
            n = int(np.ceil((c1["x"] - c0["x"]) / a.substep))
            for j in range(1, n):
                t = j / n
                xs = c0["x"] + t * (c1["x"] - c0["x"])
                ix = int(np.clip(np.round((xs - x[0]) / dx), 0, len(x) - 1))
                subs.append({"name": f"wp{c0['k']:02d}_s{j}", "k0": c0["k"], "x": float(xs), "y": 0.0,
                             "z": float(Z[iy0, ix]) + a.eye, "yaw_deg": 0.0, "pitch_deg": 0.0,
                             "w_center": float(W[iy0, ix]),
                             "w_mean": float(c0["w_mean"] + t * (c1["w_mean"] - c0["w_mean"]))})

    # Unity 의 JsonUtility 는 2차원 배열·사전을 못 읽는다 → 격자는 이진 파일로, JSON 은 평평한 배열만.
    #   <out>.heights.f32  float32 (ny, nx), 행 = y (왼쪽 +, y0 부터), 열 = x
    #   <out>.ground.u8    uint8   (ny, nx), 0 = earth(A 쪽), 1 = sand(B 쪽)
    #   <out>_meta.json    사람·파이썬용 (환경값 e, 출처, 설계 변수)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Z.astype("<f4").tofile(str(out) + ".heights.f32")
    ground.astype("u1").tofile(str(out) + ".ground.u8")
    spec = {
        "version": 3,
        "coords": "spec: right-handed, x=path forward, y=left, z=up (m). Unity: X=-y, Y=z, Z=x",
        "terrain": {"x0": float(x[0]), "dx": dx, "nx": len(x), "y0": float(y[0]), "dy": dx, "ny": len(y),
                    "ground_nx": int(ground.shape[1]), "ground_ny": int(ground.shape[0]),
                    "path_x0": 0.0, "path_x1": L,
                    "zmin": float(Z.min()), "zmax": float(Z.max()),
                    "heights_file": out.name + ".heights.f32", "ground_file": out.name + ".ground.u8",
                    "ground_classes": ["earth", "sand"]},
        "trees": trees,
        "cameras": [{k: v for k, v in c.items() if k != "e"} for c in cams],
        "substeps": subs,
        "intrinsics": {"width": 1024, "height": 576, "vfov_deg": 50.0},
        "palette": [{"name": n, "r": c[0], "g": c[1], "b": c[2]} for n, c in ADE.items()],
    }
    json.dump(spec, open(out, "w", encoding="utf-8"), indent=1)
    json.dump({"source": {"field": str(a.field), "ground_a": str(a.ground_a), "ground_b": str(a.ground_b),
                          "field_params": F["params"]},
               "cross_slope_A": cA, "cross_slope_B": cB,
               "cameras": cams}, open(str(out).replace(".json", "_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    nA = sum(t["w"] > 0.5 for t in trees)
    print(f"지형 {len(x)}×{len(y)} 칸 ({x[-1] - x[0]:.0f} m × {y[-1] - y[0]:.0f} m, 지면 지도 {ground.shape[1]}×{ground.shape[0]}), 높이 {Z.min():.1f}~{Z.max():.1f} m, "
          f"가로 경사 {np.degrees(np.arctan(cA)):+.1f}° → {np.degrees(np.arctan(cB)):+.1f}°")
    print(f"나무 {len(trees)}그루 (야자 {sum(t['kind'] == 'palm' for t in trees)}, 부품 {sum(len(t['parts']) for t in trees)}, w>0.5 쪽 {nA}, 후보 {len(cand)}, B 쪽 남길 확률 {p_tree_B:.2f}), 카메라 {len(cams)}대 + 중간 {len(subs)}대")
    for x0_, x1_ in [(-a.pad_back, 0), (0, 15), (15, 30), (30, 45), (45, L), (L, L + a.pad_front)]:
        n = sum(x0_ <= t["x"] < x1_ for t in trees)
        print(f"  x {x0_:5.0f}~{x1_:4.0f} m: 나무 {n:4d}")
    print("→", a.out)


if __name__ == "__main__":
    main()
