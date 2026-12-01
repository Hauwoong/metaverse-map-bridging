#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④″ 방법 2 — 대리 세계 가시성으로 좌·우 뷰 고르기 (탐욕적 집합 덮개, 계획 v3.3 ④″ · 일정 12/05).

왜
  정면 연쇄만 쓰면 다리 구간이 레일이 된다 (3DGS 는 촬영선 위에서만 선다). 그렇다고 걸음마다 좌·우를
  다 그리면 비용이 3 배다. 길 옆을 덮는 데 필요한 뷰 개수는 **기하 문제** — 생성 전에 대리 세계 렌더로
  각 후보 뷰가 어느 땅을 보는지 이미 안다. 그래서 걸을 수 있는 띠의 모든 칸이 충분히 보이는 최소 뷰
  집합을 고른다:
      min |V|  s.t.  ∀ c ∈ 띠:  #방향{v ∈ V : v 가 c 를 봄} ≥ k(c),   k(c) = k0 + ⌊β |∇w(c)|⌋
  환경이 일정한 곳은 적게, 전이대(필드 w 가 빨리 변하는 곳)는 더. 필드 기울기 가중이
  SceneFrom3D 의 앵커 자동 배치와 다른 점이다.
  🔴 12/02 첫 시도에서 '본 뷰 개수' 로 세었더니 정면만으로 띠의 94.5 % 가 k 를 채워 옆 뷰를 2 장만 골랐다 —
     정면 뷰는 길가를 멀리서, 모두 **같은 방향(뒤)** 에서 본다. 레일 문제는 '몇 번 보였나' 가 아니라 '몇 방향에서
     보였나' 다. 그래서 칸마다 **서로 다른 시선 방향 수** (카메라 → 칸 방위각, --dir-bins 칸)로 세고, 한 방향은
     곧 레일이므로 k0 = 2 (계획의 1 + … 에서 바꿈). 띠도 길가까지 (--band-m 8).

하는 일
  1. 띠 = 다리 구간(사양 path_x0 ~ path_x1) × |y| ≤ --band-m, --cell-m 칸.
  2. 뷰마다 대리 깊이(<이름>_depth.f32)를 사양 좌표 점으로 되돌려 (키프레임_연쇄.py 와 같은 핀홀·yaw)
     거리 ≤ --max-dist 인 점이 칸마다 --min-px 개 이상이면 '본다'. 땅·나무 구분 없이 그 칸 기둥 안의 점.
     본 칸마다 카메라 → 칸 중심 방위각을 --dir-bins 개 방향 칸으로 적는다.
  3. 정면(웨이포인트 + 중간 걸음)은 연쇄의 뼈대라 늘 넣는다. 남은 요구를 옆 뷰로 탐욕적으로 덮는다
     (한 번 고를 때마다 '아직 모자란 칸 중 새 방향을 더하는 칸 수' 가 가장 많은 뷰).
  4. 정면만 / 정면 + 옆 전부 / 정면 + 고른 옆 의 덮개율 (k 를 채운 칸 몫) 을 비교한다.

출력 (--out, 기본 결과/v3/좌우뷰_선택)
  selection.json   고른 옆 뷰 이름(고른 순서), 덮개율 비교, k 분포, 설정
  map.png          위에서 본 띠 (위 = 왼쪽): k(c), 정면만 / 고른 것 / 전부의 '모자란 칸', 고른 옆 뷰 자리(파란 점)
  키프레임_연쇄.py --sides --side-list 결과/v3/좌우뷰_선택/selection.json 으로 고른 것만 그린다.

실행 (윈도 — numpy·PIL):
  python 코드/좌우뷰_선택.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def yaw_R(yaw_deg):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def seen_cells(depth, C, yaw, f, W, H, xs, ys, cell, max_dist, min_px, stride, dir_bins):
    """대리 깊이 → 사양 좌표 점 → 띠 칸마다 점 개수 ≥ min_px 이면 카메라 → 칸 방향 칸, 아니면 −1."""
    d = depth[::stride, ::stride]
    vv, uu = np.mgrid[0:H:stride, 0:W:stride].astype(np.float64)
    ok = d > 0
    rays = np.stack([np.ones_like(uu), -(uu - W / 2) / f, -(vv - H / 2) / f], -1)[ok]
    P = C + (rays * d[ok][:, None]) @ yaw_R(yaw).T
    near = np.linalg.norm(P - C, axis=1) <= max_dist
    P = P[near]
    ix = np.floor((P[:, 0] - xs[0]) / cell).astype(int)
    iy = np.floor((P[:, 1] - ys[0]) / cell).astype(int)
    inb = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
    flat = iy[inb] * len(xs) + ix[inb]
    cnt = np.bincount(flat, minlength=len(xs) * len(ys))
    seen = cnt >= max(1, min_px // (stride * stride))
    XC, YC = np.meshgrid(xs + cell / 2, ys + cell / 2)
    az = np.arctan2(YC.ravel() - C[1], XC.ravel() - C[0])
    b = (np.floor((az + np.pi) / (2 * np.pi / dir_bins)).astype(int)) % dir_bins
    return np.where(seen, b, -1).astype(np.int8)                    # 칸마다 본 방향 칸 (못 보면 −1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    ap.add_argument("--renders", default=str(ROOT / "unity/out"))
    ap.add_argument("--field", default=str(ROOT / "결과/v3/필드/대리세계/field.json"))
    ap.add_argument("--band-m", type=float, default=8.0, help="덮을 띠 반폭 (m) — 걷는 길(이탈 d ≤ 4 m)에서 보이는 길가까지")
    ap.add_argument("--dir-bins", type=int, default=8, help="시선 방향 칸 수 (8 = 45°)")
    ap.add_argument("--k0", type=int, default=2, help="k(c) = k0 + ⌊β|∇w|⌋ 의 바닥값 — 한 방향은 레일")
    ap.add_argument("--cell-m", type=float, default=1.0)
    ap.add_argument("--max-dist", type=float, default=25.0, help="이보다 먼 점은 '본다' 로 치지 않는다 (m) — 스치듯 먼 땅")
    ap.add_argument("--min-px", type=int, default=16, help="칸 하나를 본다고 칠 최소 화소 수 (전체 해상도 기준)")
    ap.add_argument("--stride", type=int, default=2, help="깊이 표본 간격 (px)")
    ap.add_argument("--beta", default="auto", help="k = k0 + ⌊β|∇w|⌋ 의 β. auto = 2 / (띠 안 |∇w| 95 백분위) → 전이대 k ≈ k0 + 2")
    ap.add_argument("--target", type=float, default=0.9,
                    help="탐욕 순서로 끝까지 고른 뒤, 닿을 수 있는 요구(k)를 채운 칸이 이 몫에 처음 닿는 앞부분만 쓴다 (수확 체감 — 끝 15 장은 칸 1 개씩)")
    ap.add_argument("--out", default=str(ROOT / "결과/v3/좌우뷰_선택"))
    a = ap.parse_args()

    spec = json.load(open(a.spec, encoding="utf-8"))
    W, H, vf = spec["intrinsics"]["width"], spec["intrinsics"]["height"], spec["intrinsics"]["vfov_deg"]
    f = (H / 2) / np.tan(np.radians(vf / 2))
    rd = Path(a.renders)
    t = spec["terrain"]
    xs = np.arange(t["path_x0"], t["path_x1"], a.cell_m)
    ys = np.arange(-a.band_m, a.band_m, a.cell_m)
    nC = len(xs) * len(ys)

    # k(c) — 환경 필드 화풍 가중치 w 의 기울기 (칸 중심에서)
    F = json.load(open(a.field, encoding="utf-8"))
    G = np.array(F["grid"]["w"], float)
    st = float(F["grid"]["step_m"])
    gy, gx = np.gradient(G, st)
    gmag = np.hypot(gx, gy)
    fx0, fy0 = float(F["x_m"][0]), float(F["grid"]["y_m"][0])
    XC, YC = np.meshgrid(xs + a.cell_m / 2, ys + a.cell_m / 2)
    gi = gmag[np.clip(np.round((YC - fy0) / st).astype(int), 0, G.shape[0] - 1),
              np.clip(np.round((XC - fx0) / st).astype(int), 0, G.shape[1] - 1)].ravel()
    beta = 2.0 / max(np.percentile(gi, 95), 1e-6) if a.beta == "auto" else float(a.beta)
    k = a.k0 + np.floor(beta * gi).astype(int)

    fronts = [dict(v, name=f"wp{v['k']:02d}") for v in spec["cameras"]] + list(spec.get("substeps", []))
    sides = list(spec.get("sides", []))
    vis = {}
    for v in fronts + sides:
        p = rd / f"{v['name']}_depth.f32"
        dep = np.fromfile(p, "<f4").reshape(H, W)[::-1].astype(np.float64)
        vis[v["name"]] = seen_cells(dep, np.array([v["x"], v["y"], v["z"]]), float(v.get("yaw_deg", 0.0)), f, W, H,
                                    xs, ys, a.cell_m, a.max_dist, a.min_px, a.stride, a.dir_bins)

    def bits(names):                                                # 칸마다 본 방향의 비트 집합
        m = np.zeros(nC, np.int64)
        for n in names:
            v = vis[n]
            m |= np.where(v >= 0, np.left_shift(1, np.maximum(v, 0).astype(np.int64)), 0)
        return m

    def popcount(m):
        return np.array([bin(int(x)).count("1") for x in m])

    def count(names):
        return popcount(bits(names))

    front_names = [v["name"] for v in fronts]
    side_names = [v["name"] for v in sides]
    reach = count(front_names + side_names)
    need = np.minimum(k, reach)                                     # 어떤 후보로도 못 채우는 몫은 요구에서 뺀다
    hb = bits(front_names)
    chosen, gains = [], []
    left = set(side_names)

    def gain(n, short):                                             # 모자란 칸 중 이 뷰가 새 방향을 더하는 칸 수
        v = vis[n]
        new = (v >= 0) & ((hb >> np.maximum(v, 0).astype(np.int64)) & 1 == 0)
        return int((new & short).sum())
    while True:
        short = popcount(hb) < need
        if not short.any() or not left:
            break
        best = max(left, key=lambda n: (gain(n, short), -side_names.index(n)))
        g = gain(best, short)
        if g == 0:
            break
        chosen.append(best)
        gains.append(g)
        hb = hb | bits([best])
        left.discard(best)
    greedy_all = list(chosen)
    curve = []
    for i in range(len(greedy_all) + 1):                            # 덮개 곡선: 옆 뷰 i 장일 때
        cn = count(front_names + greedy_all[:i])
        curve.append({"n_sides": i, "cost": (len(front_names) + i) / len(front_names),
                      "k_met": float(np.mean(cn >= k)), "k_met_reachable": float(np.mean(cn >= need))})
    n_keep = next((c_["n_sides"] for c_ in curve if c_["k_met_reachable"] >= a.target), len(greedy_all))
    chosen = greedy_all[:n_keep]
    chosen_sorted = [n for n in side_names if n in chosen]

    def cov(names):
        c = count(names)
        return {"k_met": float(np.mean(c >= k)), "k_met_reachable": float(np.mean(c >= need)), "seen_once": float(np.mean(c >= 1))}
    res = {"settings": {k_: v for k_, v in vars(a).items()}, "beta": beta, "cells": nC, "criterion": "distinct view directions",
           "k_hist": {int(v): int((k == v).sum()) for v in np.unique(k)},
           "unreachable_cells": int((reach < k).sum()),
           "n_fronts": len(front_names), "n_sides_all": len(side_names), "n_sides_chosen": len(chosen),
           "coverage": {"fronts_only": cov(front_names), "fronts_plus_chosen": cov(front_names + chosen),
                        "fronts_plus_all_sides": cov(front_names + side_names)},
           "cost_vs_fronts_only": {"chosen": (len(front_names) + len(chosen)) / len(front_names),
                                   "all": (len(front_names) + len(side_names)) / len(front_names)},
           "greedy_order_all": greedy_all, "greedy_gain_cells": gains, "curve": curve,
           "chosen_in_greedy_order": chosen, "chosen": chosen_sorted}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "selection.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    c = res["coverage"]
    print(f"띠 {len(xs)}×{len(ys)} 칸 ({a.cell_m} m), β {beta:.1f} → k 분포 {res['k_hist']}, 어떤 뷰로도 k 못 채우는 칸 {res['unreachable_cells']}")
    for nm, lab in (("fronts_only", "정면만"), ("fronts_plus_chosen", f"정면 + 고른 옆 {len(chosen)}"),
                    ("fronts_plus_all_sides", f"정면 + 옆 전부 {len(side_names)}")):
        print(f"  {lab:18s}: k 채운 칸 {c[nm]['k_met']:.1%} (닿을 수 있는 요구 기준 {c[nm]['k_met_reachable']:.1%}), 한 번이라도 {c[nm]['seen_once']:.1%}")
    print(f"  비용 (정면만 = 1): 고른 것 {res['cost_vs_fronts_only']['chosen']:.2f}, 전부 {res['cost_vs_fronts_only']['all']:.2f}")
    print(f"  고른 옆 뷰 ({a.target:.0%} 목표, 탐욕 {len(greedy_all)} 장 중 앞 {len(chosen)} 장): {', '.join(chosen_sorted)}")
    for q in (0.5, 0.8, 0.9, 0.95, 1.0):
        i = next(c_["n_sides"] for c_ in curve if c_["k_met_reachable"] >= q - 1e-9) if any(c_["k_met_reachable"] >= q - 1e-9 for c_ in curve) else None
        print(f"    닿을 수 있는 요구의 {q:.0%} 채우는 데 옆 뷰 {i} 장" + (f" (비용 {(len(front_names) + i) / len(front_names):.2f})" if i is not None else ""))

    # 위에서 본 띠 그림 (PIL): 행마다 k(c) / 정면만·고른 것·전부의 모자란 칸, 고른 옆 뷰 자리는 파란 점
    from PIL import Image, ImageDraw, ImageFont
    sc = 12
    nx, ny = len(xs), len(ys)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    panels = [("요구 방향 수 k(c) = %d + floor(β|∇w|) (β %.1f), 진할수록 큼" % (a.k0, beta), k, None)]
    for names, lab in ((front_names, "정면만"), (front_names + chosen, f"정면 + 고른 옆 {len(chosen)}"),
                       (front_names + side_names, f"정면 + 옆 전부 {len(side_names)}")):
        cn = count(names)
        panels.append((f"{lab}: 모자란 방향 수(빨강) — k 채움 {np.mean(cn >= k):.0%}", np.maximum(k - cn, 0), names))
    ph = ny * sc + 22
    img = Image.new("RGB", (nx * sc + 60, ph * len(panels)), "white")
    d = ImageDraw.Draw(img)
    km = max(1, int(k.max()))
    for pi, (lab, arr, names) in enumerate(panels):
        A = arr.reshape(ny, nx)
        oy = pi * ph + 20
        for iy in range(ny):
            for ix in range(nx):
                v = A[iy, ix] / km
                col = (int(255 * (1 - 0.8 * v)),) * 3 if pi == 0 else ((255, int(255 * (1 - v)), int(255 * (1 - v))) if v > 0 else (235, 245, 235))
                y0 = oy + (ny - 1 - iy) * sc                        # 위 = 왼쪽 (+y)
                d.rectangle([40 + ix * sc, y0, 40 + (ix + 1) * sc - 1, y0 + sc - 1], fill=col)
        d.text((40, pi * ph + 2), lab, fill="black", font=font)
        d.text((2, oy), f"+{a.band_m:.0f}m", fill="gray", font=font)
        d.text((2, oy + ny * sc - 16), f"-{a.band_m:.0f}m", fill="gray", font=font)
        if names is not None and pi == 2:
            for v in sides:
                if v["name"] in chosen:
                    px = 40 + (v["x"] - xs[0]) / a.cell_m * sc
                    py = oy + ny * sc / 2 + (-0.35 if v["name"].endswith("_L") else 0.35) * ny * sc
                    d.ellipse([px - 4, py - 4, px + 4, py + 4], fill="blue")
    img.save(out / "map.png")
    print("→", out)


if __name__ == "__main__":
    main()
