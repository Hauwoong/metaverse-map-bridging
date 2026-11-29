#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ③ 고도 구동 환경 필드 — A 출구와 B 입구 사이의 고도 h(x)·가중치 w(x,y)·환경값 e(x) 를 정한다.

    h(x)   = Hermite(h_A, h_B, s_A, s_B)              x ∈ [0, L]   (+ 선택: 골짜기)
    w(x,y) = σ(sgn·(h0 − h(x) + η(x,y)) / τ)         w = 1 → A(숲), 0 → B(트인 땅), sgn = Δh 의 부호
             Δh>0: 올라가면 트인 땅 (수목한계선) / Δh<0: 내려가면 트인 땅 (해안선 — B=해변의 기본)
    e(x,y) = w·e_A + (1 − w)·e_B                      색온도는 mired(1e6/K) 에서 섞는다

  - 높이뿐 아니라 경사까지 맞추므로(Hermite) 이음새에서 땅이 꺾이지 않는다.
    s_A = A 출구의 길 방향 경사, s_B = B 입구의 길 방향 경사 (지면_고도_측정.py 의 ground.json).
  - h_A = 0, h_B = Δh, L 은 **설계자가 정한다** — 서로 다른 장소라 공통 좌표가 원래 없다.
  - w 는 거리가 아니라 고도가 정한다 → 중간에 골짜기(--valley)를 두면 그곳은 다시 숲이 된다.
  - η 는 2D 값 노이즈(fBm). 경계가 들쭉날쭉해져서 50:50 지점이 반투명 섞임이 아니라
    숲 조각과 트인 땅 조각의 모자이크가 된다 (분할 ControlNet 지도의 재료).
  - 비교 모드 (v3.5 비교군·절제):
      altitude  본 방법
      distance  같은 시그모이드를 x 로 구동 (중점 L/2) — 거리 구동
      linear    w = 1 − x/L (노이즈 없음) — B3

입력: 환경값 summary.json(A·B), 지면 ground.json(A·B)
출력 (--out 디렉터리):
  field.json  설계 변수, x 표본별 h·경사·w(중앙선)·e, 웨이포인트 K 개, 2D w 격자(--grid)
  field.png   위: 고도 단면을 w 색으로 / 가운데: 위에서 본 w(x,y) / 아래: e(x) 성분

예:
  python 코드/환경필드.py --env-a 결과/v3/환경값/A/summary.json --env-b 결과/v3/환경값/B/summary.json \
      --ground-a 결과/v3/지면/A/ground.json --ground-b 결과/v3/지면/B/ground.json \
      --dh 12 --L 60 --out 결과/v3/필드/기본
"""
import argparse
import json
from pathlib import Path

import numpy as np

E_KEYS = ["나무", "지면", "하늘", "지면녹색도", "밝기", "색온도"]


def hermite(t, h0, h1, m0, m1):
    """t∈[0,1], m0·m1 은 '높이/정규화 길이' 단위 기울기 (= 실제 기울기 × L)."""
    t2, t3 = t * t, t * t * t
    return (2 * t3 - 3 * t2 + 1) * h0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * h1 + (t3 - t2) * m1


def value_noise_2d(x, y, scale, octaves, seed):
    """간단한 fBm 값 노이즈, 출력 대략 [-1, 1]. x,y 는 m 단위 배열."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(x, dtype=np.float64)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        f = 2 ** o / scale
        gx, gy = x * f, y * f
        x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
        fx, fy = gx - x0, gy - y0
        sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        size = 512
        tab = rng.uniform(-1, 1, (size, size))
        def v(i, j):
            return tab[i % size, j % size]
        a = v(x0, y0) * (1 - sx) + v(x0 + 1, y0) * sx
        b = v(x0, y0 + 1) * (1 - sx) + v(x0 + 1, y0 + 1) * sx
        out += amp * (a * (1 - sy) + b * sy)
        tot += amp
        amp *= 0.5
    return out / tot


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def mix_e(w, eA, eB):
    """w 배열(...) → e 사전. 색온도는 mired 에서 선형으로 섞는다."""
    out = {}
    for k in E_KEYS:
        if k == "색온도":
            m = w * (1e6 / eA[k]) + (1 - w) * (1e6 / eB[k])
            out[k] = 1e6 / m
        else:
            out[k] = w * eA[k] + (1 - w) * eB[k]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-a", required=True)
    ap.add_argument("--env-b", required=True)
    ap.add_argument("--ground-a", required=True)
    ap.add_argument("--ground-b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dh", type=float, default=-6.0,
                    help="B 입구가 A 출구보다 몇 m 높은가 (설계). 음수 = 해변처럼 내려간다 (B=207 해변, 입구 경사 −5.9°)")
    ap.add_argument("--L", type=float, default=60.0, help="A 출구~B 입구 경로 길이 (m, 설계)")
    ap.add_argument("--h0", type=float, default=None, help="수목한계 고도 (m). 기본 Δh/2")
    # τ 가 노이즈보다 넓으면 경계가 모자이크가 아니라 흐릿한 띠가 된다 (11/29 τ=1.5, η=2 에서 확인).
    # 경계는 날카롭게(작은 τ) 두고, 경계의 '모양' 은 노이즈가 정하게 한다.
    ap.add_argument("--tau", type=float, default=0.5, help="전이대 폭 (m)")
    ap.add_argument("--noise-amp", type=float, default=3.0, help="η 진폭 (m, 고도 단위)")
    ap.add_argument("--noise-scale", type=float, default=6.0, help="η 가장 큰 무늬 크기 (m)")
    ap.add_argument("--octaves", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--valley", type=float, default=0.0, help="경로 가운데 골짜기 깊이 (m). 0 이면 없음")
    ap.add_argument("--valley-width", type=float, default=0.15, help="골짜기 폭 (L 비율, 가우시안 σ)")
    ap.add_argument("--mode", choices=["altitude", "distance", "linear"], default="altitude")
    ap.add_argument("--K", type=int, default=4, help="중간 웨이포인트 수 (양 끝 제외)")
    ap.add_argument("--placement", choices=["equal-e", "uniform"], default="equal-e",
                    help="웨이포인트 배치: 환경 변화량 등분(기본) / 거리 등분(비교용)")
    ap.add_argument("--alpha", type=float, default=0.3, help="equal-e 에 섞는 균등 배치 비율")
    ap.add_argument("--max-gap", type=float, default=10.0, help="웨이포인트 사이 최대 간격 (m)")
    ap.add_argument("--width", type=float, default=12.0, help="위에서 본 그림·격자의 좌우 폭 (m)")
    ap.add_argument("--grid", type=float, default=0.25, help="2D 격자 간격 (m)")
    a = ap.parse_args()

    envA = json.load(open(a.env_a, encoding="utf-8"))
    envB = json.load(open(a.env_b, encoding="utf-8"))
    gA = json.load(open(a.ground_a, encoding="utf-8"))
    gB = json.load(open(a.ground_b, encoding="utf-8"))
    eA = {k: envA["tail"]["mean"][k] for k in E_KEYS}               # A 는 출구 쪽
    eB = {k: envB["head"]["mean"][k] for k in E_KEYS}               # B 는 입구 쪽
    sA = gA["edges"]["tail"]["slope"]
    sB = gB["edges"]["head"]["slope"]
    hA, hB, L = 0.0, a.dh, a.L
    h0 = a.h0 if a.h0 is not None else (hA + hB) / 2

    x = np.arange(0, L + 1e-9, a.grid)
    t = x / L
    h = hermite(t, hA, hB, sA * L, sB * L)
    if a.valley:
        h = h - a.valley * np.exp(-0.5 * ((t - 0.5) / a.valley_width) ** 2)
    slope = np.gradient(h, x)
    y = np.arange(-a.width / 2, a.width / 2 + 1e-9, a.grid)
    X, Y = np.meshgrid(x, y)
    eta = a.noise_amp * value_noise_2d(X, Y, a.noise_scale, a.octaves, a.seed)
    Hm = np.broadcast_to(h, X.shape)
    if a.mode == "altitude":
        # 방향은 Δh 부호로: 언제나 A 쪽이 w=1. Δh>0 이면 '올라가면 트인 땅'(수목한계선),
        # Δh<0 이면 '내려가면 트인 땅'(해안선 — B 를 해변으로 바꾼 11/30 기본 설정).
        sgn = 1.0 if a.dh >= 0 else -1.0
        W = sigmoid(sgn * (h0 - Hm + eta) / a.tau)
    elif a.mode == "distance":
        # 같은 꼴의 시그모이드를 거리로 구동. 노이즈·폭도 '같은 무게' 가 되게 고도→거리로 환산
        g = max(abs(hB - hA) / L, 1e-6)                             # 평균 기울기 (m/m)
        W = sigmoid(((L / 2 - X) + eta / g) / (a.tau / g))
    else:
        W = np.broadcast_to(1 - x / L, X.shape).copy()
    if a.mode != "linear":
        # 이음새에서 e 가 A·B 실측값과 정확히 같도록, 중앙선 양 끝이 1·0 이 되게 다시 편다.
        # (시그모이드는 양 끝에서 0.99·0.02 처럼 1·0 에 닿지 않는다)
        c = W[len(y) // 2]
        W = np.clip((W - c[-1]) / max(c[0] - c[-1], 1e-6), 0, 1)
    w_c = W[len(y) // 2]                                            # 중앙선
    e_c = mix_e(w_c, eA, eB)

    # 웨이포인트 배치. 🔴 균등 배치는 날카로운 전이를 두 웨이포인트 '사이' 에 통째로 넣는다
    # (11/29: K=4 에서 w 가 x=24 의 0.94 → x=36 의 0.03 으로 한 칸에 다 바뀌었다) — 그러면
    # 그 구간은 LTX 가 양 끝만 보고 채우게 되어 v2 의 '섞기' 가 그대로 돌아온다.
    # equal-e: 누적 변화량 c(x) = α·x/L + (1−α)·∫|dw̄/dx| / 전체 를 K+1 등분한다.
    if a.placement == "uniform":
        xk = np.linspace(0, L, a.K + 2)
    else:
        wm = W.mean(0)
        dv = np.abs(np.diff(wm, prepend=wm[0]))
        cum = np.cumsum(dv)
        cum = cum / cum[-1] if cum[-1] > 0 else x / L
        c = a.alpha * x / L + (1 - a.alpha) * cum
        xk = np.interp(np.linspace(0, 1, a.K + 2), c, x)
    # 🔴 equal-e 만 쓰면 반대로 전이대에 몰려 양쪽에 26 m·25 m 빈 구간이 생긴다 (11/29).
    # 환경이 그대로여도 지형은 오르므로, 그 구간도 짧은 보폭으로 생성해야 한다 (v2 ⑤: 보폭이
    # 길면 LTX 는 전진하지 않는다). 간격이 --max-gap 보다 긴 곳에는 균등하게 더 끼운다.
    filled = [xk[0]]
    for x1 in xk[1:]:
        n = int(np.ceil((x1 - filled[-1]) / a.max_gap))
        filled += list(np.linspace(filled[-1], x1, n + 1)[1:])
    xk = np.array(filled)
    ik = np.clip(np.round(xk / a.grid).astype(int), 0, len(x) - 1)
    ik = np.unique(ik)
    wps = []
    for j, i in enumerate(ik):
        ek = mix_e(W[:, i].mean(), eA, eB)                          # 그 단면의 폭 평균
        wps.append({"k": j, "x_m": float(x[i]), "h_m": float(h[i]), "slope": float(slope[i]),
                    "slope_deg": float(np.degrees(np.arctan(slope[i]))),
                    "w_center": float(w_c[i]), "w_mean": float(W[:, i].mean()),
                    "e": {k: float(v) for k, v in ek.items()}})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"params": vars(a) | {"h0_used": h0, "s_A": sA, "s_B": sB},
           "e_A_tail": eA, "e_B_head": eB,
           "x_m": x.tolist(), "h_m": h.tolist(), "slope": slope.tolist(), "w_center": w_c.tolist(),
           "e_center": {k: np.asarray(v).tolist() for k, v in e_c.items()},
           "waypoints": wps,
           "grid": {"y_m": y.tolist(), "step_m": a.grid, "w": np.round(W, 4).tolist()}}
    json.dump(res, open(out / "field.json", "w", encoding="utf-8"), ensure_ascii=False)

    print(f"s_A(A 출구) {np.degrees(np.arctan(sA)):+.1f}°, s_B(B 입구) {np.degrees(np.arctan(sB)):+.1f}°, "
          f"Δh {a.dh} m, L {L} m, h0 {h0:.1f} m, τ {a.tau} m, 모드 {a.mode}")
    print(f"최대 경사 {np.degrees(np.arctan(np.abs(slope).max())):.1f}°")
    print(" k    x(m)   h(m)  경사    w중앙  w평균  나무  지면  하늘  밝기  색온도")
    for p in wps:
        e = p["e"]
        print(f"{p['k']:2d} {p['x_m']:6.1f} {p['h_m']:6.2f} {p['slope_deg']:+5.1f}° {p['w_center']:.2f}  {p['w_mean']:.2f}  "
              f"{e['나무']:.2f}  {e['지면']:.2f}  {e['하늘']:.2f}  {e['밝기']:.2f}  {e['색온도']:.0f}K")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("wf", [(0.80, 0.68, 0.45), (0.13, 0.45, 0.20)])   # 트인 땅 → 숲
    fig, ax = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw={"height_ratios": [1.2, 1, 1]})
    ax[0].scatter(x, h, c=w_c, cmap=cmap, vmin=0, vmax=1, s=6)
    ax[0].axhline(h0, ls="--", c="k", lw=1, label=f"수목한계 h0 = {h0:.1f} m")
    ax[0].fill_between(x, h0 - a.tau, h0 + a.tau, color="0.5", alpha=0.15, label=f"전이대 ±τ ({a.tau} m)")
    for p in wps:
        ax[0].plot(p["x_m"], p["h_m"], "o", mfc="none", mec="tab:red", ms=10, mew=2)
    ax[0].set_ylabel("고도 h (m)")
    ax[0].set_title(f"모드 {a.mode}: A 출구(x=0, 경사 {np.degrees(np.arctan(sA)):+.1f}°) → B 입구(x={L:.0f}, "
                    f"{np.degrees(np.arctan(sB)):+.1f}°), Δh {a.dh} m" + (f", 골짜기 {a.valley} m" if a.valley else "")
                    + " — 점 색 = w (초록 숲 / 갈색 트인 땅), 빨간 원 = 웨이포인트")
    ax[0].legend(loc="upper left")
    ax[0].grid(alpha=0.3)
    ax[1].imshow(W, extent=[0, L, y[0], y[-1]], origin="lower", cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax[1].axhline(0, c="w", lw=0.8, ls=":")
    ax[1].set_ylabel("옆 위치 (m)")
    ax[1].set_title("위에서 본 w(x, y) — 노이즈 η 가 경계를 모자이크로 만든다 (분할 지도의 재료)")
    for k, c in (("나무", "tab:green"), ("지면", "tab:brown"), ("하늘", "tab:blue"), ("밝기", "0.3")):
        ax[2].plot(x, e_c[k], c=c, label=k)
    ax[2].set_xlabel("경로 x (m)")
    ax[2].set_ylabel("환경값 (중앙선)")
    ax[2].legend(loc="center right")
    ax[2].grid(alpha=0.3)
    for p in wps:
        ax[2].axvline(p["x_m"], c="tab:red", lw=0.8, ls=":")
    fig.tight_layout()
    fig.savefig(out / "field.png", dpi=100)
    print("→", out)


if __name__ == "__main__":
    import matplotlib
    from matplotlib import font_manager
    for f in ("C:/Windows/Fonts/malgun.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"):
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            matplotlib.rcParams["axes.unicode_minus"] = False
            break
    main()
