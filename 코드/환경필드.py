#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ③ 환경 필드 — A 출구와 B 입구 사이의 지형과, 성분마다 따로 구동되는 가중치 w_k(x, y) 를 정한다.

🔴 11/30 리뷰 (계획 v3.12) 로 바뀐 것 — 성분별 구동
   전에는 w 하나가 모든 것을 정했다: e = w·e_A + (1−w)·e_B 는 e 공간의 '직선 하나' 라
   나무가 30 % 줄어드는 곳에서 모래·하늘·색온도도 정확히 30 % 씩 바뀌었다. 실제 해안은
   나무가 먼저 사라지고, 풀 덮인 모래언덕을 지나, 맨 모래는 바다 가까이에서야 나온다.
   그래서 성분 k 마다 자기 구동 변수 d_k 와 전이 위치 c_k, 폭 τ_k, 노이즈 η_k 를 갖는다.

    h(x)     = Hermite(0, Δh, s_A·L, s_B·L)                      고도 (+ 선택: 골짜기)
    c(x)     = c_A + (c_B − c_A)·x/L                             가로 경사 → 지형 z = h(x) + c(x)·y
    d_k      ∈ { 고도 h,  바다까지 거리 m = x_sea − x,  지형 경사 |∇z| (도) }
    w_k      = σ( s_k · (d_k − c_k − η_k) / τ_k )                s_k = sign(d_k(A) − d_k(B)) → A 쪽이 늘 1
               그 뒤 중앙선 양 끝이 1·0 이 되게 다시 편다 (이음새에서 실측값과 같게)

    성분        구동 변수         근거                               대리 세계에서 정하는 것
    나무        고도              수목한계선                         나무 남길 확률·키
    야자        바다 거리         해안 식생                          야자수 비율
    모래        바다 거리         모래는 바다가 만든다                지면 종류(모래), 길이 모래에 묻힘
    녹색        지형 경사         급경사·염분은 풀을 줄인다 (경사 항)   지면 색 목표 (대리 세계 형태는 안 바꾼다)
    화풍 w_s    성분 평균         '어느 장면에 가까운가'               텍스트·IP-Adapter 가중치 (키프레임_생성.py 의 w)
    개체 w_o    --obj-driver      12/02 리뷰 문제 3: 개체마다 출처 세계   대리세계_사양.py --origin 의 출처 세계 확률
               (기본 mean = 네 성분 평균)  (A/B) 를 이 하나로 뽑는다 — 클래스·모양·크기·문장이 모두 따라간다
               웨이포인트 배치·화풍에는 넣지 않는다 (옛 필드와 같은 웨이포인트)

   - 여기서 내는 w_k 는 단위 없는 가중치다. 실제 세계 매개변수(나무 밀도 등)는 대리세계_사양.py 가
     보정값(대리세계_보정.py)으로 바꾼다. 화면 비율 목표 e(x) 는 대리 세계를 렌더해서 얻는다 —
     하늘처럼 섞을 수 없는 화면량을 섞지 않기 위해서다 (v3.12 문제 2). 아래 e_est 는 참고용 근사다.
   - 웨이포인트 배치(equal-e)는 이제 성분별 변화량 √(평균_k (Δw̄_k)²) 를 누적한다 — 전에는 이름만
     equal-e 이고 실제로는 w 하나의 변화량이었다 (v3.12 문제 7).
   - 비교 모드 (v3.5 비교군·절제):
       drivers   본 방법 — 성분별 구동
       altitude  11/30 이전 방법 — 모든 성분이 고도 하나의 w 를 함께 쓴다 ('성분별 구동' 절제)
       distance  같은 시그모이드를 x 로 구동 (중점 L/2), 모든 성분 공통 — 거리 구동
       linear    w = 1 − x/L (노이즈 없음), 모든 성분 공통 — B3

입력: 환경값 summary.json(A·B), 지면 ground.json(A·B)
출력 (--out 디렉터리):
  field.json  설계 변수, 중앙선 표본별 h·경사·w_k·e_est, 웨이포인트, 2D 격자 (grid.w = 화풍 w_s,
              grid.components = 성분별 w_k)
  field.png   고도 단면 / 위에서 본 w_나무·w_모래 / 중앙선 w_k 곡선

예:
  python 코드/환경필드.py --env-a 결과/v3/환경값/A/summary.json --env-b 결과/v3/환경값/B/summary.json \\
      --ground-a 결과/v3/지면/A/ground.json --ground-b 결과/v3/지면/B/ground.json \\
      --width 40 --grid 0.5 --out 결과/v3/필드/대리세계
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

E_KEYS = ["나무", "지면", "하늘", "기타", "야자비율", "모래비율", "길비율", "지면녹색도", "밝기", "색온도"]
COMPONENTS = ["나무", "야자", "모래", "녹색"]
# e 성분 → 그것을 움직이는 가중치 (e_est 근사용. 화면 비율 넷은 대리 세계 렌더가 진짜 목표다)
E_DRIVER = {"나무": "나무", "지면": "나무", "하늘": "나무", "기타": "나무", "야자비율": "야자",
            "모래비율": "모래", "길비율": "모래", "지면녹색도": "녹색", "밝기": "화풍", "색온도": "화풍"}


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
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def renorm_centerline(W, iy0):
    """중앙선 양 끝이 1·0 이 되게 다시 편다. 양 끝 차이가 작으면 (그 성분은 A·B 가 같은 구동값) 그대로 둔다."""
    c = W[iy0]
    if abs(c[0] - c[-1]) < 0.2:
        return W
    return np.clip((W - c[-1]) / (c[0] - c[-1]), 0, 1)


def load_e(summary, part):
    """summary.json 의 e. 11/30 이전 형식(닫히지 않음, 구성 비율 없음)이면 가능한 것만 채우고 알린다."""
    m = summary[part]["mean"]
    e, missing = {}, []
    for k in E_KEYS:
        v = m.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            missing.append(k)
            v = None
        e[k] = v
    if e["기타"] is None and None not in (e["나무"], e["지면"], e["하늘"]):
        e["기타"] = max(0.0, 1 - e["나무"] - e["지면"] - e["하늘"])        # 옛 형식: 길이 기타에 섞여 있다
    return e, missing


def mix(w, eA, eB, k):
    if eA[k] is None or eB[k] is None:
        return None
    if k == "색온도":
        return 1e6 / (w * (1e6 / eA[k]) + (1 - w) * (1e6 / eB[k]))
    return w * eA[k] + (1 - w) * eB[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-a", required=True)
    ap.add_argument("--env-b", required=True)
    ap.add_argument("--ground-a", required=True)
    ap.add_argument("--ground-b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["drivers", "altitude", "distance", "linear"], default="drivers")
    # 지형
    ap.add_argument("--dh", type=float, default=-6.0,
                    help="B 입구가 A 출구보다 몇 m 높은가 (설계). 음수 = 해변처럼 내려간다 (B=207 해변, 입구 경사 −5.9°)")
    ap.add_argument("--L", type=float, default=60.0, help="A 출구~B 입구 경로 길이 (m, 설계)")
    ap.add_argument("--valley", type=float, default=0.0, help="경로 가운데 골짜기(음수면 둔덕) 깊이 (m). 0 이면 없음")
    ap.add_argument("--valley-width", type=float, default=0.15, help="골짜기 폭 (L 비율, 가우시안 σ)")
    # 나무 — 고도 구동 (11/30 이전의 w 와 같다)
    # τ 가 노이즈보다 넓으면 경계가 모자이크가 아니라 흐릿한 띠가 된다 (11/29 τ=1.5, η=2 에서 확인).
    ap.add_argument("--h0", type=float, default=None, help="나무 전이 고도 (m). 기본 Δh/2")
    ap.add_argument("--tau", type=float, default=0.5, help="나무 전이대 폭 (m, 고도)")
    ap.add_argument("--noise-amp", type=float, default=3.0, help="나무 η 진폭 (m, 고도)")
    # 야자·모래 — 바다 거리 구동
    ap.add_argument("--sea-x", type=float, default=None, help="해안선 위치 x (m, 설계). 기본 L + 30")
    ap.add_argument("--palm-c", type=float, default=50.0, help="야자가 나타나기 시작하는 바다 거리 (m)")
    ap.add_argument("--sand-c", type=float, default=45.0, help="맨 모래가 나타나는 바다 거리 (m) — 야자보다 바다 쪽")
    ap.add_argument("--sea-tau", type=float, default=3.0, help="바다 거리 전이대 폭 (m)")
    ap.add_argument("--sea-noise", type=float, default=8.0, help="바다 거리 η 진폭 (m)")
    # 녹색 — 지형 경사 구동 (문서에만 있던 '경사 항')
    ap.add_argument("--slope-c", type=float, default=None, help="녹색 전이 경사 (도). 기본 = A·B 경계 경사 평균")
    ap.add_argument("--slope-tau", type=float, default=2.0, help="경사 전이대 폭 (도)")
    ap.add_argument("--slope-noise", type=float, default=3.0, help="경사 η 진폭 (도)")
    # 공통
    ap.add_argument("--noise-scale", type=float, default=6.0, help="η 가장 큰 무늬 크기 (m)")
    ap.add_argument("--octaves", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--K", type=int, default=4, help="중간 웨이포인트 수 (양 끝 제외)")
    ap.add_argument("--placement", choices=["equal-e", "uniform"], default="equal-e",
                    help="웨이포인트 배치: 성분별 변화량 등분(기본) / 거리 등분(비교용)")
    ap.add_argument("--uniform-mix", "--alpha", dest="uniform_mix", type=float, default=0.3,
                    help="equal-e 에 섞는 균등 배치 비율 (--alpha 는 옛 이름 — 경사 항 α 와 헷갈려 바꿨다)")
    ap.add_argument("--max-gap", type=float, default=10.0, help="웨이포인트 사이 최대 간격 (m)")
    ap.add_argument("--obj-driver", choices=["mean", "altitude", "sea"], default="mean",
                    help="'개체' 성분 (출처 세계 확률): mean = 네 성분 평균, altitude = w_나무 와 같게, sea = w_야자 와 같게")
    ap.add_argument("--width", type=float, default=12.0, help="격자 좌우 폭 (m)")
    ap.add_argument("--grid", type=float, default=0.25, help="2D 격자 간격 (m)")
    a = ap.parse_args()

    envA = json.load(open(a.env_a, encoding="utf-8"))
    envB = json.load(open(a.env_b, encoding="utf-8"))
    gA = json.load(open(a.ground_a, encoding="utf-8"))
    gB = json.load(open(a.ground_b, encoding="utf-8"))
    eA, missA = load_e(envA, "tail")                                # A 는 출구 쪽
    eB, missB = load_e(envB, "head")                                # B 는 입구 쪽
    if missA or missB:
        print(f"⚠️ 환경값이 11/30 이전 형식이다 — 없는 성분 A {missA} / B {missB}. "
              f"환경값_측정.py 를 다시 돌리면 채워진다 (그 성분의 e_est 는 비워 둔다)")
    sA = gA["edges"]["tail"]["slope"]
    sB = gB["edges"]["head"]["slope"]
    cA = gA["edges"]["tail"]["cross_slope_left_up"]
    cB = gB["edges"]["head"]["cross_slope_left_up"]
    hA, hB, L = 0.0, a.dh, a.L
    h0 = a.h0 if a.h0 is not None else (hA + hB) / 2
    sea_x = a.sea_x if a.sea_x is not None else L + 30.0

    x = np.arange(0, L + 1e-9, a.grid)
    t = x / L
    h = hermite(t, hA, hB, sA * L, sB * L)
    if a.valley:
        h = h - a.valley * np.exp(-0.5 * ((t - 0.5) / a.valley_width) ** 2)
    slope = np.gradient(h, x)
    cross = cA + (cB - cA) * t
    y = np.arange(-a.width / 2, a.width / 2 + 1e-9, a.grid)
    iy0 = int(np.argmin(np.abs(y)))
    X, Y = np.meshgrid(x, y)

    # 구동 변수 (ny, nx)
    Hm = np.broadcast_to(h, X.shape)
    Msea = sea_x - X                                                # 바다까지 거리 (m)
    Sdeg = np.broadcast_to(np.degrees(np.arctan(np.hypot(slope, cross))), X.shape)   # 지형 경사 (도)
    slope_c = a.slope_c if a.slope_c is not None else float((Sdeg[iy0, 0] + Sdeg[iy0, -1]) / 2)

    def noise(amp, k):
        return amp * value_noise_2d(X, Y, a.noise_scale, a.octaves, a.seed + 101 * k)

    def driven(d, c, tau, amp, k):
        s = np.sign(d[iy0, 0] - d[iy0, -1]) or 1.0                  # A 쪽이 1 이 되는 방향
        # s·(d − c − η): 나무(k=0)는 11/30 이전 식 sgn·(h0 − h + η) 과 노이즈까지 똑같다 (같은 시드면 같은 필드)
        return renorm_centerline(sigmoid(s * (d - c - noise(amp, k)) / tau), iy0)

    comps = {}
    if a.mode == "drivers":
        comps["나무"] = driven(Hm, h0, a.tau, a.noise_amp, 0)
        comps["야자"] = driven(Msea, a.palm_c, a.sea_tau, a.sea_noise, 1)
        comps["모래"] = driven(Msea, a.sand_c, a.sea_tau, a.sea_noise, 2)
        comps["녹색"] = driven(Sdeg, slope_c, a.slope_tau, a.slope_noise, 3)
    else:
        if a.mode == "altitude":                                    # 11/30 이전: 고도 하나가 전부
            W = driven(Hm, h0, a.tau, a.noise_amp, 0)
        elif a.mode == "distance":
            g = max(abs(hB - hA) / L, 1e-6)                         # 노이즈·폭을 고도→거리로 환산해 '같은 무게'
            W = renorm_centerline(sigmoid(((L / 2 - X) + noise(a.noise_amp, 0) / g) / (a.tau / g)), iy0)
        else:
            W = np.broadcast_to(1 - x / L, X.shape).copy()
        comps = {k: W for k in COMPONENTS}
    comps["화풍"] = np.mean([comps[k] for k in COMPONENTS], axis=0)
    comps["개체"] = {"mean": comps["화풍"], "altitude": comps["나무"], "sea": comps["야자"]}[a.obj_driver].copy()

    # 웨이포인트 배치. 🔴 균등 배치는 날카로운 전이를 두 웨이포인트 '사이' 에 통째로 넣는다 (11/29).
    # equal-e: 성분별 열 평균 w̄_k 의 변화량 √(평균_k (Δw̄_k)²) 를 누적해 등분 (+ 균등 배치를 섞는다).
    if a.placement == "uniform":
        xk = np.linspace(0, L, a.K + 2)
    else:
        dv = np.sqrt(np.mean([np.diff(comps[k].mean(0), prepend=comps[k].mean(0)[0]) ** 2 for k in COMPONENTS], axis=0))
        cum = np.cumsum(dv)
        cum = cum / cum[-1] if cum[-1] > 0 else t
        c = a.uniform_mix * t + (1 - a.uniform_mix) * cum
        xk = np.interp(np.linspace(0, 1, a.K + 2), c, x)
    # 🔴 equal-e 만 쓰면 전이대에 몰려 양쪽에 큰 빈 구간이 생긴다 (11/29) → 최대 간격으로 채운다.
    filled = [xk[0]]
    for x1 in xk[1:]:
        n = int(np.ceil((x1 - filled[-1]) / a.max_gap))
        filled += list(np.linspace(filled[-1], x1, n + 1)[1:])
    ik = np.unique(np.clip(np.round(np.array(filled) / a.grid).astype(int), 0, len(x) - 1))

    def e_est(ws):
        return {k: mix(ws[E_DRIVER[k]], eA, eB, k) for k in E_KEYS}

    wps = []
    for j, i in enumerate(ik):
        wc = {k: float(comps[k][iy0, i]) for k in comps}
        wm = {k: float(comps[k][:, i].mean()) for k in comps}
        wps.append({"k": j, "x_m": float(x[i]), "h_m": float(h[i]), "slope": float(slope[i]),
                    "slope_deg": float(np.degrees(np.arctan(slope[i]))), "sea_m": float(sea_x - x[i]),
                    "w_center": wc["화풍"], "w_mean": wm["화풍"],              # 키프레임_생성.py 가 읽는 화풍 가중치
                    "w_comp_center": wc, "w_comp_mean": wm, "e_est": e_est(wm)})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    e_center = {k: [mix(comps[E_DRIVER[k]][iy0, i], eA, eB, k) for i in range(len(x))] for k in E_KEYS}
    res = {"version": 2,
           "params": vars(a) | {"h0_used": h0, "sea_x_used": sea_x, "slope_c_used": slope_c,
                                "s_A": sA, "s_B": sB, "cross_A": cA, "cross_B": cB},
           "components": COMPONENTS + ["화풍", "개체"],
           "e_A_tail": eA, "e_B_head": eB,
           "x_m": x.tolist(), "h_m": h.tolist(), "slope": slope.tolist(), "cross_slope": cross.tolist(),
           "w_center": comps["화풍"][iy0].tolist(),
           "w_comp_center": {k: comps[k][iy0].tolist() for k in comps},
           "e_est_center": e_center,
           "waypoints": wps,
           "grid": {"y_m": y.tolist(), "step_m": a.grid, "w": np.round(comps["화풍"], 4).tolist(),
                    "components": {k: np.round(comps[k], 4).tolist() for k in COMPONENTS + ["개체"]}}}
    json.dump(res, open(out / "field.json", "w", encoding="utf-8"), ensure_ascii=False)

    print(f"모드 {a.mode}: Δh {a.dh} m, L {L} m, 나무 전이 고도 {h0:.1f} m (τ {a.tau}), 해안선 x = {sea_x:.0f} m "
          f"(야자 {a.palm_c} m·모래 {a.sand_c} m 앞, τ {a.sea_tau}), 녹색 전이 경사 {slope_c:.1f}° (τ {a.slope_tau})")
    print(f"경계 경사: A 길 방향 {np.degrees(np.arctan(sA)):+.1f}°·가로 {np.degrees(np.arctan(cA)):+.1f}° / "
          f"B 길 방향 {np.degrees(np.arctan(sB)):+.1f}°·가로 {np.degrees(np.arctan(cB)):+.1f}°")
    print(" k    x(m)   h(m)  바다(m)  " + "  ".join(f"w_{k}" for k in COMPONENTS) + "  w_화풍")
    for p in wps:
        print(f"{p['k']:2d} {p['x_m']:6.1f} {p['h_m']:6.2f} {p['sea_m']:7.1f}   "
              + "  ".join(f"{p['w_comp_mean'][k]:5.2f}" for k in COMPONENTS) + f"  {p['w_mean']:5.2f}")
    # 성분이 실제로 따로 움직이는가 — 중앙선에서 w=0.5 를 지나는 위치
    for k in COMPONENTS:
        wc = comps[k][iy0]
        cross_x = x[np.argmax(wc < 0.5)] if (wc < 0.5).any() else float("nan")
        print(f"  {k}: 중앙선에서 w = 0.5 를 지나는 곳 x ≈ {cross_x:.1f} m")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("wf", [(0.80, 0.68, 0.45), (0.13, 0.45, 0.20)])   # B 쪽 → A 쪽
    fig, ax = plt.subplots(4, 1, figsize=(13, 13), gridspec_kw={"height_ratios": [1.1, 1, 1, 1.1]})
    ax[0].scatter(x, h, c=comps["나무"][iy0], cmap=cmap, vmin=0, vmax=1, s=6)
    ax[0].axhline(h0, ls="--", c="k", lw=1, label=f"나무 전이 고도 h0 = {h0:.1f} m")
    for p in wps:
        ax[0].plot(p["x_m"], p["h_m"], "o", mfc="none", mec="tab:red", ms=10, mew=2)
    ax[0].set_ylabel("고도 h (m)")
    ax[0].set_title(f"모드 {a.mode}: A 출구(x=0) → B 입구(x={L:.0f}), Δh {a.dh} m, 해안선 x={sea_x:.0f} m"
                    + (f", 골짜기 {a.valley} m" if a.valley else "") + " — 점 색 = w_나무, 빨간 원 = 웨이포인트")
    ax[0].legend(loc="upper right")
    ax[0].grid(alpha=0.3)
    for r, k in ((1, "나무"), (2, "모래")):
        ax[r].imshow(comps[k], extent=[0, L, y[0], y[-1]], origin="lower", cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax[r].axhline(0, c="w", lw=0.8, ls=":")
        ax[r].set_ylabel("옆 위치 (m)")
        ax[r].set_title(f"위에서 본 w_{k}(x, y)" + (" — 고도 구동" if k == "나무" else " — 바다 거리 구동")
                        + " (초록 = A 쪽, 모래색 = B 쪽)")
    for k, col in (("나무", "tab:green"), ("야자", "tab:olive"), ("모래", "tab:orange"), ("녹색", "tab:cyan"),
                   ("화풍", "k")):
        ax[3].plot(x, comps[k][iy0], c=col, lw=2 if k == "화풍" else 1.3, label=f"w_{k}")
    for p in wps:
        ax[3].axvline(p["x_m"], c="tab:red", lw=0.8, ls=":")
    ax[3].set_xlabel("경로 x (m)")
    ax[3].set_ylabel("중앙선 w_k")
    ax[3].legend(loc="center right")
    ax[3].grid(alpha=0.3)
    ax[3].set_title("성분마다 다른 곳에서 바뀐다 — 화풍 = 성분 평균 (텍스트·IP-Adapter 가중치)")
    fig.tight_layout()
    fig.savefig(out / "field.png", dpi=100)
    print("→", out)


if __name__ == "__main__":
    import matplotlib
    from matplotlib import font_manager
    for f in ("C:/Windows/Fonts/malgun.ttf", "/mnt/c/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc"):
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            matplotlib.rcParams["axes.unicode_minus"] = False
            break
    main()
