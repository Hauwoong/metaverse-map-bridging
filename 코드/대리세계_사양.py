#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④ 대리 세계 사양 — 환경 필드 하나에서 Unity 가 그대로 짓는 3D 세계의 사양(JSON)을 만든다.

Unity 는 이 JSON 을 읽기만 한다 (`unity/ProxyWorld/Assets/Editor/ProxyWorldBuilder.cs`).
세계를 정하는 숫자는 모두 여기서 나오므로, 키프레임·평가·Unity 시연이 같은 세계를 본다.

담는 것
  terrain   높이맵 z(x, y) = h(x) + c(x)·y            c = 가로 경사, A 출구 → B 입구 선형 보간
            (y 는 왼쪽 +, 지면_고도_측정.py 의 가로 경사와 같은 부호)
  🔴 11/30 리뷰 (계획 v3.12): 성분마다 자기 가중치를 쓴다 (환경필드.py 의 grid.components).
     세계 매개변수 θ 는 A·B 끝에서 보정한 값(--calib, 대리세계_보정.py)으로 섞는다 — 화면 비율을
     섞지 않고 세계를 섞은 뒤 렌더해서 화면 비율 목표를 얻는다 (하늘은 저절로 맞는다).
  ground    칸마다 지면 종류 (ADE20K 클래스). w_모래 < 0.5 → sand, 아니면 earth.
            길 띠(|y| < --path-half)는 w_모래 ≥ 0.5 인 동안 path — 길이 모래에 묻혀 사라진다 (e 의 길비율).
            — w 에는 노이즈 η 가 이미 들어 있어 경계가 모자이크다
  trees     Poisson disk 후보 중 확률 ρ = w_나무·ρ_A + (1−w_나무)·ρ_B 로 남긴다.
            키는 w_나무 로 줄인다 (전이대의 나무는 낮다). 걷는 길(|y| < --path-half) 은 비운다.
            야자수 확률 π = w_야자·π_A + (1−w_야자)·π_B.
            🔴 12/01 (계획 '12/01 리뷰', 시험 T2): --shrub 이면 야자가 아닌 나무 중 덤불 확률
               σ = w_야자·σ_A + (1−w_야자)·σ_B 로 덤불(shrub — 낮고 넓은 잎 덩어리)을 둔다. σ = 덤불/(나무−야자),
               실측 덤불비율(환경값_측정.py '덤불', ADE plant)에서. B 의 비야자를 활엽수로 지으면 '나무 윤곽 +
               야자·덤불 문장' 으로 혼종이 나왔다 (wp05_R). 덤불 결정과 덤불 모양은 따로 된 난수로 뽑는다 —
               배치·키·활엽수 모양은 --shrub 없이 지은 세계와 같고 종만 바뀐다 (T0 ↔ T2 통제 비교).
            나무마다 seg (생성 조건 분할 색) 와 kind_seg (채점용 종 분할 색) 를 적는다. --kind-seg 면 seg = kind_seg
            (broadleaf → tree, palm → palm, shrub → plant), 아니면 seg = tree (11/30 까지와 같다).
            🔴 12/02 일반 구조: 종 목록은 코드에 박지 않고 식생_클래스.json (규칙은 식생_클래스.py 머리말) —
               클래스마다 ADE 이름·색, 모양, 몫 s 의 실측 키(ratio)·구동 성분(driver)·난수열(stream). 위 π·σ 는
               그 표의 야자·덤불 행이다. --shrub = --kinds shrub, --shrub-a/-b = --share shrub=A,B.
               옛 코드와 같은 세계가 나오는 것을 6 구성(플래그 없음 · T2 · 덤불 보정 · 보정 전용 · 명령행 몫 · 실측 없음)에서 확인.
            빌더는 두 장을 렌더한다: <이름>_seg.png (생성 조건), <이름>_kind.png (채점 — 종_일치율.py).
            모양 (v3, 11/30 진단): 부품 목록 — 원기둥(cyl)과 타원체(ell)를 위치·축·크기로. 빌더는 놓기만 한다.
              숲 쪽  기울어진 줄기(가늘어지는 3마디) + 위로 뻗는 가지 3~5개 + 가지 끝마다 작은 잎 덩어리 1~3개
                     → 실루엣이 울퉁불퉁하고 덩어리 사이로 하늘이 보인다.
              해변 쪽 야자수: 휜 가는 줄기 5마디 + 납작한 잎자루 7~10개(처진다). 고를 확률 = (1 − w)^2.
              잎 덩어리가 작으면 화면 속 나무 비율이 필드 목표의 절반으로 떨어진다 (첫 시도 wp04 0.11 vs 0.36) — 덩어리 2~4개, 너비 0.16~0.26 H.
            🔴 v2 의 '굵은 줄기 + 공 2~3개' 는 ControlNet 을 세게 걸면 우산·빗자루 나무를 강제했고(R1),
               약하게 걸면 그림 나무와 대리 나무가 어긋나 연쇄가 그 자리를 보존하지 못했다 (전이 구간 나무 일치 0.05~0.22).
  cameras   웨이포인트마다 길 위 --eye m 높이, 진행 방향(+x)을 본다. field.json 의 웨이포인트 그대로.
  calib     보정용 카메라 (calA0~2 = A 쪽 끝 안, calB0~2 = B 쪽 끝 안). 화각·고개 각도는 실제 촬영값
            (ground.json 의 vfov_deg·edges.pitch_deg) — 실측 e 와 같은 조건으로 렌더한다 (v3.12 문제 5).
            --calib-only 면 빌더가 이것만 렌더한다 (대리세계_보정.py 가 쓴다).
  substeps  웨이포인트 사이 중간 카메라 (--substep m 이하 간격, 이름 wpKK_sJ). 키프레임 연쇄가 8 m 를 한 번에
            건너면 화면 대부분이 새로 보이거나 2 배 넘게 늘어난다 (11/30) — 짧은 걸음으로 나눠 건넌다.
  sides     정면 카메라(웨이포인트·중간)마다 좌·우로 --side-yaw 도 돌린 카메라 (이름 <정면>_L, <정면>_R, base = 정면 이름).
            연쇄가 정면 한 장뿐이면 3DGS 다리 구간이 레일이 된다 (v3.12) — 같은 자리 정면과 직전 걸음 옆 뷰에서 옮겨 그린다.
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
import importlib.util
import json
from pathlib import Path

import numpy as np

# 12/02: 식생 종(활엽수·야자·덤불 …)은 코드에 박지 않고 식생_클래스.json 에서 (계획 '12/01 리뷰' 일반 구조)
_v = importlib.util.spec_from_file_location("veg", Path(__file__).resolve().parent / "식생_클래스.py")
veg = importlib.util.module_from_spec(_v)
_v.loader.exec_module(veg)

# ADE20K (mmsegmentation ade.py) 색표 중 쓰는 것 — 하늘·지면 + 식생 클래스 표의 색
ADE = {"sky": [6, 230, 230], veg.BASE["ade"]: veg.ADE_RGB[veg.BASE["ade"]],
       "earth": [120, 120, 70], "sand": [160, 150, 20], "grass": [4, 250, 7], "path": [255, 31, 0], "rock": [255, 41, 10]}
ADE.update({k: v for k, v in veg.ADE_RGB.items() if k not in ADE})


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


def shrub_parts(base, rng):
    """덤불: 땅에 붙은 낮고 넓은 잎 덩어리 2~5개 (실제 B 해변의 low shrubs). 키 0.6~1.6 m, 너비 1~2.5 m."""
    parts = []
    Hs = rng.uniform(0.6, 1.6)
    Ws = rng.uniform(1.0, 2.5)
    for _ in range(int(rng.integers(2, 6))):
        off = np.array([*rng.normal(scale=Ws * 0.25, size=2), 0.0])
        wd = Ws * rng.uniform(0.45, 0.8)
        ht = Hs * rng.uniform(0.6, 1.0)
        ax = _unit(np.array([0, 0, 1.0]) + rng.normal(scale=0.15, size=3))
        parts.append(_part("ell", base + off + np.array([0, 0, ht * 0.35]), ax, _perp(ax, rng),
                           (wd, ht, wd * rng.uniform(0.7, 1.0))))
    return parts, Hs


def round_tree_parts(base, rng, H, crown):
    """B 해변의 둥근 나무 (12/02, B overlay): 짧은 줄기 + 촘촘한 둥근 덩어리 수관. 키 H, 수관 폭 = crown·H."""
    parts = []
    r0 = 0.08 + 0.02 * H
    ht = H * rng.uniform(0.3, 0.45)
    lean = np.radians(rng.uniform(0, 8))
    az = rng.uniform(0, 2 * np.pi)
    up = _unit(np.array([np.sin(lean) * np.cos(az), np.sin(lean) * np.sin(az), np.cos(lean)]))
    p = base - np.array([0, 0, 0.3])
    q = p + up * (ht + 0.3)
    parts.append(_seg(p, q, r0, rng))
    R = crown * H / 2                                # 수관 반지름 (가로)
    Rv = (H - ht) / 2                                # 수관 반지름 (세로)
    c = q + np.array([0, 0, Rv * 0.9])
    parts.append(_part("ell", c, np.array([0, 0, 1.0]), _perp(np.array([0, 0, 1.0]), rng),
                       (2 * R * 0.85, 2 * Rv * 0.85, 2 * R * 0.85)))      # 가운데 큰 덩어리 — 수관이 닫힌다
    for _ in range(int(rng.integers(4, 8))):         # 가장자리 덩어리 — 윤곽이 울퉁불퉁
        d = _unit(rng.normal(size=3) * np.array([1, 1, 0.6]))
        cc = c + d * np.array([R, R, Rv]) * rng.uniform(0.45, 0.7)
        s_ = rng.uniform(0.45, 0.7)
        ax = _unit(np.array([0, 0, 1.0]) + rng.normal(scale=0.3, size=3))
        parts.append(_part("ell", cc, ax, _perp(ax, rng), (2 * R * s_, 2 * Rv * s_, 2 * R * s_ * rng.uniform(0.8, 1.1))))
    return parts


def _lumps_on(c, axis, fwd, size, rng, n, s_lo, s_hi, core=0.75, zmin=-1.0):
    """12/04 --lumpy: 매끈한 타원체 하나를 '안쪽 닫힌 덩어리 + 겉의 작은 잎 덩어리 n 개' 로 바꾼다.
    가까이서 매끈한 타원체는 깊이 조건에서 풍선 면이 돼 '거대한 잎 한 장'·'선인장' 으로 그려졌다 (hyb_* wp07_L·wp05_L).
    덩어리 지름 = 타원체 반지름 × U(s_lo, s_hi), 중심은 겉면(0.8~0.95) 위, zmin = 아래쪽 한계 (단위 구 z)."""
    a = _unit(np.asarray(axis, float))
    f = _unit(np.asarray(fwd, float) - np.dot(fwd, a) * a)
    s = np.cross(a, f)
    rw, rh, rf = size[0] / 2, size[1] / 2, size[2] / 2      # s·a·f 방향 반지름
    parts = [_part("ell", c, a, f, (size[0] * core, size[1] * core, size[2] * core))]
    rm = (rw + rh + rf) / 3
    for _ in range(n):
        d = _unit(rng.normal(size=3))
        if d[2] < zmin:
            d[2] = -d[2]
        r_ = rng.uniform(0.8, 0.95)
        p = c + (s * d[0] * rw + a * d[2] * rh + f * d[1] * rf) * r_
        dia = 2 * rm * rng.uniform(s_lo, s_hi)
        ax = _unit(a + rng.normal(scale=0.4, size=3))
        parts.append(_part("ell", p, ax, _perp(ax, rng), (dia, dia * rng.uniform(0.7, 1.0), dia * rng.uniform(0.8, 1.1))))
    return parts


def lumpy(parts, kind, rng):
    """12/04 --lumpy: 둥근 나무(round_tree)·덤불(shrub) 의 타원체를 울퉁불퉁하게. 줄기(cyl)는 그대로.
    rng 는 개체 자리로 시드한 따로 난수라 세계 배치(주 난수 소비)는 --lumpy 없을 때와 같다."""
    out = []
    ells = [p for p in parts if p["kind"] == "ell"]
    for p in parts:
        if p["kind"] != "ell":
            out.append(p)
            continue
        c = np.array([p["cx"], p["cy"], p["cz"]])
        ax, fw = np.array([p["ax"], p["ay"], p["az"]]), np.array([p["fx"], p["fy"], p["fz"]])
        size = (p["sx"], p["sy"], p["sz"])
        if kind == "round_tree":
            if p is not ells[0]:
                continue                                     # 가장자리 큰 덩어리는 버리고 가운데 덩어리 겉을 잎 덩어리로 덮는다
            out += _lumps_on(c, ax, fw, size, rng, int(rng.integers(40, 56)), 0.28, 0.42, core=0.8, zmin=-0.6)
        else:                                                # shrub: 덩어리마다
            out += _lumps_on(c, ax, fw, size, rng, int(rng.integers(8, 13)), 0.35, 0.55, core=0.75, zmin=-0.2)
    return out


def palm_dense_parts(base, rng, H, crown):
    """B 해변의 야자 (12/02, B overlay): 휜 줄기 + 촘촘한 수관 — 잎자루 12~18 개, 두 겹(위로 뻗는 것·처진 것),
    폭 0.9~1.4 m·두께 0.12 m, 길이 = crown·H. 11/30 palm_parts (7~10 개, 두께 0.06 m) 는 분할에서 가는 선 몇 개라
    '풍차 야자' 가 됐다."""
    parts = []
    az = rng.uniform(0, 2 * np.pi)
    bend = np.array([np.cos(az), np.sin(az), 0.0]) * rng.uniform(0.1, 0.3)
    p = base - np.array([0, 0, 0.3])
    n = 5
    for i in range(n):
        d = _unit(np.array([0, 0, 1.0]) + bend * (i + 1) / n)
        q = p + d * (H + 0.3) / n
        parts.append(_seg(p, q, 0.2 - 0.015 * i, rng))
        p = q
    top = p
    parts.append(_part("ell", top, np.array([0, 0, 1.0]), _perp(np.array([0, 0, 1.0]), rng), (0.9, 0.9, 0.9)))
    nf = int(rng.integers(12, 19))
    for j in range(nf):
        a_ = 2 * np.pi * j / nf + rng.uniform(-0.2, 0.2)
        el = np.radians(rng.uniform(5, 35) if j % 2 == 0 else rng.uniform(-50, -10))   # 두 겹
        d = _unit(np.array([np.cos(a_) * np.cos(el), np.sin(a_) * np.cos(el), np.sin(el)]))
        Lf = crown * H * rng.uniform(0.85, 1.1)
        side = _unit(np.cross(d, np.array([0, 0, 1.0])))
        thin = _unit(np.cross(side, d))
        parts.append(_part("ell", top + d * Lf * 0.5 - np.array([0, 0, 0.15 * Lf]) * max(0, -np.sin(el)),
                           d, thin, (rng.uniform(0.9, 1.4), Lf, 0.12)))
    return parts


def box_parts(center_xy, z, W, D, H, sink=2.0):
    """건물 (12/02): 길 방향(+x) 길이 W, 옆(y) 깊이 D, 높이 H 의 상자. 비탈에서 뜨지 않게 sink m 묻는다."""
    up, fwd = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    Ht = H + sink
    c = np.array([center_xy[0], center_xy[1], z - sink + Ht / 2])
    return [_part("box", c, up, fwd, (D, Ht, W))]   # size = (축에 수직 너비 = y 깊이, 축 = 높이, fwd = x 길이)


def _mean(r):
    return float(np.mean(r))


def origin_world(a, x, y, dx, Z, C, ground, ground_classes, rho, env_get, at, rng, cal=None):
    """12/02 리뷰 문제 3 — 출처 세계 모드. 개체마다 출처 세계 o 를 '개체' 성분 w_o 하나로 한 번 뽑고
    (A 확률 w_o), 남길지·클래스·모양·크기·문장을 모두 o 의 표(식생_클래스.json worlds.o)에서 정한다.

    클래스 분포는 P(c) = w·p_A(c) + (1 − w)·p_B(c) — 세계를 먼저 뽑고 클래스를 뽑는 것과 같은 분포라
    옛 종 섞기(혼종 시험 T3b)와 같은 몫이 나오고, 'B 모양 + A 문장' 같은 조합은 구조적으로 사라진다.
    키를 w 로 줄이던 것(--tree-h-min)도 쓰지 않는다 — 속성을 섞는 것이라서. 전이대의 '낮은 나무' 는 B 개체가 섞여 나온다.
    개체 수 몫 p_o(c): --oshare > 보정 json origin_share (대리세계_보정.py --origin) > 표 share > 실측 화면 몫
      (∝ 화면 비율 / 실루엣 넓이^area_exp, 기본 area_exp 0 = 화면 몫 그대로 — 11/30–12/02 보정에서 식생은 화면 몫 ≈
       개체 몫으로 맞았다 (T3b 보정 오차 0.04). 넓이로 나누면(1) 작은 덤불이 A 숲의 91 % 가 됐다 — 작은 개체는 가까이서만
       보이고 큰 나무는 멀리서도 보여 '같은 거리 분포' 가정이 틀린다. 그래서 몫은 렌더 대 실측 보정이 정한다).
    form = cover 인 클래스는 개체가 아니라 지면 피복 — 피복 확률 = w·q_A + (1 − w)·q_B, q = 실측 그룹 / (지면 + 그룹).
    """
    W = veg.WORLDS
    if set(W) != {"A", "B"}:
        raise SystemExit("식생_클래스.json worlds 는 A·B 두 세계여야 한다")
    Wo = C.get("개체")
    if Wo is None:
        Wo = np.mean([C[k] for k in ("나무", "야자", "모래", "녹색")], axis=0)
        print("  '개체' 성분이 field.json 에 없다 — 네 성분 평균(= 환경필드.py --obj-driver mean)으로 대신한다")
    part = {"A": a.env_a, "B": a.env_b}                  # env_get 은 경로로 끝(tail/head)을 고른다

    def pix(w_, kind, v):
        c = veg.BY_KIND[kind]
        if c.get("base"):
            val = env_get(w_, "나무만")
            if val is None and env_get(w_, "나무") is not None:      # 옛 summary: 나무 − 다른 식생 그룹
                val = env_get(w_, "나무") - sum(env_get(w_, g) or 0.0 for g in veg.VEG_GROUPS if g != c["group"])
        else:
            val = env_get(w_, c["group"])
        if val is None and v.get("pixel_fallback"):
            val = env_get(w_, v["pixel_fallback"])
        return val

    def area(v):
        s = v.get("size", {})
        if "W" in s:
            return _mean(s["W"]) * _mean(s["H"])
        h_ = _mean(s.get("H", [1.0, 1.0]))
        return h_ * h_ * _mean(s.get("crown", [1.0, 1.0]))

    over = {}
    for s_ in a.oshare:
        k, val = s_.split("=")
        over[k] = float(val)
    probs, covers, info = {}, {}, {}
    for w_ in ("A", "B"):
        inst = {k: v for k, v in W[w_]["classes"].items() if v.get("form", "instance") == "instance"}
        wt = {}
        for k, v in inst.items():
            px_ = pix(part[w_], k, v)
            wt[k] = 0.0 if px_ is None else max(px_, 0.0) / max(area(v), 1e-6) ** float(W[w_].get("area_exp", 0.0))
            info[f"{k}@{w_}"] = {"pixel": px_, "area_m2": area(v)}
        tot = sum(wt.values())
        if tot <= 0:
            raise SystemExit(f"세계 {w_}: 실측 화면 비율이 하나도 없다 — 환경값_측정.py 를 다시 돌릴 것")
        p_ = {k: wt[k] / tot for k in inst}
        cal_s = ((cal or {}).get("origin_share") or {}).get(w_, {})
        fixed = {k: over.get(f"{k}@{w_}", cal_s.get(k, inst[k].get("share"))) for k in inst}
        fixed = {k: float(v) for k, v in fixed.items() if v is not None}
        if fixed:
            rest = max(0.0, 1 - sum(fixed.values()))
            free = sum(p_[k] for k in inst if k not in fixed)
            p_ = {k: fixed[k] if k in fixed else (p_[k] / free * rest if free > 0 else 0.0) for k in inst}
        probs[w_] = p_
        for k, v in W[w_]["classes"].items():
            if v.get("form") == "cover":
                g = pix(part[w_], k, v) or 0.0
                gr = env_get(part[w_], "지면") or 0.0
                covers.setdefault(k, {})[w_] = g / (g + gr) if g + gr > 0 else 0.0
        print(f"  세계 {w_}: ρ {rho[w_]:.2f}, 개체 몫 " + ", ".join(f"{k} {p_[k]:.2f}" for k in inst)
              + ("" if not fixed else f"  (고정 {fixed})"))
    for k, q in covers.items():
        print(f"  피복 {k}: A {q.get('A', 0):.2f} → B {q.get('B', 0):.2f} (실측 그룹 / (지면 + 그룹))")

    # 지면 피복 — 지면 종류 지도에 ADE 색으로 (길은 덮지 않는다). 노이즈를 순위로 펴 P(u < q) = q.
    from scipy.ndimage import zoom
    if covers:
        _f = importlib.util.spec_from_file_location("fld", Path(__file__).resolve().parent / "환경필드.py")
        fld = importlib.util.module_from_spec(_f)
        _f.loader.exec_module(fld)
        gy, gx = ground.shape
        Wg = np.clip(zoom(Wo, (gy / Wo.shape[0], gx / Wo.shape[1]), order=1), 0, 1)
        XX, YY = np.meshgrid(np.linspace(x[0], x[-1], gx), np.linspace(y[0], y[-1], gy))
        for j, (k, q) in enumerate(covers.items()):
            ade = veg.BY_KIND[k]["ade"]
            if ade not in ground_classes:
                ground_classes.append(ade)
            v = next(W[w_]["classes"][k] for w_ in ("A", "B") if k in W[w_]["classes"])
            u = fld.value_noise_2d(XX, YY, float(v.get("cover_noise", 6.0)), 3, a.seed + 900 + j)
            u = np.argsort(np.argsort(u.ravel())).reshape(u.shape) / u.size          # 순위 → 균등
            P = Wg * q.get("A", 0.0) + (1 - Wg) * q.get("B", 0.0)
            ground[(u < P) & (ground != ground_classes.index("path"))] = ground_classes.index(ade)

    cand = poisson_disk(float(x[0]), float(x[-1]), float(y[0]), float(y[-1]), a.tree_r, rng)
    trees, rects = [], []                                # rects = 건물 자리 (x0, x1, y0, y1)

    def inside(px_, py_, m=0.0):
        return any(r[0] - m <= px_ <= r[1] + m and r[2] - m <= py_ <= r[3] + m for r in rects)

    for px, py in cand:
        if abs(py) < a.path_half + 1.0 or inside(px, py, 1.0):
            continue
        wo, z = at(Wo, px, py), at(Z, px, py)
        o = "A" if rng.uniform() < wo else "B"            # 출처 세계 — 한 번만
        if rng.uniform() >= rho[o]:
            continue
        p_ = probs[o]
        ks = list(p_)
        kind = ks[int(rng.choice(len(ks), p=np.array([p_[k] for k in ks])))]
        v = W[o]["classes"][kind]
        s = v.get("size", {})
        ade = veg.BY_KIND[kind]["ade"]
        if v["shape"] == "box":
            Wb, Db, Hb = rng.uniform(*s["W"]), rng.uniform(*s["D"]), rng.uniform(*s["H"])
            sgn = 1.0 if py >= 0 else -1.0
            cy = sgn * max(abs(py), a.path_half + v.get("setback", 5.0) + Db / 2)      # 길에서 띄운다
            r = (px - Wb / 2, px + Wb / 2, cy - Db / 2, cy + Db / 2)
            if any(not (r[1] < q[0] or q[1] < r[0] or r[3] < q[2] or q[3] < r[2]) for q in rects):
                continue                                  # 다른 건물과 겹친다
            if abs(cy) - Db / 2 > y[-1] or cy - Db / 2 < y[0] or cy + Db / 2 > y[-1]:
                continue                                  # 지형 밖
            rects.append(r)
            trees = [t for t in trees if not (r[0] - 1 <= t["x"] <= r[1] + 1 and r[2] - 1 <= t["y"] <= r[3] + 1)]
            parts, H = box_parts((px, cy), at(Z, px, cy), Wb, Db, Hb), Hb
            px_, py_ = px, cy
        else:
            p3 = np.array([px, py, z])
            H = rng.uniform(*s["H"]) if "H" in s else None
            cr = rng.uniform(*s["crown"]) if "crown" in s else None
            if v["shape"] == "broadleaf":
                parts = broadleaf_parts(p3, H, rng)
            elif v["shape"] == "round_tree":
                parts = round_tree_parts(p3, rng, H, cr)
            elif v["shape"] == "palm_dense":
                parts = palm_dense_parts(p3, rng, H, cr)
            elif v["shape"] == "palm":
                parts, H = palm_parts(p3, rng)
            elif v["shape"] == "shrub":
                parts, H = shrub_parts(p3, rng)
            else:
                raise SystemExit(f"모양 생성기 '{v['shape']}' 가 없다 ({kind}@{o})")
            if v["shape"] in ("round_tree", "shrub") and v["shape"] in a.lumpy.split(","):
                lr = np.random.default_rng([a.seed, 4242, int(round(px * 100)) & 0x7fffffff, int(round(py * 100)) & 0x7fffffff])
                parts = lumpy(parts, v["shape"], lr)
            px_, py_ = px, py
        trees.append({"x": float(px_), "y": float(py_), "z": float(at(Z, px_, py_)), "w": float(wo), "height": float(H),
                      "kind": kind, "world": o, "seg": ade, "kind_seg": veg.variant_name(ade, o), "parts": parts})

    texts = {veg.variant_name(veg.BY_KIND[k]["ade"], w_): v["text"]
             for w_ in ("A", "B") for k, v in W[w_]["classes"].items() if v.get("form", "instance") == "instance"}
    for k, q in covers.items():                          # 피복은 ADE 이름 하나 — 몫이 큰 세계의 문장
        w_ = max(q, key=q.get)
        texts[veg.BY_KIND[k]["ade"]] = W[w_]["classes"][k]["text"]
    meta = {"mode": "origin", "probs": probs, "covers": covers, "pixel_area": info, "buildings": len(rects),
            "obj_driver": "field.json 개체" if "개체" in C else "네 성분 평균 (대신)"}
    return trees, cand, texts, meta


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
    ap.add_argument("--side-yaw", type=float, default=45.0, help="좌·우 뷰 회전 (도), 0 이면 없음. 가로 화각 79° 라 45° 면 정면과 43 %% 겹친다")
    ap.add_argument("--calib", default=None, help="보정값 json (대리세계_보정.py 출력): rho_A, rho_B, palm_A, palm_B")
    ap.add_argument("--rho-a", type=float, default=None, help="A 쪽 나무 남길 확률 (보정값보다 우선)")
    ap.add_argument("--rho-b", type=float, default=None, help="B 쪽 나무 남길 확률 (보정값보다 우선)")
    ap.add_argument("--no-path-class", action="store_true", help="길 띠를 path 클래스로 칠하지 않는다 (11/30 이전과 같게)")
    ap.add_argument("--calib-only", action="store_true", help="빌더가 보정 카메라만 렌더한다")
    ap.add_argument("--env-a", default="결과/v3/환경값/A/summary.json", help="야자비율 기본값을 읽을 A 환경값")
    ap.add_argument("--env-b", default="결과/v3/환경값/B/summary.json", help="야자비율 기본값을 읽을 B 환경값")
    ap.add_argument("--kinds", default="", help="켤 optional 식생 클래스 (쉼표, 식생_클래스.json 의 kind). 예: shrub")
    ap.add_argument("--share", action="append", default=[], metavar="KIND=A,B",
                    help="클래스 몫 s 를 끝마다 고정 (실측·보정보다 우선, '-' 는 그 끝 그대로). 여러 번 줄 수 있다")
    ap.add_argument("--shrub", action="store_true", help="= --kinds shrub (T2). 없으면 11/30 세계와 같다")
    ap.add_argument("--shrub-a", type=float, default=None, help="= --share shrub=A,- : σ = 덤불/(나무−야자)")
    ap.add_argument("--shrub-b", type=float, default=None, help="= --share shrub=-,B. 실측도 없으면 A 0, B 1")
    ap.add_argument("--kind-seg", action="store_true", help="생성 조건 분할을 종별 ADE 색으로 (식생_클래스.json 의 ade, T2)")
    ap.add_argument("--origin", action="store_true",
                    help="12/02 출처 세계 모드: 개체마다 출처 세계를 '개체' 성분으로 한 번 뽑고 모든 속성을 그 세계 표에서 "
                         "(식생_클래스.json worlds). 건물·지면 피복 포함, 분할은 종별 ADE 색, 종 분할은 '<ade>@<세계>'. "
                         "--kinds·--share·--kind-seg·--tree-h-min 은 쓰지 않는다")
    ap.add_argument("--oshare", action="append", default=[], metavar="KIND@W=P",
                    help="출처 세계 모드: 세계 W 개체 중 KIND 확률을 P 로 고정 (예: building@B=0.1)")
    ap.add_argument("--lumpy", nargs="?", const="round_tree,shrub", default="",
                    help="12/04 출처 세계 모드: 모양(쉼표, round_tree·shrub) 의 타원체를 작은 잎 덩어리로 덮는다 (매끈한 타원체 → "
                         "'거대한 잎'·'선인장'). 값 없이 = 둘 다. 배치는 그대로 (덩어리는 자리로 시드한 따로 난수). "
                         "hyb_lumpy: A 덤불은 좋아졌고 B 둥근 나무는 덩어리마다 큰 잎이 돼 나빠졌다 → --lumpy shrub")
    a = ap.parse_args()

    from scipy.ndimage import zoom
    F = json.load(open(a.field, encoding="utf-8"))
    gA = json.load(open(a.ground_a, encoding="utf-8"))
    gB = json.load(open(a.ground_b, encoding="utf-8"))
    x0f = np.array(F["x_m"])
    h0f = np.array(F["h_m"])
    y = np.array(F["grid"]["y_m"])
    W0 = np.array(F["grid"]["w"])                                   # (ny, nx) — [0, L] 구간, 화풍 가중치
    comps0 = {k: np.array(v) for k, v in F["grid"].get("components", {}).items()}
    if not comps0:                                                  # 11/30 이전 field.json: 모든 성분이 w 하나
        print("⚠️ field.json 에 성분별 가중치가 없다 (11/30 이전 형식) — 모든 성분에 w 를 쓴다")
    for k in ("나무", "야자", "모래", "녹색"):
        comps0.setdefault(k, W0)
    dx = float(F["grid"]["step_m"])
    L = float(x0f[-1])
    sA, sB = F["params"]["s_A"], F["params"]["s_B"]
    cA = gA["edges"]["tail"]["cross_slope_left_up"]                 # A 출구 가로 경사
    cB = gB["edges"]["head"]["cross_slope_left_up"]                 # B 입구 가로 경사

    nb, nf = int(round(a.pad_back / dx)), int(round(a.pad_front / dx))
    x = np.concatenate([x0f[0] - dx * np.arange(nb, 0, -1), x0f, x0f[-1] + dx * np.arange(1, nf + 1)])
    h = np.concatenate([h0f[0] + sA * (x[:nb] - x0f[0]), h0f, h0f[-1] + sB * (x[nb + len(x0f):] - x0f[-1])])
    def pad(G):                                                     # A 뒤 = A 쪽(1), B 너머 = B 쪽(0)
        return np.concatenate([np.ones((len(y), nb)), G, np.zeros((len(y), nf))], 1)
    W = pad(W0)                                                     # 화풍
    C = {k: pad(v) for k, v in comps0.items()}                      # 성분별
    c = cA + (cB - cA) * np.clip(x / L, 0, 1)
    Z = h[None, :] + c[None, :] * y[:, None]                        # (ny, nx)
    # 지면 종류: w_모래 를 ground-up 배 해상도로 선형 보간한 뒤 0.5 에서 자른다 (0.5 m 칸 계단 줄이기)
    GROUND_CLASSES = ["earth", "sand", "path"]
    Wg = np.clip(zoom(C["모래"], a.ground_up, order=1), 0, 1)
    ground = np.where(Wg >= 0.5, 0, 1).astype(np.uint8)             # 0 = earth (A 쪽), 1 = sand (B 쪽)
    if not a.no_path_class:
        # 길 띠: 모래에 묻히기 전(w_모래 ≥ 0.5)까지 path. e 의 '길비율' 을 대리 세계에 넣는다 (v3.12 문제 4)
        yg = np.linspace(y[0], y[-1], ground.shape[0])
        ground[(np.abs(yg)[:, None] < a.path_half) & (Wg >= 0.5)] = 2

    # 세계 매개변수 θ — 보정값 > 명령행 > 실측 비율로 만든 기본값
    cal = json.load(open(a.calib, encoding="utf-8")) if a.calib else {}

    def env_get(path, key):
        try:
            v = json.load(open(path, encoding="utf-8"))["tail" if path == a.env_a else "head"]["mean"].get(key)
            return None if v is None or v != v else float(v)
        except (OSError, KeyError):
            return None
    rho_A = a.rho_a if a.rho_a is not None else cal.get("rho_A", 1.0)
    rho_B = a.rho_b if a.rho_b is not None else cal.get(
        "rho_B", float(np.clip(F["e_B_head"]["나무"] / max(F["e_A_tail"]["나무"], 1e-6), 0, 1)))
    print(f"세계 매개변수: 나무 남길 확률 ρ_A {rho_A:.2f} → ρ_B {rho_B:.2f}"
          + (f"  [보정값 {a.calib}]" if a.calib else "  [보정 안 함]"))

    texts, origin_meta = None, None
    if a.origin:
        # 12/02 리뷰 문제 3 — 출처 세계 모드 (origin_world 머리말)
        def at(G, px, py):
            ix = int(np.clip(np.round((px - x[0]) / dx), 0, len(x) - 1))
            iy = int(np.clip(np.round((py - y[0]) / dx), 0, len(y) - 1))
            return float(G[iy, ix])
        enabled, share = set(), {}
        trees, cand, texts, origin_meta = origin_world(a, x, y, dx, Z, C, ground, GROUND_CLASSES,
                                                       {"A": rho_A, "B": rho_B}, env_get, at,
                                                       np.random.default_rng(a.seed), cal)
    else:
        # 식생 클래스 (식생_클래스.json) — 켠 것과 끝마다 몫 s
        enabled = {k for k in a.kinds.split(",") if k} | ({"shrub"} if a.shrub else set())
        if enabled - set(veg.KIND_TO_ADE):
            raise SystemExit(f"식생_클래스.json 에 없는 종: {sorted(enabled - set(veg.KIND_TO_ADE))}")
        over = {}
        for s in a.share:
            k, v = s.split("=")
            over[k] = [None if t.strip() in ("", "-") else float(t) for t in v.split(",")]
        if a.shrub_a is not None or a.shrub_b is not None:
            o = over.setdefault("shrub", [None, None])
            o[0] = a.shrub_a if a.shrub_a is not None else o[0]
            o[1] = a.shrub_b if a.shrub_b is not None else o[1]
        env_path = {"A": a.env_a, "B": a.env_b}
        share, taken = {}, {"A": 0.0, "B": 0.0}                         # taken = 앞 (켠) 클래스가 가져간 몫
        for c in veg.subs(set(veg.KIND_TO_ADE)):                        # 꺼진 것도 meta 에 적으려고 다 계산한다
            r = {}
            for i, side in enumerate("AB"):
                if over.get(c["kind"], [None, None])[i] is not None:
                    v, src = over[c["kind"]][i], "명령행"
                elif cal.get(f"{c['kind']}_{side}") is not None:
                    v, src = float(cal[f"{c['kind']}_{side}"]), "보정값"
                elif env_get(env_path[side], c["ratio"]) is not None:
                    v, src = float(np.clip(env_get(env_path[side], c["ratio"]) / max(1 - taken[side], 1e-6), 0, 1)), "실측"
                else:
                    fb = c["fallback"]
                    v, src = (None, "없음") if fb == "quadratic" else (float(fb[i]), "기본값")
                r[side], r[f"src_{side}"] = v, src
            r["rule"] = "linear" if r["A"] is not None and r["B"] is not None else "quadratic"   # quadratic = (1 − w)²
            r["on"] = c in veg.subs(enabled)
            share[c["kind"]] = r
            if r["on"]:
                for side in "AB":
                    taken[side] += r[side] or 0.0
            print(f"  {c['group']}({c['kind']} → {c['ade']}, {c['stream']}): "
                  + (f"s_A {r['A']:.2f} [{r['src_A']}] → s_B {r['B']:.2f} [{r['src_B']}]" if r["rule"] == "linear"
                     else f"(1 − w_{c['driver']})² (실측 {c['ratio']} 없음)")
                  + f", 구동 = w_{c['driver']}" + ("" if r["on"] else "  — 꺼짐"))

        def shape(name, p, r, scale):
            if name == "broadleaf":
                H = a.tree_h * scale * r.uniform(0.8, 1.2)
                return broadleaf_parts(p, H, r), H
            return {"palm": palm_parts, "shrub": shrub_parts}[name](p, r)
        for c in veg.LEGACY:
            if c["shape"] not in ("broadleaf", "palm", "shrub"):
                raise SystemExit(f"모양 생성기 '{c['shape']}' 가 없다 ({c['kind']}) — 대리세계_사양.py 에 *_parts 를 더할 것")
        MAIN = [c for c in veg.subs(enabled) if c["stream"] == "main"]
        SEP = [c for c in veg.subs(enabled) if c["stream"] == "kind"]

        def prob(c, px, py):
            w, r = at(C[c["driver"]], px, py), share[c["kind"]]
            return (1 - w) ** 2 if r["rule"] == "quadratic" else w * r["A"] + (1 - w) * r["B"]

        def at(G, px, py):
            ix = int(np.clip(np.round((px - x[0]) / dx), 0, len(x) - 1))
            iy = int(np.clip(np.round((py - y[0]) / dx), 0, len(y) - 1))
            return float(G[iy, ix])

        rng_kind = np.random.default_rng([a.seed, 1])                   # stream "kind" 결정·모양 — 주 난수열을 건드리지 않는다

        rng = np.random.default_rng(a.seed)
        cand = poisson_disk(float(x[0]), float(x[-1]), float(y[0]), float(y[-1]), a.tree_r, rng)
        trees = []
        for px, py in cand:
            if abs(py) < a.path_half + 1.0:
                continue
            wt, z = at(C["나무"], px, py), at(Z, px, py)
            # 남길 확률 ρ = w_나무·ρ_A + (1−w_나무)·ρ_B (세계 매개변수를 섞는다 — 화면 비율이 아니라).
            # 🔴 ρ_B 를 0 으로 두면 B 쪽에 나무가 0 이 된다 — 실제 B(해변)에는 야자수·덤불이 있어 나무 0.08.
            if rng.uniform() >= wt * rho_A + (1 - wt) * rho_B:
                continue
            scale = a.tree_h_min + (1 - a.tree_h_min) * wt
            p3 = np.array([px, py, z])
            pick = next((c for c in MAIN if rng.uniform() < prob(c, px, py)), None)   # stream main: 주 난수열, base 모양 전에
            if pick is not None:
                parts, H = shape(pick["shape"], p3, rng, scale)
            else:
                parts, H = shape(veg.BASE["shape"], p3, rng, scale)    # stream kind 로 바뀌어도 주 난수열은 똑같이 쓴다
                pick = next((c for c in SEP if rng_kind.uniform() < prob(c, px, py)), None)
                if pick is not None:
                    parts, H = shape(pick["shape"], p3, rng_kind, scale)
            kind = (pick or veg.BASE)["kind"]
            ks = veg.KIND_TO_ADE[kind]
            trees.append({"x": float(px), "y": float(py), "z": z, "w": wt, "height": float(H), "kind": kind,
                          "seg": ks if a.kind_seg else veg.BASE["ade"], "kind_seg": ks, "parts": parts})

    # 보정 카메라 — 실측 e 를 잰 경계 구간 안에서, 실제 촬영의 화각·고개 각도로
    calib = []
    for side, g, sgn, x_edge in (("A", gA["edges"]["tail"], -1.0, 0.0), ("B", gB["edges"]["head"], 1.0, L)):
        length = float(g.get("length_m", 10.0))
        pitch = float(g.get("pitch_deg", 0.0))
        vfov = float((gA if side == "A" else gB).get("vfov_deg", 50.0))
        for j, f in enumerate((0.1, 0.5, 0.9)):
            xc = x_edge + sgn * f * length
            ix = int(np.clip(np.round((xc - x[0]) / dx), 0, len(x) - 1))
            calib.append({"name": f"cal{side}{j}", "x": float(xc), "y": 0.0,
                          "z": float(Z[int(np.argmin(np.abs(y))), ix]) + a.eye,
                          "yaw_deg": 0.0, "pitch_deg": pitch, "vfov_deg": vfov})
    if any("pitch_deg" not in g for g in (gA["edges"]["tail"], gB["edges"]["head"])) or "vfov_deg" not in gA:
        print("⚠️ ground.json 에 pitch_deg·vfov_deg 가 없다 — 지면_고도_측정.py 를 다시 돌리면 채워진다 (지금은 0°·50°)")

    cams = []
    iy0 = int(np.argmin(np.abs(y)))
    for wp in F["waypoints"]:
        xk = wp["x_m"]
        ix = int(np.clip(np.round((xk - x[0]) / dx), 0, len(x) - 1))
        cams.append({"k": wp["k"], "x": xk, "y": 0.0, "z": float(Z[iy0, ix]) + a.eye,
                     "yaw_deg": 0.0, "pitch_deg": 0.0, "w_center": wp["w_center"], "w_mean": wp["w_mean"],
                     "e": wp.get("e_est", wp.get("e")), "w_comp": wp.get("w_comp_mean")})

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

    sides = []
    if a.side_yaw > 0:
        for c in sorted(cams + subs, key=lambda c: c["x"]):
            base = c.get("name", f"wp{c.get('k', 0):02d}")
            for tag, sgn in (("L", 1), ("R", -1)):
                sides.append({"name": f"{base}_{tag}", "base": base, "k0": c.get("k", c.get("k0")), "x": c["x"], "y": c["y"],
                              "z": c["z"], "yaw_deg": sgn * a.side_yaw, "pitch_deg": 0.0,
                              "w_center": c["w_center"], "w_mean": c["w_mean"]})

    # Unity 의 JsonUtility 는 2차원 배열·사전을 못 읽는다 → 격자는 이진 파일로, JSON 은 평평한 배열만.
    #   <out>.heights.f32  float32 (ny, nx), 행 = y (왼쪽 +, y0 부터), 열 = x
    #   <out>.ground.u8    uint8   (ny, nx), 0 = earth(A 쪽), 1 = sand(B 쪽), 2 = path (길 띠)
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
                    "ground_classes": GROUND_CLASSES},
        "trees": trees,
        "cameras": [{k: v for k, v in c.items() if k not in ("e", "w_comp")} for c in cams],
        "substeps": subs,
        "sides": sides,
        "calib": calib,
        "calib_only": 1 if a.calib_only else 0,
        "intrinsics": {"width": 1024, "height": 576, "vfov_deg": 50.0},
        "palette": [{"name": n, "r": c[0], "g": c[1], "b": c[2]}
                    for n, c in {**ADE, **(veg.variant_palette() if a.origin else {})}.items()],
    }
    if texts is not None:
        spec["object_texts"] = texts                     # 키프레임_연쇄.py 의 개체별 마스크 텍스트 (종 분할 이름 → 문장)
    json.dump(spec, open(out, "w", encoding="utf-8"), indent=1)
    json.dump({"source": {"field": str(a.field), "ground_a": str(a.ground_a), "ground_b": str(a.ground_b),
                          "field_params": F["params"]},
               "cross_slope_A": cA, "cross_slope_B": cB,
               "world_params": {"rho_A": rho_A, "rho_B": rho_B, "kinds": sorted(enabled), "kind_seg": a.kind_seg,
                                "calib": a.calib, "classes": str(veg.TABLE.name),
                                **{f"{k}_{f}": r[f] for k, r in share.items() for f in ("A", "B", "rule", "on")},
                                **({"origin": origin_meta} if origin_meta else {})},
               "cameras": cams}, open(str(out).replace(".json", "_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    nA = sum(t["w"] > 0.5 for t in trees)
    print(f"지형 {len(x)}×{len(y)} 칸 ({x[-1] - x[0]:.0f} m × {y[-1] - y[0]:.0f} m, 지면 지도 {ground.shape[1]}×{ground.shape[0]}), 높이 {Z.min():.1f}~{Z.max():.1f} m, "
          f"가로 경사 {np.degrees(np.arctan(cA)):+.1f}° → {np.degrees(np.arctan(cB)):+.1f}°")
    if a.origin:
        cnt = {}
        for t in trees:
            cnt[t["kind_seg"]] = cnt.get(t["kind_seg"], 0) + 1
        print("출처 세계 개체: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items()))
              + f", 지면 피복 {', '.join(c for c in GROUND_CLASSES[3:]) or '없음'}")
    print(f"나무 {len(trees)}그루 (" + "".join(f"{c['group']} {sum(t['kind'] == c['kind'] for t in trees)}, " for c in veg.subs(set(veg.KIND_TO_ADE)))
          + f"부품 {sum(len(t['parts']) for t in trees)}, w>0.5 쪽 {nA}, 후보 {len(cand)}), "
          f"카메라 {len(cams)}대 + 중간 {len(subs)}대 + 좌우 {len(sides)}대 + 보정 {len(calib)}대" + (" — 보정 카메라만 렌더" if a.calib_only else ""))
    for x0_, x1_ in [(-a.pad_back, 0), (0, 15), (15, 30), (30, 45), (45, L), (L, L + a.pad_front)]:
        n = sum(x0_ <= t["x"] < x1_ for t in trees)
        print(f"  x {x0_:5.0f}~{x1_:4.0f} m: 나무 {n:4d}")
    print("→", a.out)


if __name__ == "__main__":
    main()
