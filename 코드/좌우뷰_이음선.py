"""좌·우 뷰 이음선 간이 측정 — 연쇄 격자 그림(9행 × L·정면·R)만으로, unity/out 없이 맥에서도 돈다.

옆 뷰 타일마다 이음선 열을 찾고(전 행 평균 가로 기울기의 최댓값, 가장자리 제외),
그 양쪽 12 px 띠의 Lab 차이와 경계 기울기비(이음선 기울기 / 타일 중앙값, 1 이면 안 보임)를 행마다 낸다.
ΔE 에는 실제 장면 차이도 섞이니 참고값, 이음선 지표는 기울기비.
축소 JPEG 위의 경향 측정 — 정밀 수치는 좌우뷰_일관성.py (윈도).

실행: python 코드/좌우뷰_이음선.py 그림/v3_좌우뷰_연쇄_이음선.jpg [그림/v3_좌우뷰_연쇄.jpg ...]
  이음선 열은 첫 그림에서 찾아 나머지에도 쓴다.
"""
import sys

import numpy as np
from PIL import Image

ROWS, COLS = 9, 3
SIDES = {"L": 0, "R": 2}
BAND, GAP, LABEL = 12, 3, 30  # 띠 폭, 이음선 양옆 비움, 위쪽 라벨 높이(px)


def lab(rgb):
    x = rgb / 255
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = x @ M.T / np.array([0.9505, 1, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def tiles(a, c):
    th, tw = a.shape[0] // ROWS, a.shape[1] // COLS
    return [a[r * th + LABEL:(r + 1) * th - 4, c * tw:(c + 1) * tw] for r in range(ROWS)]


def grad(t):
    g = np.abs(np.diff(t[..., 0], axis=1)).mean(0)
    return g / np.median(g)


def find_seams(a):
    out = {}
    for s, c in SIDES.items():
        g = np.mean([grad(t) for t in tiles(a, c)], 0)
        m = BAND + GAP + 2
        out[s] = m + int(np.argmax(g[m:-m]))
    return out


def measure(a, seams):
    rows = []
    for s, c in SIDES.items():
        x = seams[s]
        for r, t in enumerate(tiles(a, c)):
            h = t.shape[0]
            lft, rgt = t[:, x - GAP - BAND:x - GAP], t[:, x + GAP:x + GAP + BAND]
            de = lambda sl: float(np.linalg.norm(lft[sl].mean((0, 1)) - rgt[sl].mean((0, 1))))
            g = grad(t)
            rows.append((r, s, float(lft[..., 0].mean() - rgt[..., 0].mean()), de(slice(None)),
                         de(slice(0, int(h * .4))), de(slice(int(h * .6), h)), float(g[x - 2:x + 2].max())))
    return sorted(rows)


load = lambda p: lab(np.asarray(Image.open(p).convert("RGB"), np.float64))
seams = find_seams(load(sys.argv[1]))
print("이음선 열 (타일 안 x):", seams)
for p in sys.argv[1:]:
    res = measure(load(p), seams)
    print(f"\n# {p}\nrow   side  ΔL     ΔE전체  ΔE위   ΔE아래  기울기비")
    for r, s, dL, de, up, lo, ratio in res:
        print(f"wp{r:02d}  {s}   {dL:+6.1f}  {de:6.1f}  {up:6.1f}  {lo:6.1f}  {ratio:6.2f}")
    for s in SIDES:
        for name, rr in (("wp00–03", range(0, 4)), ("wp04–08", range(4, ROWS))):
            v = [x[6] for x in res if x[1] == s and x[0] in rr]
            print(f"  {s} {name} 기울기비 평균 {np.mean(v):.2f}")
