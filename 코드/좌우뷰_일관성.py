"""좌·우 뷰 일관성 — 키프레임_일관성.py proxy 모드와 같은 측정(대리 깊이로 옮겨 국소 ZNCC 15 px)을 yaw 가 다른 쌍에.

쌍: (정면 p, 옆 p) 같은 순간 / (옆 p−1, 옆 p) 같은 쪽 이웃 걸음. 하한 = 옮기지 않고 비교.
실행 (ComfyUI 내장 파이썬): python 코드/좌우뷰_일관성.py . <tag> [<tag> ...] [--range K0 K1]
  --range: 웨이포인트 K0~K1 자리의 옆 뷰만 (12/01 시험 — --side-range 로 일부만 그린 태그). 그림이 없는 뷰는 건너뛴다.
  🔴 옮기기는 지금 unity/out 의 대리 깊이로 한다 — 그 태그를 그린 세계를 지어 둔 상태에서 잰다.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

args = sys.argv[1:]
rng = None
if "--range" in args:
    j = args.index("--range")
    rng = (int(args[j + 1]), int(args[j + 2]))
    del args[j:j + 3]
root = Path(args[0])
sp = importlib.util.spec_from_file_location("ch", root / "코드" / "키프레임_연쇄.py")
ch = importlib.util.module_from_spec(sp)
sp.loader.exec_module(ch)

spec = json.load(open(root / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json", encoding="utf-8"))
R = json.load(open(root / "unity/out/renders.json"))
W, H = R["width"], R["height"]
f = (H / 2) / np.tan(np.radians(R["vfov_deg"] / 2))
cams = {**{f"wp{c['k']:02d}": c for c in spec["cameras"]}, **{c["name"]: c for c in spec["substeps"] + spec["sides"]}}
C = lambda n: np.array([cams[n][k] for k in "xyz"])
Y = lambda n: float(cams[n].get("yaw_deg", 0.0))
dep = lambda n: np.fromfile(root / f"unity/out/{n}_depth.f32", "<f4").reshape(H, W)[::-1].astype(np.float64)


def gray(p):
    im = np.asarray(Image.open(p).convert("L").resize((W, H), Image.LANCZOS), np.float64) / 255
    return im


def zncc(a, b, mask, win=15):
    u = lambda x: ndimage.uniform_filter(x, win)
    ma, mb = u(a), u(b)
    va, vb = u(a * a) - ma * ma, u(b * b) - mb * mb
    z = (u(a * b) - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-6))
    good = mask & (va > 1e-4) & (vb > 1e-4)
    return float(z[good].mean()) if good.sum() > 1000 else float("nan")


sides = sorted(spec["sides"], key=lambda s: (s["x"], s["name"][-1]))
if rng:
    sides = [s for s in sides if rng[0] <= s["k0"] <= rng[1]]
for tag in args[1:]:
    kd = root / "unity/out/kf" / tag
    rows = {"정면-옆": [], "옆-옆": []}
    prev = {}
    for s in sides:
        n, t = s["name"], s["name"][-1]
        if not (kd / f"{n}.png").exists():
            continue
        pairs = [("정면-옆", s["base"])] + ([("옆-옆", prev[t])] if t in prev else [])
        prev[t] = n
        gb = gray(kd / f"{n}.png")
        for kind, a in pairs:
            ga = gray(kd / f"{a}.png")
            # a 를 b(옆) 시점으로 옮긴다: b 의 대리 깊이로 올려 a 에 투영
            wa, vis, *_ = ch.warp_general(np.repeat(ga[..., None], 3, -1), dep(a), dep(n), C(a), C(n), Y(a), Y(n), f, W, H)
            rows[kind].append((zncc(gb, wa[..., 0], vis), zncc(gb, ga, vis), float(vis.mean())))
    for kind, r in rows.items():
        if not r:
            print(f"{tag:28s} {kind}: 잴 쌍이 없다 (그림 없음)")
            continue
        r = np.array(r)
        print(f"{tag:28s} {kind}: ZNCC 옮김 {np.nanmean(r[:, 0]):.3f} / 안 옮김 {np.nanmean(r[:, 1]):.3f}  겹침 {r[:, 2].mean():.0%}  (쌍 {len(r)})")
