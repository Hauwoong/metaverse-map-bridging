#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""신경 하늘 채점 — 연쇄 그림의 대리 하늘 화소(깊이 0)가 신경 하늘 렌더와 얼마나 다른가, 그리고 B 실사 하늘과의 색 차.

  하늘 오차   |생성 − 신경 하늘| 화소 평균 (0–255), 대리 하늘 화소에서. 뷰마다 → 구간(A 쪽 x<30, 전이 30–50, B 쪽 ≥50) 평균
  B 색 차     대리 하늘 화소 평균색과 B 실사 입구 그림(ends/B_head.png) 하늘 평균색의 거리 — wp06–08 에서 B 와 이어지나
  그림        결과/v3/하늘/compare.jpg — 웨이포인트 정면, 태그마다 한 줄

실행 (ComfyUI 내장 파이썬):
  $PY 코드/하늘_일치.py origin_try origin_sky
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RD = ROOT / "unity/out"


def main():
    tags = sys.argv[1:]
    spec = json.load(open(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json", encoding="utf-8"))
    R = json.load(open(RD / "renders.json"))
    W, H = R["width"], R["height"]
    views = [dict(c, name=f"wp{c['k']:02d}") for c in spec["cameras"]] + list(spec.get("substeps", [])) + list(spec.get("sides", []))
    bh = np.asarray(Image.open(RD / "ends/B_head.png").convert("RGB").resize((W, H)), np.float64)
    # B 입구 실사 하늘 = 위쪽 1/3 에서 파란 화소
    top = bh[: H // 3].reshape(-1, 3)
    bsky = top[(top[:, 2] - top[:, 0]) > 40].mean(0)
    res = {}
    for t in tags:
        rows = []
        for v in views:
            p = RD / "kf" / t / f"{v['name']}.png"
            if not p.exists():
                continue
            ps = np.fromfile(RD / f"{v['name']}_depth.f32", "<f4").reshape(H, W)[::-1] == 0
            if ps.mean() < 0.01:
                continue
            g = np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS), np.float64)
            S = np.asarray(Image.open(RD / "sky" / f"{v['name']}.png").convert("RGB"), np.float64)
            rows.append({"view": v["name"], "x": v["x"], "side": "yaw_deg" in v and v.get("yaw_deg", 0) != 0,
                         "sky": float(ps.mean()), "err": float(np.abs(g[ps] - S[ps]).mean()),
                         "b_dist": float(np.linalg.norm(g[ps].mean(0) - bsky))})
        zones = {}
        for zn, lo, hi in (("A 쪽 x<30", -1e9, 30), ("전이 30–50", 30, 50), ("B 쪽 x≥50", 50, 1e9)):
            z = [r for r in rows if lo <= r["x"] < hi]
            if z:
                zones[zn] = {"n": len(z), "err": float(np.mean([r["err"] for r in z])), "b_dist": float(np.mean([r["b_dist"] for r in z]))}
        res[t] = {"zones": zones, "views": rows}
        print(f"== {t} (뷰 {len(rows)})")
        for zn, z in zones.items():
            print(f"  {zn:10s} n={z['n']:3d}  하늘 오차 {z['err']:5.1f}  B 실사 하늘과 색 거리 {z['b_dist']:5.1f}")
    out = ROOT / "결과/v3/하늘"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"B_head_sky_rgb": bsky.tolist(), "tags": res}, open(out / "compare.json", "w"), ensure_ascii=False, indent=1)
    # 그림: 태그마다 한 줄, 정면 wp00–08 + 신경 하늘 줄
    fr = sorted(spec["cameras"], key=lambda c: c["k"])
    tw, th = 256, 144
    sheet = Image.new("RGB", (tw * (len(fr) + 1), th * (len(tags) + 1)), "white")
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    dr = ImageDraw.Draw(sheet)
    for i, row in enumerate(tags + ["신경 하늘"]):
        for j, c in enumerate(fr):
            n = f"wp{c['k']:02d}"
            p = (RD / "sky" / f"{n}.png") if row == "신경 하늘" else (RD / "kf" / row / f"{n}.png")
            if p.exists():
                sheet.paste(Image.open(p).convert("RGB").resize((tw, th)), (tw * j, th * i))
            if i == 0:
                dr.text((tw * j + 4, 2), f"{n} x={c['x']:.0f}", fill="yellow", font=font)
        sheet.paste(Image.open(RD / "ends/B_head.png").convert("RGB").resize((tw, th)), (tw * len(fr), th * i))
        dr.rectangle([0, th * i + th - 20, len(row) * 9 + 8, th * i + th], fill="black")
        dr.text((4, th * i + th - 19), row, fill="yellow", font=font)
    sheet.save(out / "compare.jpg", quality=88)
    print("→", out / "compare.jpg")


if __name__ == "__main__":
    main()
