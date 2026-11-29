#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④ 대리 세계 렌더 검증 + ControlNet 입력 만들기.

Unity 빌더(unity/ProxyWorld/Assets/Editor/ProxyWorldBuilder.cs)가 unity/out/ 에 낸
  <name>_seg.png     ADE20K 색 분할
  <name>_depth.f32   눈 좌표 깊이 (m, float32, 행 = 아래→위, 0 = 하늘)
을 읽어
  1. 분할 색이 색표에 있는 색뿐인지 (섞인 색 화소 비율) — 섞이면 ControlNet segment 가 엉뚱한 클래스를 본다
  2. 깊이 검산 — 평지에서 화면 맨 아래 가운데 화소의 깊이 ≈ 카메라 높이 / tan(vfov/2) (피치 0 일 때)
  3. ControlNet depth 입력: 역깊이를 백분위 2~98 로 잘라 0~255 (가까울수록 밝게). 11/29 에 3DGS 깊이를
     최소·최대로 정규화했다가 floater 하나에 눌린 교훈 — 대리 세계에는 floater 가 없지만 같은 규칙을 쓴다.
  4. 확인용 격자 그림 (분할 | 깊이) 과 웨이포인트별 클래스 비율 표
를 만든다.

실행:
  python 코드/대리세계_렌더확인.py --out-dir unity/out --spec unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="unity/out")
    ap.add_argument("--spec", default="unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json")
    ap.add_argument("--sheet", default=None, help="확인용 격자 그림 경로 (기본: <out-dir>/check_sheet.jpg)")
    a = ap.parse_args()
    od = Path(a.out_dir)
    spec = json.load(open(a.spec, encoding="utf-8"))
    R = json.load(open(od / "renders.json"))
    W, H, vfov = R["width"], R["height"], R["vfov_deg"]
    pal = {p["name"]: (p["r"], p["g"], p["b"]) for p in spec["palette"]}
    pal_arr = np.array(list(pal.values()), np.int16)
    names = list(pal)
    cams = {f"wp{c['k']:02d}": c for c in spec["cameras"]}

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 20)
    except OSError:
        font = ImageFont.truetype("/mnt/c/Windows/Fonts/malgunbd.ttf", 20)
    tiles, rows = [], []
    for shot in R["shots"]:
        n = shot["name"]
        seg = np.asarray(Image.open(od / f"{n}_seg.png").convert("RGB")).astype(np.int16)
        dep = np.fromfile(od / f"{n}_depth.f32", dtype="<f4").reshape(H, W)[::-1]   # 아래→위 → 위→아래
        d = np.abs(seg[:, :, None, :] - pal_arr[None, None]).sum(-1)
        lab = d.argmin(-1)
        mixed = float((d.min(-1) > 0).mean())
        frac = {names[i]: float((lab == i).mean()) for i in range(len(names)) if (lab == i).any()}

        inv = np.zeros_like(dep)
        ok = dep > 0
        inv[ok] = 1.0 / dep[ok]
        lo, hi = np.percentile(inv[ok], [2, 98]) if ok.any() else (0, 1)
        cn = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
        cn[~ok] = 0
        Image.fromarray((cn * 255).astype(np.uint8)).save(od / f"{n}_depth_cn.png")

        expect = None
        if n in cams:
            expect = spec["cameras"][0] and (1.6 / np.tan(np.radians(vfov / 2)))
        bottom = float(np.median(dep[-3:, W // 2 - 20: W // 2 + 20]))
        rows.append({"name": n, "mixed_px": mixed, "classes": frac, "bottom_depth_m": bottom,
                     "expect_flat_m": expect, "sky": frac.get("sky", 0.0)})
        segimg = Image.open(od / f"{n}_seg.png").convert("RGB").resize((W // 2, H // 2), Image.NEAREST)
        depimg = Image.fromarray((cn * 255).astype(np.uint8)).convert("RGB").resize((W // 2, H // 2))
        tile = Image.new("RGB", (W, H // 2))
        tile.paste(segimg, (0, 0))
        tile.paste(depimg, (W // 2, 0))
        dr = ImageDraw.Draw(tile)
        lab_txt = n + (f"  w={cams[n]['w_center']:.2f}  x={cams[n]['x']:.0f}m" if n in cams else "")
        dr.rectangle([0, 0, len(lab_txt) * 11 + 10, 26], fill="black")
        dr.text((5, 2), lab_txt, fill="yellow", font=font)
        tiles.append(tile)

    cols = 2
    nr = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, nr * H // 2), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * W, (i // cols) * H // 2))
    sp = Path(a.sheet) if a.sheet else od / "check_sheet.jpg"
    sheet.save(sp, quality=88)
    json.dump(rows, open(od / "check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"{'샷':9s} {'섞인색':>6s} {'아래깊이':>7s} {'평지예상':>7s}  클래스 비율")
    for r in rows:
        cls = " ".join(f"{k}={v:.2f}" for k, v in sorted(r["classes"].items(), key=lambda kv: -kv[1]))
        ex = f"{r['expect_flat_m']:.2f}" if r["expect_flat_m"] else "-"
        print(f"{r['name']:9s} {r['mixed_px']:6.3%} {r['bottom_depth_m']:7.2f} {ex:>7s}  {cls}")
    print("→", sp)


if __name__ == "__main__":
    main()
