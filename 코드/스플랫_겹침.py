#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 M1 확인 — 대리 세계와 A·B 3DGS 를 Unity 에서 겹쳐 렌더한다 (계획 v3.7 12/04: "A PLY 를 같은 Unity 프로젝트에 띄워
대리 세계 이음새와 겹쳐 본다").

하는 일
  1. 설정 json: 스플랫마다 norm → Unity 변환 (= 사양 → Unity · 장면_정렬.py 의 norm_to_spec), 샷 목록
     샷: 이음새 웨이포인트(A 쪽 wp00·좌우·wp01, B 쪽 마지막·좌우·그 앞), 이음새 뒤에서 앞을 보는 자리,
         그리고 **A·B 이음새 프레임의 실제 카메라** (실사 사진과 1:1 비교 — 정렬·화각 검사)
  2. Unity 배치 모드 (-force-d3d12) SplatOverlay.Render → <샷>_{proxy,splat,both}.png
  3. 비교 그림 sheet.jpg: 샷마다 대리 | 스플랫 | 겹침 (이음새 프레임 샷은 실사 사진도)

실행 (윈도, 마지막 BuildAndRender 가 지금 사양의 세계를 저장해 둔 상태에서):
  python 코드/스플랫_겹침.py --tag crop --splat A=unity/out/splats/A_crop.ply --splat B=unity/out/splats/B_crop.ply
  실사 사진은 WSL 경로(\\\\wsl.localhost\\Ubuntu-24.04\\...)에서 읽는다.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
UNITY = "C:/Program Files/Unity/Hub/Editor/6000.3.12f1/Editor/Unity.exe"
S2U = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0]], float)          # 사양 → Unity (벡터)


def wsl_path(p):
    return "\\\\wsl.localhost\\Ubuntu-24.04" + str(p).replace("/", "\\") if str(p).startswith("/") else str(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--splat", action="append", required=True, metavar="SCENE=PLY", help="A=… / B=… (장면_정렬.json 의 장면)")
    ap.add_argument("--align", default=str(ROOT / "결과/v3/대리세계/정렬.json"))
    ap.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    ap.add_argument("--unity", default=UNITY)
    ap.add_argument("--behind-m", type=float, default=10.0, help="이음새 뒤에서 이음새를 보는 샷의 거리")
    a = ap.parse_args()

    al = json.load(open(a.align, encoding="utf-8"))
    spec = json.load(open(a.spec, encoding="utf-8"))
    t = spec["terrain"]
    Z = np.fromfile(Path(a.spec).parent / t["heights_file"], "<f4").reshape(t["ny"], t["nx"])
    zt = lambda x: float(Z[int(np.argmin(np.abs(t["y0"] + np.arange(t["ny"]) * t["dy"]))), int(np.clip(round((x - t["x0"]) / t["dx"]), 0, t["nx"] - 1))])
    vf = spec["intrinsics"]["vfov_deg"]
    out = ROOT / "unity/out/m1" / a.tag

    def shot(name, p, yaw, vfov=vf):
        f = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
        return {"name": name, "pos": (S2U @ np.asarray(p, float)).tolist(), "fwd": (S2U @ f).tolist(),
                "up": (S2U @ np.array([0, 0, 1.0])).tolist(), "vfov": vfov}

    views = {v.get("name", f"wp{v.get('k', 0):02d}"): v for v in spec["cameras"] + spec.get("sides", [])}
    cams = sorted(spec["cameras"], key=lambda c: c["x"])
    first, last = f"wp{cams[0]['k']:02d}", f"wp{cams[-1]['k']:02d}"
    pre = f"wp{cams[-2]['k']:02d}"
    shots = []
    for n in (first, first + "_L", first + "_R", f"wp{cams[1]['k']:02d}", pre, last, last + "_L", last + "_R"):
        if n in views:
            v = views[n]
            shots.append(shot(n, (v["x"], v["y"], v["z"]), v.get("yaw_deg", 0.0)))
    x0, xL = cams[0]["x"] - a.behind_m, cams[-1]["x"] + a.behind_m
    shots.append(shot("A_behind", (x0, 0, zt(x0) + 1.6), 0.0))
    shots.append(shot("B_beyond", (xL, 0, zt(xL) + 1.6), 180.0))
    photos = {}
    for sc, r in al["scenes"].items():                              # 이음새 프레임의 실제 카메라
        C = np.array(r["anchor_c2w_spec"])
        shots.append({"name": f"{sc}_seam_photo", "pos": (S2U @ C[:3, 3]).tolist(), "fwd": (S2U @ -C[:3, 2]).tolist(),
                      "up": (S2U @ C[:3, 1]).tolist(), "vfov": r["vfov_deg"]})
        photos[f"{sc}_seam_photo"] = wsl_path(f"{r['data_dir']}/images_4/{r['anchor_frame']}")

    splats = []
    for s in a.splat:
        sc, p = s.split("=", 1)
        M = np.eye(4)
        M[:3, :] = (S2U @ np.array(al["scenes"][sc]["norm_to_spec"])[:3, :])
        splats.append({"name": f"splat_{sc}", "path": str(Path(p).resolve()).replace("\\", "/"), "m": M.ravel().tolist()})
    pal = {p["name"]: (p["r"], p["g"], p["b"]) for p in spec["palette"]}
    cfg = {"out_dir": str(out).replace("\\", "/"), "width": spec["intrinsics"]["width"], "height": spec["intrinsics"]["height"],
           "sky": [c / 255 for c in pal["sky"]], "splats": splats, "shots": shots}
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "overlay.json"
    json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=1)

    log = ROOT / "unity" / f"overlay_{a.tag}.log"
    rc = subprocess.run([a.unity, "-batchmode", "-force-d3d12", "-projectPath", str(ROOT / "unity/ProxyWorld"),
                         "-executeMethod", "SplatOverlay.Render", "-overlayConfig", str(cp), "-quit", "-logFile", str(log)]).returncode
    for line in open(log, encoding="utf-8", errors="replace"):
        if "[SplatOverlay]" in line or "Exception" in line or "error CS" in line:
            print("  ", line.rstrip())
    if rc != 0:
        raise SystemExit(f"Unity 실패 (코드 {rc}) — {log}")

    # 비교 그림: 샷마다 [실사] | 대리 | 스플랫 | 겹침
    tw, th = 384, 216
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    rows = []
    for s in shots:
        n = s["name"]
        tiles = [(f"{n} 실사", photos[n])] if n in photos else [("", None)]
        tiles += [(f"{n} {k}", out / f"{n}_{k}.png") for k in ("proxy", "splat", "both")]
        rows.append(tiles)
    sheet = Image.new("RGB", (4 * tw, len(rows) * th), "white")
    d = ImageDraw.Draw(sheet)
    for i, tiles in enumerate(rows):
        for j, (lab, p) in enumerate(tiles):
            if p is None:
                continue
            try:
                im = Image.open(p).convert("RGB").resize((tw, th))
            except OSError:
                continue
            sheet.paste(im, (j * tw, i * th))
            d.rectangle([j * tw, i * th, j * tw + d.textlength(lab, font=font) + 8, i * th + 24], fill="black")
            d.text((j * tw + 4, i * th + 2), lab, fill="yellow", font=font)
    sheet.save(out / "sheet.jpg", quality=88)
    print("→", out / "sheet.jpg")


if __name__ == "__main__":
    main()
