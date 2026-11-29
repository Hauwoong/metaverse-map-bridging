#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④ 키프레임 연쇄 — 앞 키프레임을 기하로 옮기고, 화소마다 다른 강도로 다시 그린다 (진단 R4 대응 시험 1).

11/30 진단: 웨이포인트마다 따로 생성한 키프레임은 같은 세계가 아니다 (옮긴 ZNCC 0.02~0.07, 실제 A 0.39).
그래서 k+1 을 처음부터 그리지 않고, k 키프레임을 대리 세계 깊이로 k+1 시점에 옮긴 것에서 출발한다.

  옮기기   k+1 화소를 k+1 대리 깊이로 3D 에 올려 k 에 투영, k 깊이와 5% 안에서 맞으면(가림 아님) k 에서 표본을 뜬다.
  확대율   전진하면 k 의 내용이 늘어나서 온다: 선형 확대 = z_k / d_{k+1}. 2 배 넘으면 흐린 줄무늬 (11/27 결함).
  강도     Differential Diffusion 의 부드러운 마스크 = 화소별 다시 그리기 강도
             빈 곳(가림·화면 밖·하늘) 1.0 / 확대 ≥ 2 배 --stretch / 확대 ≤ 1.2 배 --keep (그 사이 선형)
  조건     ControlNet depth+segment, 텍스트 w 섞기, IP-Adapter 는 키프레임_생성.py 와 같은 워크플로를 그대로 쓴다.
  시드     seed + k (고정 시드의 '화면 공간 복사' 를 빼고 순수하게 연쇄 효과만 잰다)

wp00 은 --base 구성의 키프레임을 그대로 쓰고 wp01 부터 연쇄한다. 이미 알려진 한계: 생성된 그림이 대리 세계에 없는
나무를 그렸다면 그 나무는 땅 깊이로 옮겨져 번진다 (그림 깊이 ≠ 대리 깊이).

실행 (ComfyUI 내장 파이썬 — scipy 가 있다):
  C:/Users/a0103/ComfyUI_windows_portable/python_embeded/python.exe 코드/키프레임_연쇄.py --tag chain_k035 --keep 0.35
"""
import argparse
import importlib.util
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("kfgen", HERE / "키프레임_생성.py")
kfgen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kfgen)


def warp_prev(src, da, db, Ca, Cb, f, W, H, tol=0.05):
    """k(=a) 이미지를 k+1(=b) 시점으로. 사양 좌표: x 앞, y 왼쪽, z 위, 카메라 yaw/pitch 0."""
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    cx, cy = W / 2, H / 2
    P = np.stack([Cb[0] + db, Cb[1] - (uu - cx) / f * db, Cb[2] - (vv - cy) / f * db], -1)
    r = P - Ca
    z = r[..., 0]
    u = f * (-r[..., 1]) / np.maximum(z, 1e-6) + cx
    v = f * (-r[..., 2]) / np.maximum(z, 1e-6) + cy
    inb = (db > 0) & (z > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    dz = ndimage.map_coordinates(da, [np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)], order=0)
    vis = inb & (np.abs(dz - z) < tol * z)
    out = np.stack([ndimage.map_coordinates(src[..., c], [np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)], order=1)
                    for c in range(3)], -1)
    mag = np.where(vis, z / np.maximum(db, 1e-6), 0.0)
    return out, vis, mag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="ipa_cn05", help="wp00 을 가져올 기존 구성, 생성 설정도 이 params.json 을 따른다")
    ap.add_argument("--keep", type=float, default=0.35, help="잘 보존된 곳(확대 ≤1.2)의 다시 그리기 강도")
    ap.add_argument("--stretch", type=float, default=0.7, help="확대 ≥2 배인 곳의 강도")
    ap.add_argument("--feather", type=float, default=4.0, help="마스크 경계 가우시안 σ (px)")
    ap.add_argument("--renders", default="unity/out")
    ap.add_argument("--spec", default="unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json")
    ap.add_argument("--seed-step", type=int, default=1)
    a = ap.parse_args()

    rd = Path(a.renders)
    g = argparse.Namespace(**json.load(open(rd / "kf" / a.base / "params.json")))
    if not isinstance(getattr(g, "use", None), list):   # --use 이전에 만든 구성은 depth+segment
        g.use = ["depth", "segment"]
    spec = json.load(open(a.spec, encoding="utf-8"))
    R = json.load(open(rd / "renders.json"))
    W, H = R["width"], R["height"]
    f = (H / 2) / np.tan(np.radians(R["vfov_deg"] / 2))
    cams = sorted(spec["cameras"], key=lambda c: c["k"])
    dep = {c["k"]: np.fromfile(rd / f"wp{c['k']:02d}_depth.f32", "<f4").reshape(H, W)[::-1].astype(np.float64) for c in cams}

    inp = kfgen.COMFY_DIR / "input" / "v3kf"
    inp.mkdir(parents=True, exist_ok=True)
    for fn in ("A_tail.png", "B_head.png"):
        shutil.copy(rd / "ends" / fn, inp / fn)
    out = rd / "kf" / a.tag
    out.mkdir(parents=True, exist_ok=True)

    k0 = cams[0]["k"]
    shutil.copy(rd / "kf" / a.base / f"wp{k0:02d}.png", out / f"wp{k0:02d}.png")
    tiles = [("A 출구 (3DGS)", Image.open(rd / "ends" / "A_tail.png")),
             (f"wp{k0:02d} ({a.base})", Image.open(out / f"wp{k0:02d}.png"))]
    stats = []
    t0 = time.time()
    for ca, cb in zip(cams[:-1], cams[1:]):
        ka, kb = ca["k"], cb["k"]
        n = f"wp{kb:02d}"
        src = np.asarray(Image.open(out / f"wp{ka:02d}.png").convert("RGB").resize((W, H), Image.LANCZOS), np.float64)
        Ca, Cb = (np.array([c["x"], c["y"], c["z"]]) for c in (ca, cb))
        warped, vis, mag = warp_prev(src, dep[ka], dep[kb], Ca, Cb, f, W, H)

        # 빈 곳은 가장 가까운 옮긴 화소로 채워 둔다 (강도 1.0 이라 내용은 다시 그려지고, 색 출발점만 준다)
        if vis.any():
            idx = ndimage.distance_transform_edt(~vis, return_distances=False, return_indices=True)
            warped = warped[idx[0], idx[1]]
        t = np.clip((mag - 1.2) / (2.0 - 1.2), 0, 1)
        m = np.where(vis, a.keep + (a.stretch - a.keep) * t, 1.0)
        m = np.where(vis, ndimage.gaussian_filter(m, a.feather), 1.0)   # 빈 곳은 1 로 두고, 보존 영역만 경계를 부드럽게
        Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)).save(out / f"{n}_warp.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"{n}_mask.png")
        shutil.copy(out / f"{n}_warp.png", inp / f"chain_{a.tag}_{n}_warp.png")
        shutil.copy(out / f"{n}_mask.png", inp / f"chain_{a.tag}_{n}_mask.png")
        shutil.copy(rd / f"{n}_depth_cn.png", inp / f"{n}_depth_cn.png")
        shutil.copy(rd / f"{n}_seg.png", inp / f"{n}_seg.png")

        wf = kfgen.workflow(g, f"v3kf/{n}_depth_cn.png", f"v3kf/{n}_seg.png", cb["w_mean"], f"v3kf_{a.tag}_{n}",
                            g.seed + kb * a.seed_step)
        wf |= {
            "imgW": {"class_type": "LoadImage", "inputs": {"image": f"v3kf/chain_{a.tag}_{n}_warp.png"}},
            "imgM": {"class_type": "LoadImage", "inputs": {"image": f"v3kf/chain_{a.tag}_{n}_mask.png"}},
            "msk": {"class_type": "ImageToMask", "inputs": {"image": ["imgM", 0], "channel": "red"}},
            "lat": {"class_type": "VAEEncode", "inputs": {"pixels": ["imgW", 0], "vae": ["ckpt", 2]}},
            "nm": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["lat", 0], "mask": ["msk", 0]}},
            "dd": {"class_type": "DifferentialDiffusion", "inputs": {"model": wf["ks"]["inputs"]["model"]}},
        }
        wf["ks"]["inputs"]["model"] = ["dd", 0]
        wf["ks"]["inputs"]["latent_image"] = ["nm", 0]
        fn = kfgen.wait(kfgen.post(wf))[0]
        shutil.copy(kfgen.COMFY_DIR / "output" / fn, out / f"{n}.png")
        s = {"wp": n, "w": cb["w_mean"], "vis": float(vis.mean()), "mag_med": float(np.median(mag[vis])) if vis.any() else 0,
             "mask_mean": float(m.mean())}
        stats.append(s)
        tiles.append((f"{n} w={cb['w_mean']:.2f}", Image.open(out / f"{n}.png")))
        print(f"{n} 옮김 {s['vis']:.0%} 확대 {s['mag_med']:.2f} 평균강도 {s['mask_mean']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    tiles.append(("B 입구 (3DGS)", Image.open(rd / "ends" / "B_head.png")))

    kfgen_tiles_sheet(tiles, out / "strip.jpg")
    json.dump({"args": vars(a), "gen": vars(g), "steps": stats}, open(out / "params.json", "w"), indent=1, default=str)
    print("→", out / "strip.jpg", f"총 {time.time() - t0:.0f}s")


def kfgen_tiles_sheet(tiles, path, tw=512, th=288, cols=4):
    from PIL import ImageDraw, ImageFont
    nr = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, nr * th), "white")
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    dr = ImageDraw.Draw(sheet)
    for i, (lab, im) in enumerate(tiles):
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(im.convert("RGB").resize((tw, th)), (x, y))
        dr.rectangle([x, y, x + len(lab) * 13 + 10, y + 30], fill="black")
        dr.text((x + 5, y + 2), lab, fill="yellow", font=font)
    sheet.save(path, quality=88)


if __name__ == "__main__":
    main()
