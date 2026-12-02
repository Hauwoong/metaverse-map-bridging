#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 12/02 리뷰 문제 4 · 실행 순서 3 — 지면 텍스처: 지면은 세계 좌표에서 한 번 만들고, 연쇄는 그 투영에서 출발한다.

왜 (계획 '12/02 리뷰 — 문제 4')
  발밑 흐름(전진 연쇄에서 발밑이 가장 크게 늘어난다 — 일관성 ↔ 선명함 맞바꿈), 3DGS 다리 지면 뭉개짐(생성 그림마다
  모래 무늬가 달라 평균). 원칙: **기하를 아는 곳은 세계 좌표에서 한 번 생성하고, 모르는 곳만 이미지에서 생성한다.**
  지면 = 설계 지형 → 지형 위 텍스처. 텍스처 자체는 손으로 그리지 않고 확산 모델이 만든다 (게임 엔진 지형과의 구별점).

단계
  tiles    (ComfyUI 내장 파이썬, ComfyUI 켜 둠) 지면 종류마다 '바로 위에서 본' 지면 사진 1024² 를 SDXL(RealVisXL) 로 생성.
           IP-Adapter 참조 = 그 종류가 나는 세계의 실사 이음새 그림 아래쪽 (A_tail: 흙·길, B_head: 모래·피복).
           → 반 칸 밀어 겹치기로 이음매 없이 → 실사 지면 평균색으로 색 맞춤 → unity/out/ground_tex/tiles/<종류>.png
  project  연쇄 카메라마다 지면 화소(대리 깊이로 올린 점이 지형 높이 ± --tol 안)를 세계 좌표 (x, y) 로 타일에서 뜬다.
           종류 지도(사양 ground.u8)는 경계를 σ --blend-m 로 흐려 섞는다. 거리에 따라 밉맵 단을 선형 보간.
           → unity/out/ground_tex/<이름>.png (지면 밖은 0) · <이름>_m.png (지면 마스크)
           확인 그림 → 결과/v3/지면텍스처/{tiles.jpg, views.jpg}

연쇄: 키프레임_연쇄.py --ground-dir unity/out/ground_tex --ground-strength 0.4 — 지면 화소는 앞 그림이 아니라
  이 투영에서 출발하고 그 강도로만 다시 그린다 (발밑이 늘어나도 원 해상도에서 다시 투영 → 흐르지 않고, 모든 프레임이
  같은 무늬 → 3DGS 지면도 또렷해진다). 🔴 걸리는 것: 나무 그림자 없음(평평한 빛), 비스듬한 각도의 늘어짐(밉맵으로 완화).

실행
  $PY 코드/지면_텍스처.py tiles && $PY 코드/지면_텍스처.py project
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RD = ROOT / "unity/out"
TEX = RD / "ground_tex"
FIG = ROOT / "결과/v3/지면텍스처"

# 종류 → (참조 세계, 문장). 사양 ground_classes 이름과 같다.
TILES = {
    "earth": ("A", "photo looking straight down at the ground, dry brown soil with dry golden grass, fallen pine needles, "
                   "small twigs and dry leaves, even natural daylight, highly detailed ground texture"),
    "path": ("A", "photo looking straight down at a plain smooth grey concrete footpath, seamless cement surface without joints, "
                  "fine grain, a few pine needles, even natural daylight, highly detailed ground texture"),
    "sand": ("B", "photo looking straight down at the beach, fine pale cream beach sand with gentle wind ripples and faint "
                  "footprints, bright even daylight, highly detailed ground texture"),
    "plant": ("B", "photo looking straight down at a sand dune densely covered with low green dune vegetation, many tufts of "
                   "sea oats and beach grass and small succulent plants on pale sand, "
                   "bright even daylight, highly detailed ground texture"),
}
NEG = ("perspective, horizon, sky, tree trunk, paving stones, tiles, bricks, cobblestones, people, feet, shoes, shadow of person, text, watermark, objects, building, "
       "cartoon, painting, blurry")


# 종류마다 실사 이음새 그림에서 그 종류가 찍힌 칸 (가로·세로 비율) — A_tail 은 가운데 왼쪽이 길, 오른쪽이 마른 풀 비탈.
# 12/03 첫 타일: 아래 40 % 통째로 색을 맞췄더니 흙이 길 색(회색)으로 끌려갔다.
REF_BOX = {"earth": (0.62, 0.55, 1.0, 1.0), "path": (0.2, 0.7, 0.5, 1.0), "sand": (0.0, 0.6, 1.0, 1.0), "plant": (0.0, 0.6, 1.0, 1.0)}


def ref_crop(world, cls=None):
    """실사 이음새 그림에서 지면 칸 — IP-Adapter 참조와 색 맞춤에 쓴다."""
    im = Image.open(RD / "ends" / ("A_tail.png" if world == "A" else "B_head.png")).convert("RGB")
    W, H = im.size
    b = REF_BOX.get(cls, (0.0, 0.6, 1.0, 1.0))
    return im.crop((int(W * b[0]), int(H * b[1]), int(W * b[2]), int(H * b[3])))


def seamless(t):
    """반 칸 밀어 겹치기: 가운데는 원본, 가장자리는 반 칸 민 그림 (가장자리끼리 이어진다)."""
    H, W = t.shape[:2]
    r = np.roll(np.roll(t, H // 2, 0), W // 2, 1)
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy)) / (min(H, W) / 2)   # 0 가장자리 → 1 가운데
    m = np.clip((d - 0.15) / 0.5, 0, 1)[..., None]
    return t * m + r * (1 - m)


def cmd_tiles(a):
    import importlib.util
    s = importlib.util.spec_from_file_location("kfgen", HERE / "키프레임_생성.py")
    kfgen = importlib.util.module_from_spec(s)
    s.loader.exec_module(kfgen)
    g = json.load(open(RD / "kf" / a.base / "params.json"))
    inp = kfgen.COMFY_DIR / "input" / "v3kf"
    inp.mkdir(parents=True, exist_ok=True)
    (TEX / "tiles").mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    tiles = []
    for cls, (world, text) in TILES.items():
        if a.only and cls not in a.only:
            continue
        ref = ref_crop(world, cls)
        rn = f"ground_ref_{cls}.png"
        ref.save(inp / rn)
        wf = {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": g["ckpt"]}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["ckpt", 1]}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["ckpt", 1]}},
            "lat": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
            "cv": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": g["clip_vision"]}},
            "ipm": {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": g["ipadapter"]}},
            "ref": {"class_type": "LoadImage", "inputs": {"image": f"v3kf/{rn}"}},
            "ip": {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": ["ckpt", 0], "ipadapter": ["ipm", 0], "image": ["ref", 0], "weight": a.ipa,
                "weight_type": "style transfer", "combine_embeds": "concat", "start_at": 0.0, "end_at": 1.0,
                "embeds_scaling": "V only", "clip_vision": ["cv", 0]}},
            "ks": {"class_type": "KSampler", "inputs": {"model": ["ip", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                   "latent_image": ["lat", 0], "seed": a.seed, "steps": 30, "cfg": 5.0,
                   "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
            "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2]}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": f"v3ground_{cls}"}},
        }
        fn = kfgen.wait(kfgen.post(wf))[0]
        raw = np.asarray(Image.open(kfgen.COMFY_DIR / "output" / fn).convert("RGB"), np.float64)
        Image.fromarray(raw.astype(np.uint8)).save(TEX / "tiles" / f"{cls}_raw.png")
        t = seamless(raw)
        # 색 맞춤: 타일 평균색을 실사 지면 평균색으로 (채널 이득, 0.6–1.6 로 묶음) — 외관은 실사에서
        rm = np.asarray(ref, np.float64).reshape(-1, 3)
        gain = np.clip(np.median(rm, 0) / np.maximum(np.median(t.reshape(-1, 3), 0), 1), 0.6, 1.6) if a.colormatch else np.ones(3)
        t = np.clip(t * gain, 0, 255)
        Image.fromarray(t.astype(np.uint8)).save(TEX / "tiles" / f"{cls}.png")
        print(f"{cls}: 참조 {world}, 색 이득 {np.round(gain, 2).tolist()}", flush=True)
        tiles.append((cls, t))
    if tiles:
        sheet = Image.new("RGB", (512 * len(tiles), 512 + 256))
        for i, (cls, t) in enumerate(tiles):
            two = np.tile(t, (2, 2, 1))                  # 2×2 로 붙여 이음매 확인
            sheet.paste(Image.fromarray(two.astype(np.uint8)).resize((512, 512)), (512 * i, 0))
            sheet.paste(ref_crop(TILES[cls][0], cls).resize((512, 256)), (512 * i, 512))
            ImageDraw.Draw(sheet).text((512 * i + 6, 4), f"{cls} (2x2 tiled) / ref {TILES[cls][0]}", fill="yellow")
        sheet.save(FIG / "tiles.jpg", quality=88)


def pyramid(t, n=8):
    out = [t]
    for _ in range(n):
        p = out[-1]
        if p.shape[0] < 8:
            break
        h, w = p.shape[0] // 2, p.shape[1] // 2
        out.append(p[:h * 2, :w * 2].reshape(h, 2, w, 2, 3).mean((1, 3)))
    return out


def sample(pyr, u, v, lev):
    """u, v ∈ [0,1) 타일 좌표 (반복), lev = 실수 밉맵 단."""
    res = np.zeros(u.shape + (3,))
    l0 = np.clip(np.floor(lev).astype(int), 0, len(pyr) - 1)
    fr = np.clip(lev - l0, 0, 1)
    for L in np.unique(l0):
        s = l0 == L
        acc = 0
        for LL, wgt in ((L, 1 - fr[s]), (min(L + 1, len(pyr) - 1), fr[s])):
            P = pyr[LL]
            h, w = P.shape[:2]
            Pp = np.concatenate([P, P[:1]], 0)
            Pp = np.concatenate([Pp, Pp[:, :1]], 1)
            cu, cv = (u[s] % 1) * w, (v[s] % 1) * h
            acc = acc + wgt[:, None] * np.stack([ndimage.map_coordinates(Pp[..., c], [cv, cu], order=1, mode="wrap") for c in range(3)], -1)
        res[s] = acc
    return res


def cmd_project(a):
    spec = json.load(open(a.spec, encoding="utf-8"))
    T = spec["terrain"]
    sd = Path(a.spec).parent
    Z = np.fromfile(sd / T["heights_file"], "<f4").reshape(T["ny"], T["nx"]).astype(np.float64)
    G = np.fromfile(sd / T["ground_file"], "u1").reshape(T["ground_ny"], T["ground_nx"])
    classes = T["ground_classes"]
    x0, y0, dx = T["x0"], T["y0"], T["dx"]
    x1, y1 = x0 + dx * (T["nx"] - 1), y0 + dx * (T["ny"] - 1)
    gcell = (x1 - x0) / (T["ground_nx"] - 1)
    sig = a.blend_m / gcell
    soft = {c: ndimage.gaussian_filter((G == i).astype(np.float64), sig) for i, c in enumerate(classes)}
    pyrs = {}
    for c in classes:
        p = TEX / "tiles" / f"{c}.png"
        if not p.exists():
            raise SystemExit(f"{p} 없음 — tiles 먼저")
        pyrs[c] = pyramid(np.asarray(Image.open(p).convert("RGB"), np.float64))
    tile_px = pyrs[classes[0]][0].shape[0]
    R = json.load(open(RD / "renders.json"))
    W, H = R["width"], R["height"]
    f = (H / 2) / np.tan(np.radians(R["vfov_deg"] / 2))
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([np.ones_like(uu), -(uu - W / 2) / f, -(vv - H / 2) / f], -1)   # 연쇄와 같은 광선 (깊이 = 앞 성분)
    views = [dict(c, name=f"wp{c['k']:02d}") for c in spec["cameras"]] + list(spec.get("substeps", [])) + list(spec.get("sides", []))
    obj_cols = [np.array([p_["r"], p_["g"], p_["b"]]) for p_ in spec["palette"]
                if "@" in p_["name"] or p_["name"] in ("tree", "palm", "building")]
    TEX.mkdir(parents=True, exist_ok=True)
    stat = {}
    for v in views:
        n = v["name"]
        d = np.fromfile(RD / f"{n}_depth.f32", "<f4").reshape(H, W)[::-1].astype(np.float64)
        y_ = np.radians(v.get("yaw_deg", 0.0))
        Rz = np.array([[np.cos(y_), -np.sin(y_), 0], [np.sin(y_), np.cos(y_), 0], [0, 0, 1]])
        C = np.array([v["x"], v["y"], v["z"]])
        P = C + (rays * d[..., None]) @ Rz.T
        gx = (P[..., 0] - x0) / dx
        gy = (P[..., 1] - y0) / dx
        zt = ndimage.map_coordinates(Z, [np.clip(gy, 0, T["ny"] - 1), np.clip(gx, 0, T["nx"] - 1)], order=1)
        m = (d > 0) & (np.abs(P[..., 2] - zt) < a.tol) & (gx >= 0) & (gx <= T["nx"] - 1) & (gy >= 0) & (gy <= T["ny"] - 1)
        # 개체(나무 줄기 밑동·덤불·건물 아랫단)는 지형 높이에 닿아도 지면이 아니다 — 종 분할에서 개체 색을 뺀다.
        # 피복(이름 'plant', '@' 없음)은 지면으로 남긴다.
        kp = RD / f"{n}_kind.png"
        if kp.exists():
            kind = np.asarray(Image.open(kp).convert("RGB")).astype(np.int16)
            for c in obj_cols:
                m &= np.abs(kind - c).sum(-1) != 0
        out = np.zeros((H, W, 3))
        if m.any():
            Pm = P[m]
            dist = np.linalg.norm(Pm - C, axis=-1)
            # 화소 하나가 덮는 지면 길이 ≈ 거리 / f / cos(입사각) — 입사각은 고도로 근사
            cosi = np.clip(np.abs(C[2] - Pm[:, 2]) / np.maximum(dist, 1e-6), 0.05, 1)
            foot = dist / f / np.sqrt(cosi)
            lev = np.log2(np.maximum(foot / (a.tile_m / tile_px), 1.0))
            u_, v_ = Pm[:, 0] / a.tile_m, Pm[:, 1] / a.tile_m
            ggx = (Pm[:, 0] - x0) / gcell
            ggy = (Pm[:, 1] - y0) / gcell
            wsum = np.zeros(len(Pm))
            col = np.zeros((len(Pm), 3))
            for c in classes:
                wc = ndimage.map_coordinates(soft[c], [ggy, ggx], order=1)
                if wc.max() < 1e-3:
                    continue
                k = wc > 1e-3
                col[k] += wc[k, None] * sample(pyrs[c], u_[k], v_[k], lev[k])
                wsum += wc
            out[m] = col / np.maximum(wsum, 1e-6)[:, None]
        Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(TEX / f"{n}.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(TEX / f"{n}_m.png")
        stat[n] = float(m.mean())
    json.dump({"args": vars(a), "ground_frac": stat}, open(TEX / "ground.json", "w"), indent=1)
    print(f"카메라 {len(views)} 대 → {TEX} (지면 몫 중앙 {np.median(list(stat.values())):.0%})")
    FIG.mkdir(parents=True, exist_ok=True)
    fr = sorted(spec["cameras"], key=lambda c: c["k"])
    sheet = Image.new("RGB", (384 * 3, 216 * ((len(fr) + 2) // 3)))
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, c in enumerate(fr):
        n = f"wp{c['k']:02d}"
        t = Image.open(TEX / f"{n}.png").resize((384, 216))
        ImageDraw.Draw(t).text((5, 2), f"{n} x={c['x']:.0f}", fill="yellow", font=font)
        sheet.paste(t, ((i % 3) * 384, (i // 3) * 216))
    sheet.save(FIG / "views.jpg", quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tiles")
    p.add_argument("--base", default="drv_ipa_cn08", help="생성 설정(체크포인트·IP-Adapter)을 이 구성 params.json 에서")
    p.add_argument("--ipa", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--colormatch", type=int, default=1)
    p.add_argument("--only", nargs="*", default=None)
    p = sub.add_parser("project")
    p.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    p.add_argument("--tile-m", type=float, default=4.0, help="타일 한 장이 덮는 지면 (m)")
    p.add_argument("--tol", type=float, default=0.35, help="지형 높이에서 이 안이면 지면 화소 (m)")
    p.add_argument("--blend-m", type=float, default=0.4, help="종류 경계 섞기 σ (m)")
    a = ap.parse_args()
    {"tiles": cmd_tiles, "project": cmd_project}[a.cmd](a)


if __name__ == "__main__":
    main()
