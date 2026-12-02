#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 12/02 리뷰 문제 1 · 실행 순서 2 — 신경 하늘 sky(d, w): 하늘을 장면에서 떼어 환경 필드 성분으로.

왜 (계획 '12/02 리뷰 — 문제 1')
  생성 그림은 끝까지 흰 뭉게구름(연쇄가 무한원 하늘을 keep 강도로 옮긴다), B 실사는 짙은 파란 맑은 하늘.
  3DGS 는 하늘을 유한 거리 가우시안으로 만들어 x 35–62 에서 하늘이 세로로 갈리고 안개가 내려온다.
  하늘은 무한원이라 시차가 없다 → 기하로는 방향 d 만의 함수. 위치는 원시 x 가 아니라 환경값 w 로만 넣는다
  (위치 자유도를 주면 생성 그림마다 다른 구름을 '자리마다 다른 하늘' 로 외워 걸을 때 출렁인다).

모델
  앵커 = 세계마다 고도각 윤곽(1 차원) + 방향 구면 위 격자 (위도·경도 3 단, 8·32·128 위도 칸, 채널 C) — A·B 한 벌씩.
  A 는 거친 단만 (숲 틈 하늘), 2 차원 격자는 0 으로 감쇠 → 못 본 방향은 그 세계의 고도 윤곽 (build_model 주석).
  특징 f(d, w) = w · f_A(d) + (1 − w) · f_B(d)   ← '하늘 = A·B 를 필드로 섞음' 이 구조에 드러난다
  색 = MLP([f, PE(고도각)]) (공유). A 앵커는 A 실사가, B 앵커는 B 실사가 학습한다 (A 는 w = 1, B 는 w = 0).
  이미지마다 노출 (채널 이득·치우침, 0 근처 정칙화) — 실사 자동 노출을 앵커가 외우지 않게. 렌더는 노출 없이.
  못 본 방향: 고운 격자는 TV 정칙화로만 채워지고, 거친 격자·PE 가 저주파를 맡는다.
  🔴 계획은 큐브맵/HEALPix 앵커 — 위도·경도 격자로 바꿨다 (천정 극점의 칸 몰림은 실사가 천정을 거의 안 봐서 문제가 작다).

단계 (각각 다른 환경에서 돈다)
  prep    WSL gs   : 학습된 A·B 장면 모델의 카메라 전부(train+val) → 사양 좌표 회전·내부값 (정렬.json norm_to_spec)
                     → 결과/v3/하늘/frames.json
  mask    WSL ltx  : Mask2Former(측정 모델) 하늘 → 경계 침식 → 반 해상도 하늘 화소의 방향·색 → ~/data/sky_v3/{A,B}.npz
  train   WSL ltx  : 위 모델 학습, 8 번째 프레임마다 검증용으로 뺀다 → 결과/v3/하늘/sky.pt, summary.json
  render  WSL ltx  : (1) 대리 세계 사양의 모든 연쇄 카메라 (정면·중간·좌우) 하늘 → unity/out/sky/<이름>.png
                     (w = 필드 성분 --comp 의 중앙선 값, 카메라 x 에서), (2) Unity 파노라마 A·B
                     → unity/ProxyWorld/Assets/Sky/sky_{A,B}.png, (3) 확인 그림 결과/v3/하늘/{check,pano,views}.jpg

실행
  MSYS_NO_PATHCONV=1 wsl -d Ubuntu-24.04 -u hauwoong -- bash -lc 'cd /mnt/c/Users/a0103/metaverse-map-bridging && \
      source 코드/환경.sh && python 코드/신경하늘.py prep'
  ... ~/venv/ltx/bin/python 코드/신경하늘.py mask && ~/venv/ltx/bin/python 코드/신경하늘.py train && \
      ~/venv/ltx/bin/python 코드/신경하늘.py render
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "결과/v3/하늘"
DATA = Path("~/data/sky_v3").expanduser()
FONT = "/mnt/c/Windows/Fonts/malgunbd.ttf"


# ───────────────────────── prep (gs) ─────────────────────────
def cmd_prep(a):
    import torch
    from nerfstudio.utils.eval_utils import eval_setup
    al = json.load(open(a.align, encoding="utf-8"))
    res = {}
    for sc in ("A", "B"):
        r = al["scenes"][sc]
        M = np.array(r["norm_to_spec"])
        s = float(np.linalg.norm(M[:3, 0]))
        Rn = M[:3, :3] / s
        _, pipe, _, _ = eval_setup(Path(r["run"]) / "config.yml", test_mode="inference")
        fr = []
        for split in ("train", "val"):
            o = pipe.datamanager.dataparser.get_dataparser_outputs(split=split)
            for i, fn in enumerate(o.image_filenames):
                cam = o.cameras[i:i + 1]
                fn = Path(fn)
                f4 = fn.parent.parent / "images_4" / fn.name
                fn = f4 if f4.exists() else fn
                w4 = Image.open(fn).size[0]
                if int(cam.width[0]) != w4:
                    cam.rescale_output_resolution(w4 / float(cam.width[0]))
                c2w = cam.camera_to_worlds[0].cpu().numpy().astype(np.float64)
                C = c2w[:3, 3] @ M[:3, :3].T + M[:3, 3]
                fr.append({"img": str(fn), "R": (Rn @ c2w[:3, :3]).tolist(), "C": C.tolist(),
                           **{k: float(getattr(cam, k)[0]) for k in ("fx", "fy", "cx", "cy")},
                           "w": int(cam.width[0]), "h": int(cam.height[0])})
        fr.sort(key=lambda t: Path(t["img"]).name)
        res[sc] = fr
        print(f"{sc}: 카메라 {len(fr)} 대", flush=True)
        del pipe
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "frames.json", "w"), indent=0)
    print("→", OUT / "frames.json")


def cam_dirs(fr, H, W, scale):
    """OpenGL 카메라 (오른쪽, 위, 뒤) 화소 방향 → 사양 좌표. scale = 해상도 배율 (반 해상도면 0.5)."""
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    x = ((uu + 0.5) / scale - fr["cx"]) / fr["fx"]
    y = -((vv + 0.5) / scale - fr["cy"]) / fr["fy"]
    d = np.stack([x, y, -np.ones_like(x)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d @ np.array(fr["R"]).T


# ───────────────────────── mask (ltx) ─────────────────────────
def cmd_mask(a):
    import torch
    from scipy import ndimage
    from transformers import AutoImageProcessor, AutoModelForUniversalSegmentation
    frames = json.load(open(OUT / "frames.json"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(a.model)
    model = AutoModelForUniversalSegmentation.from_pretrained(a.model).to(dev).eval().half()
    sky_id = [i for i, n in model.config.id2label.items() if n == "sky"][0]
    DATA.mkdir(parents=True, exist_ok=True)
    stat = {}
    for sc, fr in frames.items():
        (DATA / "mask" / sc).mkdir(parents=True, exist_ok=True)
        D, Cc, I, frac = [], [], [], []
        for j, f_ in enumerate(fr):
            img = Image.open(f_["img"]).convert("RGB")
            mp = DATA / "mask" / sc / (Path(f_["img"]).stem + ".png")
            if mp.exists():
                m = np.asarray(Image.open(mp)) > 127
            else:
                with torch.no_grad():
                    x = proc(images=img, return_tensors="pt").to(dev)
                    x = {k: (v.half() if v.is_floating_point() else v) for k, v in x.items()}
                    seg = proc.post_process_semantic_segmentation(model(**x), target_sizes=[img.size[::-1]])[0].cpu().numpy()
                m = ndimage.binary_erosion(seg == sky_id, iterations=a.erode)   # 나무·지평선 경계 화소는 뺀다
                Image.fromarray((m * 255).astype(np.uint8)).save(mp)
            frac.append(float(m.mean()))
            # 반 해상도: 2×2 가 모두 하늘인 칸만
            H2, W2 = m.shape[0] // 2, m.shape[1] // 2
            m2 = m[:H2 * 2, :W2 * 2].reshape(H2, 2, W2, 2).all((1, 3))
            if not m2.any():
                continue
            rgb = np.asarray(img.resize((W2, H2), Image.BOX))
            d = cam_dirs(f_, H2, W2, W2 / f_["w"])
            D.append(d[m2].astype(np.float16))
            Cc.append(rgb[m2])
            I.append(np.full(int(m2.sum()), j, np.int16))
            if j % 50 == 0:
                print(f"{sc} [{j}/{len(fr)}] 하늘 {m.mean():.1%}", flush=True)
        D, Cc, I = np.concatenate(D), np.concatenate(Cc), np.concatenate(I)
        np.savez(DATA / f"{sc}.npz", dirs=D, rgb=Cc, img=I)
        stat[sc] = {"frames": len(fr), "sky_frac_mean": float(np.mean(frac)), "frames_with_sky": int(sum(x > 0.001 for x in frac)),
                    "samples": int(len(D)), "dir_z_p10_p50_p90": [float(x) for x in np.percentile(D[:, 2].astype(np.float32), [10, 50, 90])]}
        print(sc, stat[sc], flush=True)
    json.dump(stat, open(OUT / "mask_summary.json", "w"), ensure_ascii=False, indent=1)


# ───────────────────────── 모델 ─────────────────────────
def build_model(C=8, levels=(8, 32, 128), pe=3, hidden=64, a_levels=1, prof_bins=64):
    """12/03 첫 학습의 실패 두 가지를 구조로 막는다 (결과/v3/하늘 첫 pano·check):
      ① 공유 MLP 에 3 차원 PE(d) 를 넣었더니 못 본 방향(B 의 왼쪽 절반·A 거의 전부)을 다른 세계의 무늬로 채웠다
         → PE 는 고도각에만, 세계마다 **고도각 1 차원 윤곽**(맑은 하늘 색은 주로 고도의 함수) + 2 차원 방향 격자는
           0 으로 당기는 감쇠 → 못 본 방향은 그 세계의 고도 윤곽으로 돌아간다.
      ② A 는 숲 틈 하늘이라 마스크 경계의 가지·잎을 외웠다 (A 카메라는 −31~43 m 를 오가서 가지는 무한원도 아니다)
         → A 는 거친 단 a_levels 개만 쓴다 (나머지 단은 0 으로 고정)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Sky(nn.Module):
        def __init__(self):
            super().__init__()
            self.levels, self.pe, self.a_levels = list(levels), pe, a_levels
            # 세계(A=0, B=1) × 단 — [2, C, 위도 칸, 경도 칸 = 2 × 위도 칸]
            self.grids = nn.ParameterList([nn.Parameter(torch.zeros(2, C, h, 2 * h)) for h in levels])
            self.prof = nn.Parameter(torch.zeros(2, C, prof_bins, 1))       # 세계마다 고도각 윤곽
            din = C * (len(levels) + 1) + 1 + 2 * pe
            self.mlp = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

        def feats(self, d):
            th = torch.atan2(d[:, 1], d[:, 0]) / math.pi                     # 경도 [-1, 1]
            ph = torch.asin(d[:, 2].clamp(-1, 1)) / (math.pi / 2)             # 위도 [-1, 1] (위 = +1)
            g = torch.stack([th, -ph], -1)[None, None]                        # grid_sample (x, y), y = 아래로
            gp = torch.stack([torch.zeros_like(ph), -ph], -1)[None, None].expand(2, -1, -1, -1)
            out = [F.grid_sample(self.prof, gp, align_corners=False, padding_mode="border")[:, :, 0].permute(0, 2, 1)]
            for li, G in enumerate(self.grids):
                Gp = torch.cat([G[..., -1:], G, G[..., :1]], -1)              # 경도 둘레를 잇는다
                gx = g.clone()
                Wn = G.shape[-1]
                gx[..., 0] = g[..., 0] * Wn / (Wn + 2)
                f = F.grid_sample(Gp, gx.expand(2, -1, -1, -1), align_corners=False, padding_mode="border")[:, :, 0].permute(0, 2, 1)
                if li >= self.a_levels:                                      # A 의 고운 단은 쓰지 않는다
                    f = torch.stack([torch.zeros_like(f[0]), f[1]])
                out.append(f)
            return torch.cat(out, -1)                                         # [2, N, C·(단 + 1)]

        def forward(self, d, w):
            f = self.feats(d)
            w = w[:, None]
            f = w * f[0] + (1 - w) * f[1]
            z = d[:, 2:3]
            enc = [z]
            for k in range(self.pe):
                enc += [torch.sin((2 ** k) * math.pi * z), torch.cos((2 ** k) * math.pi * z)]
            return torch.sigmoid(self.mlp(torch.cat([f] + enc, -1)))

        def tv(self):
            t = (self.prof[:, :, 1:] - self.prof[:, :, :-1]).pow(2).mean()
            for G in self.grids:
                t = t + (G[..., 1:, :] - G[..., :-1, :]).pow(2).mean() + (torch.roll(G, 1, -1) - G).pow(2).mean()
            return t

        def decay(self):
            return sum(G.pow(2).mean() for G in self.grids)

    return Sky()


# ───────────────────────── train (ltx) ─────────────────────────
def cmd_train(a):
    import torch
    dev = "cuda"
    torch.manual_seed(0)
    data, nimg = {}, {}
    for wi, sc in enumerate(("A", "B")):
        z = np.load(DATA / f"{sc}.npz")
        img = z["img"].astype(np.int64)
        keep = np.ones(len(img), bool)
        if a.min_luma > 0:
            # 마스크 안 어둡고 파랗지 않은 화소는 가지·잎·먼 야자 (12/03 실측: A 하늘 밝기 중앙 0.71, 0.5 미만 24 %;
            # B 지평선의 먼 야자·건물이 검은 얼룩으로 남았다). 어둡더라도 파란 화소(파랑 − 빨강 > 0.15 — B 의
            # 짙은 하늘은 0.32 이상)는 하늘로 남긴다.
            c_ = z["rgb"].astype(np.float32) / 255
            keep = (c_ @ np.array([0.2126, 0.7152, 0.0722], np.float32) >= a.min_luma) | (c_[:, 2] - c_[:, 0] > 0.15)
            print(f"{sc} 표본 걸러냄: {keep.mean():.1%} 남김", flush=True)
        hold = img % a.hold == 0
        data[sc] = {k: (torch.from_numpy(z["dirs"].astype(np.float32)).to(dev)[torch.from_numpy(m).to(dev)],
                        torch.from_numpy(z["rgb"].astype(np.float32) / 255).to(dev)[torch.from_numpy(m).to(dev)],
                        torch.from_numpy(img).to(dev)[torch.from_numpy(m).to(dev)]) for k, m in (("tr", ~hold & keep), ("ho", hold & keep))}
        nimg[sc] = int(img.max()) + 1
        print(sc, "학습", len(data[sc]["tr"][0]), "검증", len(data[sc]["ho"][0]), flush=True)
    cfg = {"C": a.C, "a_levels": a.a_levels, "pe": a.pe}
    model = build_model(**cfg).to(dev)
    expo = torch.nn.Parameter(torch.zeros(nimg["A"] + nimg["B"], 6, device=dev))   # 이득 3 + 치우침 3
    off = {"A": 0, "B": nimg["A"]}
    opt = torch.optim.Adam([{"params": list(model.grids.parameters()) + [model.prof], "lr": a.lr_grid},
                            {"params": model.mlp.parameters(), "lr": a.lr_mlp},
                            {"params": [expo], "lr": a.lr_mlp}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    half = a.batch // 2
    for it in range(a.steps + 1):
        loss = 0
        for sc, wv in (("A", 1.0), ("B", 0.0)):
            d, c, im = data[sc]["tr"]
            idx = torch.randint(0, len(d), (half,), device=dev)
            p = model(d[idx], torch.full((half,), wv, device=dev))
            e = expo[im[idx] + off[sc]]
            p = p * (1 + e[:, :3]) + e[:, 3:]
            r_ = p - c[idx]
            loss = loss + (r_.abs().mean() * 0.1 if sc == "A" else r_.pow(2).mean())   # A 는 L1 (남은 가지에 덜 끌리게)
        reg = a.tv * model.tv() + a.decay * model.decay() + a.expo_reg * expo.pow(2).mean()
        opt.zero_grad()
        (loss + reg).backward()
        opt.step()
        sched.step()
        if it % 500 == 0:
            print(f"[{it}] 손실 {loss.item() / 2:.5f} 정칙 {reg.item():.5f}", flush=True)
    model.eval()
    res = {}
    with torch.no_grad():
        for sc, wv in (("A", 1.0), ("B", 0.0)):
            d, c, im = data[sc]["ho"]
            p = torch.cat([model(d[i:i + 262144], torch.full((len(d[i:i + 262144]),), wv, device=dev)) for i in range(0, len(d), 262144)])
            mse = (p - c).pow(2).mean().item()
            base = (c - data[sc]["tr"][1].mean(0)).pow(2).mean().item()        # 비교: 학습 하늘의 평균색 하나
            # 노출 차이를 뺀 값: 검증 이미지마다 채널 평균을 맞춘 뒤
            pm = p.clone()
            for j in torch.unique(im):
                s_ = im == j
                pm[s_] = p[s_] * (c[s_].mean(0) / p[s_].mean(0).clamp_min(1e-3))
            mse_m = (pm - c).pow(2).mean().item()
            res[sc] = {"holdout_px": int(len(d)), "psnr": -10 * math.log10(mse), "psnr_mean_color": -10 * math.log10(base),
                       "psnr_exposure_matched": -10 * math.log10(mse_m)}
            print(sc, res[sc], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": cfg}, OUT / "sky.pt")
    json.dump({"holdout": res, "args": vars(a)}, open(OUT / "summary.json", "w"), ensure_ascii=False, indent=1)
    print("→", OUT / "sky.pt")


def load_model(dev):
    import torch
    ck = torch.load(OUT / "sky.pt", map_location=dev)
    m = build_model(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["state"])
    return m.eval()


def eval_dirs(model, d, w, dev):
    import torch
    sh = d.shape[:-1]
    d = torch.from_numpy(d.reshape(-1, 3).astype(np.float32)).to(dev)
    wv = torch.as_tensor(np.broadcast_to(np.asarray(w, np.float32), sh).reshape(-1).copy(), device=dev)
    with torch.no_grad():
        out = torch.cat([model(d[i:i + 262144], wv[i:i + 262144]) for i in range(0, len(d), 262144)])
    return (out.cpu().numpy().reshape(*sh, 3) * 255).clip(0, 255).astype(np.uint8)


def field_w(field, comp):
    """필드 성분의 중앙선 값 w(x). 길 밖은 A 뒤 = 1, B 너머 = 0 (사양의 pad 와 같다)."""
    xs = np.array(field["x_m"])
    ws = np.array(field["w_comp_center"][comp])
    return lambda x: float(np.interp(x, xs, ws, left=1.0, right=0.0))


def label(im, text):
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype(FONT, 20)
    except OSError:
        font = ImageFont.load_default()
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, len(text) * 12 + 10, 28], fill="black")
    dr.text((5, 2), text, fill="yellow", font=font)
    return im


# ───────────────────────── render (ltx) ─────────────────────────
def cmd_render(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(dev)
    spec = json.load(open(a.spec, encoding="utf-8"))
    field = json.load(open(a.field, encoding="utf-8"))
    wx = field_w(field, a.comp)
    R = json.load(open(ROOT / "unity/out/renders.json"))
    W, H = R["width"], R["height"]
    f = (H / 2) / np.tan(np.radians(R["vfov_deg"] / 2))
    # (1) 연쇄 카메라 — 키프레임_연쇄.py 와 같은 광선 (앞, 왼쪽, 위; 화소 정수 좌표; yaw 만)
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([np.ones_like(uu), -(uu - W / 2) / f, -(vv - H / 2) / f], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    views = [dict(c, name=f"wp{c['k']:02d}") for c in spec["cameras"]] + list(spec.get("substeps", [])) + list(spec.get("sides", []))
    sd = ROOT / "unity/out/sky"
    sd.mkdir(parents=True, exist_ok=True)
    ws = {}
    for v in views:
        y = np.radians(v.get("yaw_deg", 0.0))
        Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        w = wx(v["x"])
        Image.fromarray(eval_dirs(model, rays @ Rz.T, w, dev)).save(sd / f"{v['name']}.png")
        ws[v["name"]] = w
    json.dump({"comp": a.comp, "w": ws}, open(sd / "sky.json", "w"), ensure_ascii=False, indent=1)
    print(f"연쇄 카메라 {len(views)} 대 → {sd}", flush=True)
    fronts = sorted(spec["cameras"], key=lambda c: c["k"])
    tiles = []
    for c in fronts:
        n = "wp%02d" % c["k"]
        tiles.append(label(Image.open(sd / f"{n}.png").resize((384, 216)), f"{n} x={c['x']:.0f} w={ws[n]:.2f}"))
    sheet = Image.new("RGB", (384 * 3, 216 * ((len(tiles) + 2) // 3)), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 3) * 384, (i // 3) * 216))
    sheet.save(OUT / "views.jpg", quality=88)

    # (2) 파노라마 — Unity Skybox/Panoramic (위도·경도, 가운데 = Unity +z = 사양 +x). 사양 = (u_z, −u_x, u_y)
    PW, PH = a.pano_w, a.pano_w // 2
    pv, pu = np.mgrid[0:PH, 0:PW].astype(np.float64)
    lon = ((pu + 0.5) / PW - 0.5) * 2 * np.pi                                # Unity: atan2(x, z)
    lat = (0.5 - (pv + 0.5) / PH) * np.pi
    ux, uy, uz = np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)
    dspec = np.stack([uz, -ux, uy], -1)
    ud = ROOT / "unity/ProxyWorld/Assets/Sky"
    ud.mkdir(parents=True, exist_ok=True)
    panos = []
    for nm, w in (("A", 1.0), ("mix", 0.5), ("B", 0.0)):
        p = eval_dirs(model, dspec, w, dev)
        if nm != "mix":
            Image.fromarray(p).save(ud / f"sky_{nm}.png")
        panos.append(label(Image.fromarray(p).resize((1024, 512)), f"{nm} (w = {w}) — 가운데 = 길 앞(+x), 위쪽 절반이 하늘"))
    sheet = Image.new("RGB", (1024, 512 * 3))
    for i, p in enumerate(panos):
        sheet.paste(p, (0, 512 * i))
    sheet.save(OUT / "pano.jpg", quality=88)

    # (3) 검증 프레임 대조: 실사 | 하늘 마스크 | 실사 + 모델 하늘
    frames = json.load(open(OUT / "frames.json"))
    rows = []
    for sc, wv in (("A", 1.0), ("B", 0.0)):
        fr = frames[sc]
        mp = DATA / "mask" / sc
        cand = [j for j in range(0, len(fr), a.hold_every)
                if (mp / (Path(fr[j]["img"]).stem + ".png")).exists()]
        cand = sorted(cand, key=lambda j: -np.asarray(Image.open(mp / (Path(fr[j]["img"]).stem + ".png"))).mean())[:3]
        for j in cand:
            f_ = fr[j]
            img = np.asarray(Image.open(f_["img"]).convert("RGB"))
            m = np.asarray(Image.open(mp / (Path(f_["img"]).stem + ".png"))) > 127
            d = cam_dirs(f_, img.shape[0], img.shape[1], 1.0)
            sk = eval_dirs(model, d, wv, dev)
            comp = np.where(m[..., None], sk, img)
            row = [label(Image.fromarray(img).resize((480, 270)), f"{sc} {Path(f_['img']).stem} 실사"),
                   label(Image.fromarray((m * 255).astype(np.uint8)).convert("RGB").resize((480, 270)), "하늘 마스크"),
                   label(Image.fromarray(comp).resize((480, 270)), "하늘 화소 = 모델")]
            rows.append(row)
    sheet = Image.new("RGB", (480 * 3, 270 * len(rows)))
    for i, row in enumerate(rows):
        for j, t in enumerate(row):
            sheet.paste(t, (480 * j, 270 * i))
    sheet.save(OUT / "check.jpg", quality=88)
    print("→", OUT / "views.jpg", OUT / "pano.jpg", OUT / "check.jpg", ud)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--align", default=str(ROOT / "결과/v3/대리세계/정렬.json"))
    p = sub.add_parser("mask")
    p.add_argument("--model", default="facebook/mask2former-swin-large-ade-semantic")
    p.add_argument("--erode", type=int, default=3)
    p = sub.add_parser("train")
    p.add_argument("--C", type=int, default=8)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=65536)
    p.add_argument("--lr-grid", type=float, default=2e-2)
    p.add_argument("--lr-mlp", type=float, default=2e-3)
    p.add_argument("--tv", type=float, default=1e-2)
    p.add_argument("--decay", type=float, default=1e-3, help="2 차원 방향 격자를 0 으로 (못 본 방향 = 고도 윤곽)")
    p.add_argument("--a-levels", type=int, default=1, help="A 가 쓰는 거친 격자 단 수 (숲 틈 하늘 — 가지를 외우지 않게)")
    p.add_argument("--min-luma", type=float, default=0.5, help="하늘 표본 중 이보다 어둡고 파랗지 않은 화소는 뺀다 (0 = 끔)")
    p.add_argument("--pe", type=int, default=3, help="고도각 PE 주파수 수")
    p.add_argument("--expo-reg", type=float, default=1e-2)
    p.add_argument("--hold", type=int, default=8, help="이 간격의 프레임은 검증용으로 뺀다")
    p = sub.add_parser("render")
    p.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    p.add_argument("--field", default=str(ROOT / "결과/v3/필드/대리세계/field.json"))
    p.add_argument("--comp", default="화풍", help="하늘을 섞는 필드 성분 (중앙선 값). 기본 = 성분 평균")
    p.add_argument("--pano-w", type=int, default=2048)
    p.add_argument("--hold-every", type=int, default=8, help="대조 그림은 검증 프레임에서 고른다 (train --hold 와 같게)")
    a = ap.parse_args()
    {"prep": cmd_prep, "mask": cmd_mask, "train": cmd_train, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
