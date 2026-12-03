#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④ 키프레임 — 대리 세계 렌더(깊이 + 분할)를 조건으로 SDXL 실사 키프레임을 만든다 (ComfyUI API).

웨이포인트 k 마다
  형태:  ControlNet union (promax) 두 번 — depth(대리 세계 깊이) + segment(ADE20K 색 분할)
  내용:  A·B 텍스트 조건을 그 지점의 w 로 섞는다 (ConditioningAverage, A 쪽 비율 = w)
  외관:  (선택, --ipa) A 출구·B 입구 3DGS 렌더를 IP-Adapter 참조로 — 무게 w·s 와 (1−w)·s (계획 ④′)
  시드:  기본은 모든 웨이포인트에 같은 시드 (키프레임끼리 화풍을 맞춘다).
         --seed-step 1 이면 seed + k — 가설 R4 시험: 같은 시드가 '화면 공간 복사' 를 만드는가
결과는 unity/out/kf/<tag>/wpNN.png 와, A 출구 | wp00…wpNN | B 입구 를 한 줄로 붙인 strip.jpg.

전제: ComfyUI 가 127.0.0.1:8188 에 떠 있다 (RealVisXL V5.0, controlnet-union-sdxl-promax,
      IP-Adapter plus SDXL ViT-H + CLIP ViT-H).

실행:
  python 코드/키프레임_생성.py --tag text
  python 코드/키프레임_생성.py --tag ipa --ipa 0.5
"""
import argparse
import importlib.util
import json
import shutil
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COMFY = "http://127.0.0.1:8188"
COMFY_DIR = Path("C:/Users/a0103/ComfyUI_windows_portable/ComfyUI")
PROMPT_A = ("photo of a footpath on a coastal hillside under cypress and eucalyptus trees, dry golden grass and "
            "fallen leaves on bare earth, dappled sunlight, sunny day, realistic, 35mm photo")
PROMPT_B = ("photo of a wide white sand beach on a sunny day, a few small palm trees and low shrubs, "
            "clear deep blue sky, bright sunlight, realistic, 35mm photo")
# 12/03 혼종 재시험 A (--bg-prompt): 전역 문장에서 개체 단어(cypress·eucalyptus·palm trees·shrubs)를 뺀 것.
PROMPT_A_BG = ("photo of a footpath on a coastal hillside, dry golden grass and "
               "fallen leaves on bare earth, dappled sunlight, sunny day, realistic, 35mm photo")
PROMPT_B_BG = "photo of a wide white sand beach on a sunny day, clear deep blue sky, bright sunlight, realistic, 35mm photo"
# 12/01 T3: 개체별 마스크 텍스트 — 종 분할(<이름>_kind.png)의 ADE 클래스마다 이 문장을 그 영역에만 건다.
# 전역 문장(A·B 를 w 로 섞은 것)은 하늘·지면 분위기를 맡고, 개체의 종은 이 문장이 정한다 (섞지 않는다).
# 12/02: 문장은 식생_클래스.json 의 text (ADE 클래스 → 문장)
_v = importlib.util.spec_from_file_location("veg", Path(__file__).resolve().parent / "식생_클래스.py")
veg = importlib.util.module_from_spec(_v)
_v.loader.exec_module(veg)
KIND_TEXT = dict(veg.ADE_TEXT)
NEG = "people, person, text, watermark, cartoon, painting, illustration, blurry, snow, building, house, fence, wind turbine, mushroom, bonsai, flower pot"
# 12/03: mushroom·bonsai·flower pot 추가 (origin_try 의 가까운 B 둥근 나무가 갈색 버섯 갓·화분 분재로 나왔다).
# 12/02: 'wind turbine' 추가 (wp03–05 먼 풍력발전기). 출처 세계 모드에 건물이 있으면 키프레임_연쇄.py 가 building·house 를 뺀다.
NEG_STRUCT = ("building", "house")


def post(wf):
    req = urllib.request.Request(COMFY + "/prompt", json.dumps({"prompt": wf}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["prompt_id"]


def wait(pid, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = json.load(urllib.request.urlopen(f"{COMFY}/history/{pid}"))
        if pid in h:
            outs = h[pid]["outputs"]
            if not outs:
                raise RuntimeError(json.dumps(h[pid]["status"])[:800])
            return [im["filename"] for o in outs.values() for im in o.get("images", [])]
        time.sleep(1.0)
    raise TimeoutError(pid)


def workflow(a, depth_name, seg_name, w, prefix, seed):
    wf = {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": a.ckpt}},
        "tA": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT_A, "clip": ["ckpt", 1]}},
        "tB": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT_B, "clip": ["ckpt", 1]}},
        "mix": {"class_type": "ConditioningAverage", "inputs": {"conditioning_to": ["tA", 0], "conditioning_from": ["tB", 0],
                                                               "conditioning_to_strength": float(w)}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG + a.neg_extra, "clip": ["ckpt", 1]}},
        "imgD": {"class_type": "LoadImage", "inputs": {"image": depth_name}},
        "imgS": {"class_type": "LoadImage", "inputs": {"image": seg_name}},
        "cn": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": a.controlnet}},
        "cnD": {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["cn", 0], "type": "depth"}},
        "cnS": {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["cn", 0], "type": "segment"}},
        "apD": {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["mix", 0], "negative": ["neg", 0],
                "control_net": ["cnD", 0], "image": ["imgD", 0], "strength": a.depth_strength,
                "start_percent": 0.0, "end_percent": a.cn_end}},
        "apS": {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["apD", 0] if "depth" in a.use else ["mix", 0],
                "negative": ["apD", 1] if "depth" in a.use else ["neg", 0],
                "control_net": ["cnS", 0], "image": ["imgS", 0], "strength": a.seg_strength,
                "start_percent": 0.0, "end_percent": a.cn_end}},
        "lat": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 576, "batch_size": 1}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": prefix}},
    }
    model = ["ckpt", 0]
    if a.ipa > 0:
        wf |= {
            "cv": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": a.clip_vision}},
            "ipm": {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": a.ipadapter}},
            "refA": {"class_type": "LoadImage", "inputs": {"image": "v3kf/A_tail.png"}},
            "refB": {"class_type": "LoadImage", "inputs": {"image": "v3kf/B_head.png"}},
        }
        for key, ref, wt in (("ipA", "refA", w * a.ipa), ("ipB", "refB", (1 - w) * a.ipa)):
            if wt < 0.02:
                continue
            wf[key] = {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": model, "ipadapter": ["ipm", 0], "image": [ref, 0], "weight": float(wt),
                "weight_type": "linear", "combine_embeds": "concat", "start_at": 0.0, "end_at": 1.0,
                "embeds_scaling": "V only", "clip_vision": ["cv", 0]}}
            model = [key, 0]
    last = "apS" if "segment" in a.use else ("apD" if "depth" in a.use else None)
    if "segment" not in a.use:
        del wf["apS"], wf["cnS"], wf["imgS"]
    if "depth" not in a.use:
        del wf["apD"], wf["cnD"], wf["imgD"]
    pos, neg = ([last, 0], [last, 1]) if last else (["mix", 0], ["neg", 0])
    wf["ks"] = {"class_type": "KSampler", "inputs": {"model": model, "positive": pos, "negative": neg,
                "latent_image": ["lat", 0], "seed": seed, "steps": a.steps, "cfg": a.cfg,
                "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}}
    return wf


def add_kind_text(wf, masks, strength=1.0, texts=None, bg=None):
    """T3: masks = {종 분할 이름: ComfyUI input 안 마스크 그림 이름}. 이름마다 문장을 그 영역에만 걸고
    전역 섞은 조건('mix')과 합친다 — 이후 ControlNet·KSampler 가 'mix' 대신 합친 조건을 받는다.
    texts: 12/02 출처 세계 모드 — 사양의 object_texts ('tree@B' → B 의 둥근 나무 문장). 없으면 ADE 클래스 → KIND_TEXT.
    bg: 12/03 혼종 재시험 B (--kind-text-exclusive) — 개체 마스크 바깥 마스크 그림 이름. 주면 전역 조건을 그 영역에만 걸어
    개체 위에는 그 개체 문장만 남는다. 없으면 전역 조건이 화면 전체에 걸린 채 개체 문장이 더해진다."""
    first = ["mix_bg", 0] if bg and masks else ["mix", 0]
    cur = first
    for name, img in masks.items():
        k = name.replace("@", "_")                   # 노드 이름
        text = (texts or KIND_TEXT)[name]
        wf[f"kt_{k}"] = {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["ckpt", 1]}}
        wf[f"ki_{k}"] = {"class_type": "LoadImage", "inputs": {"image": img}}
        wf[f"km_{k}"] = {"class_type": "ImageToMask", "inputs": {"image": [f"ki_{k}", 0], "channel": "red"}}
        wf[f"kc_{k}"] = {"class_type": "ConditioningSetMask", "inputs": {"conditioning": [f"kt_{k}", 0], "mask": [f"km_{k}", 0],
                         "strength": float(strength), "set_cond_area": "default"}}
        wf[f"kx_{k}"] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": cur, "conditioning_2": [f"kc_{k}", 0]}}
        cur = [f"kx_{k}", 0]
    if cur == first:
        return wf
    for node in wf.values():                         # 'mix' 를 받던 곳(apD/apS/ks positive)을 합친 조건으로
        for key, v in node["inputs"].items():
            if v == ["mix", 0] and not node["class_type"] == "ConditioningCombine":
                node["inputs"][key] = cur
    if first[0] == "mix_bg":                         # 위 바꿔 끼우기 뒤에 만든다 — 이 노드는 'mix' 를 그대로 받아야 한다
        wf["bg_i"] = {"class_type": "LoadImage", "inputs": {"image": bg}}
        wf["bg_m"] = {"class_type": "ImageToMask", "inputs": {"image": ["bg_i", 0], "channel": "red"}}
        wf["mix_bg"] = {"class_type": "ConditioningSetMask", "inputs": {"conditioning": ["mix", 0], "mask": ["bg_m", 0],
                        "strength": 1.0, "set_cond_area": "default"}}
    return wf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--renders", default="unity/out")
    ap.add_argument("--spec", default="unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json")
    ap.add_argument("--ckpt", default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--controlnet", default="controlnet-union-sdxl-promax.safetensors")
    ap.add_argument("--clip-vision", default="CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors")
    ap.add_argument("--ipadapter", default="ip-adapter-plus_sdxl_vit-h.safetensors")
    ap.add_argument("--ipa", type=float, default=0.0, help="IP-Adapter 총 무게 s (0 이면 끈다)")
    ap.add_argument("--depth-strength", type=float, default=0.6)
    ap.add_argument("--seg-strength", type=float, default=0.5)
    ap.add_argument("--cn-end", type=float, default=0.8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seed-step", type=int, default=0, help="웨이포인트 k 의 시드 = seed + k·step (0 = 모두 같은 시드)")
    ap.add_argument("--use", default="depth,segment", help="ControlNet 조건: depth,segment / depth / segment / none (가설 R1 시험용)")
    ap.add_argument("--wps", default="", help="이 웨이포인트만 (예: 1,3). 비우면 전부")
    ap.add_argument("--neg-extra", default="", help="부정 프롬프트에 덧붙일 것 (예: ', ocean, sea' — 실제 B 에는 바다가 안 보인다)")
    a = ap.parse_args()
    a.use = [u for u in a.use.split(",") if u in ("depth", "segment")]

    rd = Path(a.renders)
    spec = json.load(open(a.spec, encoding="utf-8"))
    inp = COMFY_DIR / "input" / "v3kf"
    inp.mkdir(parents=True, exist_ok=True)
    for f in ("A_tail.png", "B_head.png"):
        shutil.copy(rd / "ends" / f, inp / f)
    out = rd / "kf" / a.tag
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tiles = [("A 출구 (3DGS)", Image.open(rd / "ends" / "A_tail.png"))]
    only = {int(v) for v in a.wps.split(",") if v}
    for c in spec["cameras"]:
        if only and c["k"] not in only:
            continue
        n = f"wp{c['k']:02d}"
        shutil.copy(rd / f"{n}_depth_cn.png", inp / f"{n}_depth_cn.png")
        shutil.copy(rd / f"{n}_seg.png", inp / f"{n}_seg.png")
        w = c["w_mean"]
        pid = post(workflow(a, f"v3kf/{n}_depth_cn.png", f"v3kf/{n}_seg.png", w, f"v3kf_{a.tag}_{n}", a.seed + c["k"] * a.seed_step))
        fn = wait(pid)[0]
        shutil.copy(COMFY_DIR / "output" / fn, out / f"{n}.png")
        tiles.append((f"{n} w={w:.2f}", Image.open(out / f"{n}.png")))
        print(f"{n} w={w:.2f} → {out / (n + '.png')}  ({time.time() - t0:.0f}s)", flush=True)
    tiles.append(("B 입구 (3DGS)", Image.open(rd / "ends" / "B_head.png")))

    tw, th = 512, 288
    cols = 4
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
    sheet.save(out / "strip.jpg", quality=88)
    json.dump(vars(a), open(out / "params.json", "w"), indent=1)
    print("→", out / "strip.jpg", f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
