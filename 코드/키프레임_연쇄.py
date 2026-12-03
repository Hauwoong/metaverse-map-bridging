#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④ 키프레임 연쇄 — 앞 키프레임을 기하로 옮기고, 화소마다 다른 강도로 다시 그린다 (진단 R4 대응 시험 1).

11/30 진단: 웨이포인트마다 따로 생성한 키프레임은 같은 세계가 아니다 (옮긴 ZNCC 0.02~0.07, 실제 A 0.39).
그래서 k+1 을 처음부터 그리지 않고, k 키프레임을 대리 세계 깊이로 k+1 시점에 옮긴 것에서 출발한다.

  옮기기   k+1 화소를 k+1 대리 깊이로 3D 에 올려 k 에 투영, k 깊이와 5% 안에서 맞으면(가림 아님) k 에서 표본을 뜬다.
  확대율   전진하면 k 의 내용이 늘어나서 온다: 선형 확대 = z_k / d_{k+1}. 2 배 넘으면 흐린 줄무늬 (11/27 결함).
  강도     Differential Diffusion 의 부드러운 마스크 = 화소별 다시 그리기 강도
             빈 곳(가림·화면 밖·하늘) 1.0 / 확대 ≥ --mag-hi(2) 배 --stretch / 확대 ≤ --mag-lo(1.2) 배 --keep (그 사이 선형)
  누적     --cum (12/01): 확대를 이번 걸음 것이 아니라 '마지막으로 새로 그린 뒤 누적된 확대' 로 본다. 누적 지도를
           연쇄를 따라 옮겨 이번 확대를 곱하고, 강도 m 으로 다시 그린 화소는 누적^(1−m) 으로 되돌린다.
           중간 걸음에서 걸음마다 1.1~1.3 배라 늘 '보존' 에 걸려 발밑이 흐르던 것 (11/30 keep 0.1) 의 대응.
           실측: 중간 강도로는 흐림이 안 걷힌다 — --mag-hi 1.5 --stretch 0.9 에서야 깨끗해진다 (계획 12/01).
  조건     ControlNet depth+segment, 텍스트 w 섞기, IP-Adapter 는 키프레임_생성.py 와 같은 워크플로를 그대로 쓴다.
  걸음     --substeps 면 웨이포인트 사이 중간 카메라(≈2 m)를 거쳐 간다. 8 m 를 한 번에 건너면 화면 대부분이 새로
           보이거나 2 배 넘게 늘어나 다시 그려진다 (11/30, 평균 강도 ≈0.8). 대신 걸음 수가 4 배 — 누적과 맞바꾼다.
  시드     seed + 걸음 번호 (고정 시드의 '화면 공간 복사' 를 빼고 순수하게 연쇄 효과만 잰다)

wp00 은 --base 구성의 키프레임을 그대로 쓰고 wp01 부터 연쇄한다.

깊이 (--depth-src)
  proxy  대리 세계 깊이로 옮긴다 (첫 시험). 그림이 대리 세계에 없는 나무를 그렸다면 그 나무가 땅 깊이로 옮겨져
         뭉개진다 — 마스크의 보존 영역이 대리 나무 윤곽 그대로였다 (11/30 문제 2).
  moge   그림 자체의 깊이: k 키프레임을 MoGe-2 로 재고(코드/깊이_MoGe.py, WSL), 대리 세계의 땅(흙·모래·풀·길)
         화소에서 중앙 비율로 축척을 맞춘다. k 의 점을 k+1 로 앞으로 찍어(z-버퍼, 작은 틈은 최소 필터로 메움)
         k+1 의 깊이를 만들고, 그것으로 위와 같이 역방향으로 옮긴다.
  hybrid 계획과 실제가 맞는 곳만 보존 (11/30 '기하가 둘'): k 의 MoGe 깊이(축척 맞춤)와 대리 깊이의 비가
         --agree 배 안이거나 둘 다 하늘인 화소만 보존 후보로 두고, 어긋난 곳은 강도 1.0 — ControlNet 이 대리 쪽으로
         되돌린다. 옮기는 기하는 대리 깊이라 표류하지 않는다.
하늘 = 무한원 (11/30 문제 4): 카메라가 회전 없이 전진만 하므로 무한히 먼 점은 같은 화소에 머문다.
  k 에서 하늘(깊이 없음)이고 k+1 에서도 앞에 아무것도 찍히지 않은 화소는 같은 화소를 가져오고 keep 강도로 둔다.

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
    return out, vis, mag, (u, v)


def yaw_R(yaw_deg):
    """카메라 축(앞, 왼쪽, 위) → 사양 세계 (x, y, z). yaw 는 왼쪽(+y) 으로 돌면 양수 (빌더와 같다)."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def warp_general(src, da, db, Ca, Cb, ya, yb, f, W, H, tol=0.05):
    """warp_prev 의 일반형 — 두 카메라의 yaw 가 달라도 된다 (좌·우 뷰). 확대는 거리 비 |P−Ca|/|P−Cb|
    (회전만이면 1). 무한원(하늘)은 회전만으로 옮긴 좌표 (ui, vi) 를 따로 돌려준다."""
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    cx, cy = W / 2, H / 2
    Ra, Rb = yaw_R(ya), yaw_R(yb)
    rays = np.stack([np.ones_like(uu), -(uu - cx) / f, -(vv - cy) / f], -1)
    P = Cb + (rays * db[..., None]) @ Rb.T
    r = (P - Ca) @ Ra
    z = r[..., 0]
    u = f * (-r[..., 1]) / np.maximum(z, 1e-6) + cx
    v = f * (-r[..., 2]) / np.maximum(z, 1e-6) + cy
    inb = (db > 0) & (z > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    cu, cv = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    dz = ndimage.map_coordinates(da, [cv, cu], order=0)
    vis = inb & (np.abs(dz - z) < tol * z)
    out = np.stack([ndimage.map_coordinates(src[..., c], [cv, cu], order=1) for c in range(3)], -1)
    mag = np.where(vis, np.linalg.norm(P - Ca, axis=-1) / np.maximum(np.linalg.norm(P - Cb, axis=-1), 1e-6), 0.0)
    d = rays @ Rb.T @ Ra
    ui = f * (-d[..., 1]) / np.maximum(d[..., 0], 1e-6) + cx
    vi = f * (-d[..., 2]) / np.maximum(d[..., 0], 1e-6) + cy
    ok_inf = (d[..., 0] > 0) & (ui >= 0) & (ui <= W - 1) & (vi >= 0) & (vi <= H - 1)
    return out, vis, mag, (u, v), (ui, vi, ok_inf)


def free_comfy():
    """MoGe 를 돌리기 전에 ComfyUI 가 쥔 VRAM 을 비운다 (16 GB 중 12 GB 를 쥐고 있다)."""
    import urllib.request
    req = urllib.request.Request(kfgen.COMFY + "/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req).read()


def _wsl(path):
    w = Path(path).resolve().as_posix()
    return "/mnt/" + w[0].lower() + w[2:]


_MOGE = None


def moge_depth(png, fov_x):
    """MoGe 일꾼(WSL)을 한 번 띄워 두고 경로를 보낸다 — 걸음마다 모델을 다시 올리면 걸음당 ~25 초가 더 든다."""
    import subprocess
    global _MOGE
    cache = Path(str(png) + ".moge.npz")
    if cache.exists() and cache.stat().st_mtime >= Path(png).stat().st_mtime:   # 정면 연쇄 때 이미 잰 그림
        z = np.load(cache)
        return z["depth"].astype(np.float64), z["mask"]
    free_comfy()
    if _MOGE is None:
        _MOGE = subprocess.Popen(["wsl.exe", "-d", "Ubuntu-24.04", "--", "/home/hauwoong/venv/moge/bin/python",
                                  _wsl(HERE / "깊이_MoGe.py"), "--fov-x", f"{fov_x:.3f}", "--serve"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        assert _MOGE.stdout.readline().strip() == "ready"
    _MOGE.stdin.write(_wsl(png) + "\n")
    _MOGE.stdin.flush()
    assert _MOGE.stdout.readline().strip() == "ok"
    z = np.load(str(png) + ".moge.npz")
    return z["depth"].astype(np.float64), z["mask"]


def ground_mask(seg_png, pal):
    seg = np.asarray(Image.open(seg_png).convert("RGB")).astype(np.int16)
    m = np.zeros(seg.shape[:2], bool)
    for name in ("earth", "sand", "grass", "path"):
        m |= (np.abs(seg - np.array(pal[name])).sum(-1) == 0)
    return m


def splat_forward(da, Ca, Cb, f, W, H, fill=5):
    """k 의 점을 k+1 로 앞으로 찍어 k+1 깊이를 만든다 (가까운 점이 이김). 0 = 아무것도 없음."""
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    cx, cy = W / 2, H / 2
    ok = da > 0
    P = np.stack([Ca[0] + da, Ca[1] - (uu - cx) / f * da, Ca[2] - (vv - cy) / f * da], -1)[ok]
    r = P - Cb
    z = r[:, 0]
    u = np.round(f * (-r[:, 1]) / np.maximum(z, 1e-6) + cx).astype(int)
    v = np.round(f * (-r[:, 2]) / np.maximum(z, 1e-6) + cy).astype(int)
    k = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[k], v[k], z[k]
    order = np.argsort(-z)                      # 먼 것부터 써서 가까운 것이 덮는다
    db = np.full((H, W), np.inf)
    db[v[order], u[order]] = z[order]
    filled = ndimage.minimum_filter(db, size=fill)
    db = np.where(np.isfinite(db), db, filled)
    db[~np.isfinite(db)] = 0
    return db


def kind_masks(rd, n, pal, inp, tag, dilate=3, names=None, with_bg=False):
    """T3: 종 분할 <n>_kind.png 에서 식생 클래스(식생_클래스.json 의 ade)마다 마스크 그림을 만들어 ComfyUI input 에 둔다.
    면적 0.2 % 미만 클래스는 건너뛴다. 반환 = {클래스: input 안 이름}.
    names: 12/02 출처 세계 모드 — 사양 object_texts 의 이름 ('tree@A', 'tree@B', 'plant' 피복 …)."""
    kp = rd / f"{n}_kind.png"
    if not kp.exists():
        raise SystemExit(f"{kp} 가 없다 — 12/01 빌더로 다시 렌더해야 _kind.png 가 나온다")
    seg = np.asarray(Image.open(kp).convert("RGB")).astype(np.int16)
    res = {}
    union = np.zeros(seg.shape[:2], bool)
    for k in (names or kfgen.veg.ADE_NAMES):
        if k not in pal:
            continue
        m = np.abs(seg - np.array(pal[k])).sum(-1) == 0
        if m.mean() < 0.002:
            continue
        m = ndimage.binary_dilation(m, iterations=dilate)
        name = f"chain_{tag}_{n}_kind_{k.replace('@', '_')}.png"
        Image.fromarray((m * 255).astype(np.uint8)).convert("RGB").save(inp / name)
        res[k] = f"v3kf/{name}"
        union |= m
    if not with_bg:
        return res
    name = f"chain_{tag}_{n}_kind_bg.png"
    Image.fromarray((~union * 255).astype(np.uint8)).convert("RGB").save(inp / name)
    return res, (f"v3kf/{name}" if res else None)


def text_cond(a, wf, spec, rd, n, pal, inp):
    """한 뷰의 문장 조건: --bg-prompt (전역 문장에서 개체 단어 빼기), --kind-text (개체 마스크 문장),
    --kind-text-exclusive (개체 영역에서 전역 문장 빼기)."""
    if a.bg_prompt:
        wf["tA"]["inputs"]["text"] = kfgen.PROMPT_A_BG
        wf["tB"]["inputs"]["text"] = kfgen.PROMPT_B_BG
    if not a.kind_text:
        return
    texts = spec.get("object_texts")
    res = kind_masks(rd, n, pal, inp, a.tag, names=texts, with_bg=a.kind_text_exclusive)
    masks, bg = res if a.kind_text_exclusive else (res, None)
    kfgen.add_kind_text(wf, masks, a.kind_text_strength, texts, bg=bg)


def sky_of(a, n, depth_n):
    """신경 하늘 렌더 (신경하늘.py render → <sky-dir>/<n>.png) 와 대리 하늘 마스크 (깊이 0)."""
    S = np.asarray(Image.open(Path(a.sky_dir) / f"{n}.png").convert("RGB"), np.float64)
    return S, depth_n == 0


def ground_of(a, n):
    """지면 텍스처 투영 (지면_텍스처.py project → <ground-dir>/<n>.png, <n>_m.png)."""
    G = np.asarray(Image.open(Path(a.ground_dir) / f"{n}.png").convert("RGB"), np.float64)
    return G, np.asarray(Image.open(Path(a.ground_dir) / f"{n}_m.png")) > 127


def sky_err(png, S, ps):
    """생성 그림의 대리 하늘 화소가 신경 하늘에서 벗어난 정도 (화소값 평균 절대 차, 0–255)."""
    if not ps.any():
        return 0.0
    g_ = np.asarray(Image.open(png).convert("RGB").resize((S.shape[1], S.shape[0]), Image.LANCZOS), np.float64)
    return float(np.abs(g_[ps] - S[ps]).mean())


def run_masked(wf, tag, n, warped, m, out, inp):
    """옮긴 그림 + 화소별 강도 마스크로 Differential Diffusion 한 장 (정면 걸음과 같은 노드)."""
    Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)).save(out / f"{n}_warp.png")
    Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).save(out / f"{n}_mask.png")
    shutil.copy(out / f"{n}_warp.png", inp / f"chain_{tag}_{n}_warp.png")
    shutil.copy(out / f"{n}_mask.png", inp / f"chain_{tag}_{n}_mask.png")
    wf |= {
        "imgW": {"class_type": "LoadImage", "inputs": {"image": f"v3kf/chain_{tag}_{n}_warp.png"}},
        "imgM": {"class_type": "LoadImage", "inputs": {"image": f"v3kf/chain_{tag}_{n}_mask.png"}},
        "msk": {"class_type": "ImageToMask", "inputs": {"image": ["imgM", 0], "channel": "red"}},
        "lat": {"class_type": "VAEEncode", "inputs": {"pixels": ["imgW", 0], "vae": ["ckpt", 2]}},
        "nm": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["lat", 0], "mask": ["msk", 0]}},
        "dd": {"class_type": "DifferentialDiffusion", "inputs": {"model": wf["ks"]["inputs"]["model"]}},
    }
    wf["ks"]["inputs"]["model"] = ["dd", 0]
    wf["ks"]["inputs"]["latent_image"] = ["nm", 0]
    fn = kfgen.wait(kfgen.post(wf))[0]
    shutil.copy(kfgen.COMFY_DIR / "output" / fn, out / f"{n}.png")


def neg_for_world(wf, spec):
    """12/02: 출처 세계 모드에 건물이 있으면 전역 부정 프롬프트에서 building·house 를 뺀다 (건물 마스크 문장과 싸우지 않게)."""
    texts = spec.get("object_texts") or {}
    if any(kfgen.veg.ade_of(k) in kfgen.NEG_STRUCT for k in texts):
        t = wf["neg"]["inputs"]["text"]
        for w in kfgen.NEG_STRUCT:
            t = t.replace(f", {w}", "").replace(f"{w}, ", "")
        wf["neg"]["inputs"]["text"] = t
    return wf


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
    ap.add_argument("--substeps", action="store_true", help="웨이포인트 사이 중간 걸음으로 연쇄한다 (사양 substeps)")
    ap.add_argument("--depth-src", choices=["proxy", "moge", "hybrid"], default="hybrid")
    ap.add_argument("--agree", type=float, default=1.35, help="hybrid: 그림 깊이/대리 깊이 비가 이 배 안이면 '맞음'")
    ap.add_argument("--sky-far", type=float, default=300.0, help="hybrid: 그림 깊이가 이보다 멀면 하늘로 본다 (m)")
    ap.add_argument("--cum", action="store_true",
                    help="누적 확대 지도 (12/01): 강도를 이번 걸음 확대가 아니라 '마지막으로 새로 그린 뒤 누적된 확대' 로 정한다")
    ap.add_argument("--mag-lo", type=float, default=1.2, help="이 확대 이하면 keep 강도")
    ap.add_argument("--mag-hi", type=float, default=2.0, help="이 확대 이상이면 stretch 강도")
    ap.add_argument("--sides", action="store_true", help="정면 연쇄 뒤에 좌·우 뷰도 연쇄한다 (사양 sides)")
    ap.add_argument("--sides-only", action="store_true", help="정면은 이미 있는 --tag 결과를 쓰고 좌·우 뷰만 그린다")
    ap.add_argument("--side-colormatch", type=int, default=1, help="좌·우 뷰: 뒤 출처 색을 겹친 화소로 앞 출처에 맞춘다 (0 = 끔)")
    ap.add_argument("--side-seam", type=float, default=0.6, help="좌·우 뷰: 출처 경계 띠의 최소 다시 그리기 강도 (0 = 끔)")
    ap.add_argument("--side-seam-px", type=int, default=12, help="출처 경계 띠 반폭 (px)")
    ap.add_argument("--side-range", type=int, nargs=2, default=None, metavar=("K0", "K1"),
                    help="좌·우 뷰를 웨이포인트 K0~K1 자리만 (시험용, 예: 4 6). 범위 첫 자리는 정면에서만 옮긴다")
    ap.add_argument("--side-list", default=None,
                    help="좌·우 뷰를 이 목록만 — 좌우뷰_선택.py 의 selection.json ('chosen') 또는 쉼표로 쓴 이름. "
                         "빠진 자리의 '직전 옆 뷰' 는 같은 쪽에서 마지막으로 그린 옆 뷰가 된다")
    ap.add_argument("--kind-text", action="store_true",
                    help="T3: 종 분할(_kind.png)의 클래스마다 개체 문장을 그 영역에만 건다 (키프레임_생성.KIND_TEXT)")
    ap.add_argument("--kind-text-strength", type=float, default=1.0)
    ap.add_argument("--kind-text-exclusive", action="store_true",
                    help="12/03 혼종 재시험 B: 전역 문장을 개체 마스크 바깥에만 건다 (--kind-text 와 함께)")
    ap.add_argument("--bg-prompt", action="store_true",
                    help="12/03 혼종 재시험 A: 전역 A·B 문장에서 개체 단어를 뺀다 (키프레임_생성.PROMPT_A_BG·B_BG)")
    ap.add_argument("--sky-dir", default=None,
                    help="12/02 문제 1 신경 하늘: 대리 세계 하늘(깊이 0) 화소를 이 폴더의 <이름>.png (신경하늘.py render) 로 채우고 "
                         "--sky-strength 로만 다시 그린다. 하늘을 앞 그림에서 옮기지 않는다 (구름이 끝까지 실려 가던 것). wp00 도 하늘만 고친다")
    ap.add_argument("--sky-strength", type=float, default=0.25, help="신경 하늘 화소의 다시 그리기 강도")
    ap.add_argument("--ground-dir", default=None,
                    help="12/02 문제 4 지면 텍스처: 지면 화소를 이 폴더의 <이름>.png·<이름>_m.png (지면_텍스처.py project) 에서 출발해 "
                         "--ground-strength 로만 다시 그린다 (발밑이 앞 그림에서 늘어나 흐르지 않게, 모든 프레임이 같은 무늬)")
    ap.add_argument("--ground-strength", type=float, default=0.4, help="지면 텍스처 화소의 다시 그리기 강도")
    ap.add_argument("--args-from", default=None,
                    help="이 태그(unity/out/kf/<태그>/params.json)의 연쇄 인자를 기본값으로 — 시험을 기준선과 같은 설정으로 돌린다. "
                         "tag·sides·sides-only·side-range·kind-text·kind-text-exclusive·bg-prompt 는 가져오지 않고, 명령행에 쓴 값이 이긴다")
    a = ap.parse_args()
    if a.args_from:
        saved = json.load(open(Path(a.renders) / "kf" / a.args_from / "params.json"))["args"]
        skip = {"tag", "sides", "sides_only", "side_range", "side_list", "kind_text", "kind_text_strength", "kind_text_exclusive", "bg_prompt", "args_from", "renders", "spec",
                "sky_dir", "sky_strength", "ground_dir", "ground_strength"}
        known = {act.dest for act in ap._actions}
        ap.set_defaults(**{k: v for k, v in saved.items() if k in known and k not in skip})
        a = ap.parse_args()
        print("인자 (--args-from", a.args_from + "):", {k: v for k, v in vars(a).items() if k in saved and k not in skip})

    if a.kind_text_exclusive and not a.kind_text:
        ap.error("--kind-text-exclusive 는 --kind-text 와 함께 쓴다")

    rd = Path(a.renders)
    g = argparse.Namespace(**json.load(open(rd / "kf" / a.base / "params.json")))
    if not isinstance(getattr(g, "use", None), list):   # --use 이전에 만든 구성은 depth+segment
        g.use = ["depth", "segment"]
    spec = json.load(open(a.spec, encoding="utf-8"))
    R = json.load(open(rd / "renders.json"))
    W, H = R["width"], R["height"]
    f = (H / 2) / np.tan(np.radians(R["vfov_deg"] / 2))
    cams = sorted(spec["cameras"], key=lambda c: c["k"])
    for c in cams:
        c["name"] = f"wp{c['k']:02d}"
    views = list(cams)
    if a.substeps:                                   # 웨이포인트 사이 중간 걸음 (사양의 substeps, 이름 wpKK_sJ)
        subs = spec.get("substeps", [])
        views = []
        for c in cams:
            views.append(c)
            views += [s_ for s_ in subs if s_["k0"] == c["k"]]
    dep = {v["name"]: np.fromfile(rd / f"{v['name']}_depth.f32", "<f4").reshape(H, W)[::-1].astype(np.float64) for v in views}

    pal = {p["name"]: (p["r"], p["g"], p["b"]) for p in spec["palette"]}
    fov_x = float(np.degrees(2 * np.arctan(W / (2 * f))))
    inp = kfgen.COMFY_DIR / "input" / "v3kf"
    inp.mkdir(parents=True, exist_ok=True)
    for fn in ("A_tail.png", "B_head.png"):
        shutil.copy(rd / "ends" / fn, inp / fn)
    out = rd / "kf" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if a.sides_only:
        side_pass(a, g, spec, rd, out, inp, W, H, f, pal, fov_x)
        return

    k0 = cams[0]["k"]
    shutil.copy(rd / "kf" / a.base / f"wp{k0:02d}.png", out / f"wp{k0:02d}.png")
    if a.sky_dir or a.ground_dir:                    # wp00 도 하늘·지면만 고친다 (나머지는 강도 0 — 그대로)
        n0 = f"wp{k0:02d}"
        src0 = np.asarray(Image.open(out / f"{n0}.png").convert("RGB").resize((W, H), Image.LANCZOS), np.float64)
        m0 = np.zeros((H, W))
        S, ps = (sky_of(a, n0, dep[n0]) if a.sky_dir else (None, np.zeros((H, W), bool)))
        src0[ps] = S[ps] if S is not None else src0[ps]
        m0[ps] = a.sky_strength
        if a.ground_dir:
            Gt, pg = ground_of(a, n0)
            src0[pg] = Gt[pg]
            m0[pg] = a.ground_strength
        m0 = ndimage.gaussian_filter(m0, a.feather)
        wf = kfgen.workflow(g, f"v3kf/{n0}_depth_cn.png", f"v3kf/{n0}_seg.png", cams[0]["w_mean"], f"v3kf_{a.tag}_{n0}", g.seed)
        for src_, dst_ in ((rd / f"{n0}_depth_cn.png", f"{n0}_depth_cn.png"), (rd / f"{n0}_seg.png", f"{n0}_seg.png")):
            shutil.copy(src_, inp / dst_)
        text_cond(a, wf, spec, rd, n0, pal, inp)
        neg_for_world(wf, spec)
        run_masked(wf, a.tag, n0, src0, m0, out, inp)
        print(f"{n0} 하늘·지면만 고침 (하늘 {ps.mean():.0%}" + (f", 하늘 오차 {sky_err(out / f'{n0}.png', S, ps):.1f}" if S is not None else "")
              + (f", 지면 {pg.mean():.0%}" if a.ground_dir else "") + ")", flush=True)
    tiles = [("A 출구 (3DGS)", Image.open(rd / "ends" / "A_tail.png")),
             (f"wp{k0:02d} ({a.base})", Image.open(out / f"wp{k0:02d}.png"))]
    stats = []
    cum = {f"wp{k0:02d}": np.ones((H, W))}          # 누적 확대 지도: 화소마다 마지막으로 새로 그린 뒤 늘어난 배율
    t0 = time.time()
    for i, (ca, cb) in enumerate(zip(views[:-1], views[1:]), 1):
        ka, kb = ca["name"], cb["name"]
        n = kb
        src = np.asarray(Image.open(out / f"{ka}.png").convert("RGB").resize((W, H), Image.LANCZOS), np.float64)
        Ca, Cb = (np.array([c["x"], c["y"], c["z"]]) for c in (ca, cb))
        agree_a = None
        if a.depth_src in ("moge", "hybrid"):
            dm, valid = moge_depth(out / f"{ka}.png", fov_x)
            g_ = ground_mask(rd / f"{ka}_seg.png", pal) & valid & (dep[ka] > 0) & (dm > 0)
            g_[: H // 2] = False
            scale = float(np.median(dep[ka][g_] / dm[g_])) if g_.sum() > 500 else 1.0
            dm = dm * scale
        else:
            scale = 1.0
        if a.depth_src == "moge":
            da = dm
            db = splat_forward(da, Ca, Cb, f, W, H)
        else:
            da, db = dep[ka], dep[kb]
        warped, vis, mag, (u, v) = warp_prev(src, da, db, Ca, Cb, f, W, H)
        if a.depth_src == "hybrid":
            # 계획(대리)과 실제(그림)가 맞는 곳만 보존한다. 옮기는 기하는 대리 — 표류하지 않는다.
            img_sky = ~valid | (dm <= 0) | (dm > a.sky_far)
            prx_sky = dep[ka] == 0
            ratio = np.where((dm > 0) & (dep[ka] > 0), dm / np.maximum(dep[ka], 1e-6), 0)
            agree_a = (~img_sky & ~prx_sky & (np.abs(np.log(np.maximum(ratio, 1e-6))) < np.log(a.agree))) | (img_sky & prx_sky)
            ag = ndimage.map_coordinates(agree_a.astype(np.float64), [np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)], order=0) > 0.5
            vis = vis & ag
            sky = (dep[ka] == 0) & (db == 0) & img_sky      # 둘 다 하늘이라고 하는 곳만 무한원으로
        else:
            sky = (da == 0) & (db == 0)                     # 하늘 = 무한원: 같은 화소
        warped[sky] = src[sky]
        vis = vis | sky
        mag = np.where(sky, 1.0, mag)
        ps = None
        if a.sky_dir:                                   # 신경 하늘: 대리 하늘 화소는 앞 그림이 아니라 하늘 모델에서
            S, ps = sky_of(a, kb, dep[kb])
            warped[ps] = S[ps]
            vis = vis | ps
            mag = np.where(ps, 1.0, mag)
            sky = ps
        pg = None
        if a.ground_dir:                                # 지면 텍스처: 지면 화소는 세계 좌표 텍스처 투영에서
            Gt, pg = ground_of(a, kb)
            warped[pg] = Gt[pg]
            vis = vis | pg
            mag = np.where(pg, 1.0, mag)

        # 빈 곳은 가장 가까운 옮긴 화소로 채워 둔다 (강도 1.0 이라 내용은 다시 그려지고, 색 출발점만 준다)
        if vis.any():
            idx = ndimage.distance_transform_edt(~vis, return_distances=False, return_indices=True)
            warped = warped[idx[0], idx[1]]
        if a.cum:
            # 11/30 keep 0.1 의 실패: 걸음마다 확대 1.1~1.3 배라 늘 '보존' 에 걸려, 4 걸음이면 2.4 배 늘어난 것이 그대로
            # 남아 발밑이 흘렀다. k 의 누적 배율을 같은 대응으로 옮겨 와 이번 확대를 곱한다. 하늘은 같은 화소.
            carried = ndimage.map_coordinates(cum[ka], [np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)], order=1)
            carried = np.where(sky, cum[ka], carried)
            stretch = np.where(vis, carried * mag, 1.0)
        else:
            stretch = mag
        t = np.clip((stretch - a.mag_lo) / (a.mag_hi - a.mag_lo), 0, 1)
        m = np.where(vis, a.keep + (a.stretch - a.keep) * t, 1.0)
        if ps is not None:
            m = np.where(ps, a.sky_strength, m)
            stretch = np.where(ps, 1.0, stretch)
        if pg is not None:
            m = np.where(pg, a.ground_strength, m)
            stretch = np.where(pg, 1.0, stretch)
        m = np.where(vis, ndimage.gaussian_filter(m, a.feather), 1.0)   # 빈 곳은 1 로 두고, 보존 영역만 경계를 부드럽게
        # 강도 m 으로 다시 그린 화소는 그만큼 새것이 된다: 누적^(1−m) — m=1 이면 1 로, m=0 이면 그대로
        cum[kb] = np.where(vis, np.maximum(stretch, 1.0) ** (1.0 - m), 1.0)
        np.save(out / f"{kb}_cum.npy", cum[kb].astype(np.float16))     # 좌·우 뷰 단계가 이어받는다
        Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)).save(out / f"{n}_warp.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"{n}_mask.png")
        shutil.copy(out / f"{n}_warp.png", inp / f"chain_{a.tag}_{n}_warp.png")
        shutil.copy(out / f"{n}_mask.png", inp / f"chain_{a.tag}_{n}_mask.png")
        shutil.copy(rd / f"{n}_depth_cn.png", inp / f"{n}_depth_cn.png")
        shutil.copy(rd / f"{n}_seg.png", inp / f"{n}_seg.png")

        wf = kfgen.workflow(g, f"v3kf/{n}_depth_cn.png", f"v3kf/{n}_seg.png", cb["w_mean"], f"v3kf_{a.tag}_{n}",
                            g.seed + i * a.seed_step)
        text_cond(a, wf, spec, rd, n, pal, inp)
        neg_for_world(wf, spec)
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
        s = {"wp": n, "w": cb["w_mean"], "agree_a": float(agree_a.mean()) if agree_a is not None else None, "vis": float(vis.mean()), "sky": float(sky.mean()), "scale": scale, "mag_med": float(np.median(mag[vis])) if vis.any() else 0,
             "mask_mean": float(m.mean()),
             "cum_med": float(np.median(stretch[vis])) if vis.any() else 0,
             "cum_p90": float(np.percentile(stretch[vis], 90)) if vis.any() else 0}
        if ps is not None:
            s["sky_err"] = sky_err(out / f"{n}.png", S, ps)
        stats.append(s)
        if "k" in cb:                                # 줄 그림에는 웨이포인트만
            tiles.append((f"{n} w={cb['w_mean']:.2f}", Image.open(out / f"{n}.png")))
        print(f"{n} 옮김 {s['vis']:.0%} (하늘 {s['sky']:.0%}) 축척 {scale:.2f} 일치 {s['agree_a'] if s['agree_a'] is None else round(s['agree_a'], 2)} 확대 {s['mag_med']:.2f} 누적 {s['cum_med']:.2f}/{s['cum_p90']:.2f} 평균강도 {s['mask_mean']:.2f}" + (f" 하늘오차 {s['sky_err']:.1f}" if 'sky_err' in s else "") + f"  ({time.time() - t0:.0f}s)", flush=True)
    tiles.append(("B 입구 (3DGS)", Image.open(rd / "ends" / "B_head.png")))

    kfgen_tiles_sheet(tiles, out / "strip.jpg")
    json.dump({"args": vars(a), "gen": vars(g), "steps": stats}, open(out / "params.json", "w"), indent=1, default=str)
    print("→", out / "strip.jpg", f"총 {time.time() - t0:.0f}s")
    if a.sides:
        side_pass(a, g, spec, rd, out, inp, W, H, f, pal, fov_x)


def side_pass(a, g, spec, rd, out, inp, W, H, f, pal, fov_x):
    """좌·우 뷰 연쇄 (v3.12 '지금 데이터셋에 빠진 것: 옆 방향').

    옆 뷰 b (자리 p, yaw ±θ) 는 두 곳에서 옮겨 온다 — 우선순위 순서로 채운다.
      1. 같은 자리 정면 p (회전만, 이미 정면 연쇄로 그려졌다) — 3DGS 에서 같은 순간에 함께 보이므로 가장 먼저 맞춘다
      2. 직전 자리 같은 쪽 옆 뷰 (전진) — 옆 뷰끼리의 일관성
    옮긴 화소의 강도·누적 확대·hybrid 일치 검사·하늘(무한원, 회전으로 옮김)은 정면 연쇄와 같은 규칙.
    """
    fronts = {c["name"] if "name" in c else f"wp{c['k']:02d}": c for c in spec["cameras"] + spec.get("substeps", [])}
    sides = sorted(spec.get("sides", []), key=lambda s_: (s_["x"], s_["name"][-1]))
    assert sides, "사양에 sides 가 없다 — 대리세계_사양.py --side-yaw 로 다시 짓는다"
    order = {s_["name"]: j for j, s_ in enumerate(sides)}   # 시드 순번 — 범위를 잘라도 전체 실행과 같은 시드
    if a.side_range:                                 # 시험용: 이 웨이포인트 자리만
        sides = [s_ for s_ in sides if a.side_range[0] <= s_["k0"] <= a.side_range[1]]
    if a.side_list:                                  # ④″ 방법 2: 대리 세계 가시성으로 고른 옆 뷰만
        keep = (set(json.load(open(a.side_list, encoding="utf-8"))["chosen"]) if a.side_list.endswith(".json")
                else {n.strip() for n in a.side_list.split(",") if n.strip()})
        miss = keep - {s_["name"] for s_ in sides}
        if miss:
            raise SystemExit(f"--side-list 에 사양에 없는 옆 뷰: {sorted(miss)}")
        sides = [s_ for s_ in sides if s_["name"] in keep]
        print(f"옆 뷰 {len(sides)} 장만 (--side-list {a.side_list})")
    dep = {}

    def depth(n):
        if n not in dep:
            dep[n] = np.fromfile(rd / f"{n}_depth.f32", "<f4").reshape(H, W)[::-1].astype(np.float64)
        return dep[n]

    def cam_of(n):
        c = fronts.get(n) or next(s_ for s_ in sides if s_["name"] == n)
        return np.array([c["x"], c["y"], c["z"]]), float(c.get("yaw_deg", 0.0))

    def source(sn, b):
        """sn 그림을 b 로 옮긴다 → warped, 보존 가능 vis, 누적 확대 stretch, sky"""
        src = np.asarray(Image.open(out / f"{sn}.png").convert("RGB").resize((W, H), Image.LANCZOS), np.float64)
        (Ca, ya), (Cb, yb) = cam_of(sn), cam_of(b["name"])
        da, db = depth(sn), depth(b["name"])
        dm, valid = moge_depth(out / f"{sn}.png", fov_x)
        g_ = ground_mask(rd / f"{sn}_seg.png", pal) & valid & (da > 0) & (dm > 0)
        g_[: H // 2] = False
        dm = dm * (float(np.median(da[g_] / dm[g_])) if g_.sum() > 500 else 1.0)
        warped, vis, mag, (u, v), (ui, vi, ok_inf) = warp_general(src, da, db, Ca, Cb, ya, yb, f, W, H)
        img_sky = ~valid | (dm <= 0) | (dm > a.sky_far)
        ratio = np.where((dm > 0) & (da > 0), dm / np.maximum(da, 1e-6), 0)
        agree = (~img_sky & (da > 0) & (np.abs(np.log(np.maximum(ratio, 1e-6))) < np.log(a.agree))) | (img_sky & (da == 0))
        cu, cv = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
        vis = vis & (ndimage.map_coordinates(agree.astype(np.float64), [cv, cu], order=0) > 0.5)
        ciu, civ = np.clip(ui, 0, W - 1), np.clip(vi, 0, H - 1)
        both_sky = ndimage.map_coordinates((img_sky & (da == 0)).astype(np.float64), [civ, ciu], order=0) > 0.5
        sky = ok_inf & (db == 0) & both_sky
        warped[sky] = np.stack([ndimage.map_coordinates(src[..., c], [civ, ciu], order=1) for c in range(3)], -1)[sky]
        cf = out / f"{sn}_cum.npy"
        cum_s = np.load(cf).astype(np.float64) if cf.exists() else np.ones((H, W))   # 옛 정면 결과에는 없다 → 1
        carried = np.where(sky, ndimage.map_coordinates(cum_s, [civ, ciu], order=1),
                           ndimage.map_coordinates(cum_s, [cv, cu], order=1))
        vis = vis | sky
        stretch = np.where(vis, carried * np.where(sky, 1.0, mag), 1.0)
        return warped, vis, stretch, sky

    stats, t0 = [], time.time()
    prev = {}
    for i, b in enumerate(sides):
        n, tag_ = b["name"], b["name"][-1]
        srcs = [b["base"]] + ([prev[tag_]] if tag_ in prev else [])
        warped = np.zeros((H, W, 3))
        vis = np.zeros((H, W), bool)
        stretch = np.ones((H, W))
        sky = np.zeros((H, W), bool)
        cover, gains = [], []
        sid = np.full((H, W), -1)                       # 화소마다 어느 출처에서 왔나
        for j, sn in enumerate(srcs):                   # 앞 출처가 채운 화소는 덮지 않는다
            w_, v_, s_, k_ = source(sn, b)
            both = v_ & vis
            if a.side_colormatch and both.sum() > 2000:
                # 12/01: 정면·직전 옆이 같은 곳을 다른 노출로 그려 출처 경계에 세로 이음선이 생겼다 →
                # 겹치는 화소의 채널별 평균 비로 뒤 출처를 앞 출처에 맞춘다
                gain = warped[both].mean(0) / np.maximum(w_[both].mean(0), 1e-3)
                gain = np.clip(gain, 0.7, 1.4)
                w_ = w_ * gain
                gains.append([round(float(x), 3) for x in gain])
            new = v_ & ~vis
            warped[new], stretch[new], sky[new] = w_[new], s_[new], k_[new]
            sid[new] = j
            vis |= new
            cover.append(float(new.mean()))
        ps = None
        if a.sky_dir:                                   # 신경 하늘: 대리 하늘 화소는 출처 그림이 아니라 하늘 모델에서
            S, ps = sky_of(a, n, depth(n))
            warped[ps], stretch[ps], sky = S[ps], 1.0, ps
            vis |= ps
            sid[ps] = -1                                # 하늘 경계는 출처 이음선 띠로 세지 않는다
        pg = None
        if a.ground_dir:
            Gt, pg = ground_of(a, n)
            warped[pg], stretch[pg] = Gt[pg], 1.0
            vis |= pg
            sid[pg] = -1
        if vis.any():
            idx = ndimage.distance_transform_edt(~vis, return_distances=False, return_indices=True)
            warped = warped[idx[0], idx[1]]
        t = np.clip((stretch - a.mag_lo) / (a.mag_hi - a.mag_lo), 0, 1)
        m = np.where(vis, a.keep + (a.stretch - a.keep) * t, 1.0)
        if ps is not None:
            m = np.where(ps, a.sky_strength, m)
        if pg is not None:
            m = np.where(pg, a.ground_strength, m)
        if a.side_seam > 0:
            # 출처가 바뀌는 경계 양쪽 띠는 a.side_seam 강도 이상으로 다시 그린다 (보존된 두 그림이 칼로 자른 듯 붙지 않게)
            edge = np.zeros((H, W), bool)
            edge[:, 1:] |= (sid[:, 1:] != sid[:, :-1]) & (sid[:, 1:] >= 0) & (sid[:, :-1] >= 0)
            edge[1:, :] |= (sid[1:, :] != sid[:-1, :]) & (sid[1:, :] >= 0) & (sid[:-1, :] >= 0)
            band = ndimage.binary_dilation(edge, iterations=a.side_seam_px)
            m = np.where(band & vis, np.maximum(m, a.side_seam), m)
        m = np.where(vis, ndimage.gaussian_filter(m, a.feather), 1.0)
        np.save(out / f"{n}_cum.npy", np.where(vis, np.maximum(stretch, 1.0) ** (1.0 - m), 1.0).astype(np.float16))
        Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)).save(out / f"{n}_warp.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"{n}_mask.png")
        for src_, dst_ in ((out / f"{n}_warp.png", f"chain_{a.tag}_{n}_warp.png"), (out / f"{n}_mask.png", f"chain_{a.tag}_{n}_mask.png"),
                           (rd / f"{n}_depth_cn.png", f"{n}_depth_cn.png"), (rd / f"{n}_seg.png", f"{n}_seg.png")):
            shutil.copy(src_, inp / dst_)
        wf = kfgen.workflow(g, f"v3kf/{n}_depth_cn.png", f"v3kf/{n}_seg.png", b["w_mean"], f"v3kf_{a.tag}_{n}",
                            g.seed + 5000 + order[n] * a.seed_step)
        text_cond(a, wf, spec, rd, n, pal, inp)
        neg_for_world(wf, spec)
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
        prev[tag_] = n
        s = {"view": n, "sources": srcs, "cover": cover, "gain": gains, "vis": float(vis.mean()), "sky": float(sky.mean()),
             "cum_med": float(np.median(stretch[vis])) if vis.any() else 0, "mask_mean": float(m.mean())}
        if ps is not None:
            s["sky_err"] = sky_err(out / f"{n}.png", S, ps)
        stats.append(s)
        print(f"{n} 옮김 {s['vis']:.0%} (정면 {cover[0]:.0%}" + (f", 직전 옆 {cover[1]:.0%}" if len(cover) > 1 else "")
              + f", 하늘 {s['sky']:.0%}) 누적 {s['cum_med']:.2f} 평균강도 {s['mask_mean']:.2f}" + (f" 하늘오차 {s['sky_err']:.1f}" if 'sky_err' in s else "") + f"  ({time.time() - t0:.0f}s)", flush=True)

    rows = []                                           # 확인용: 웨이포인트마다 좌 | 정면 | 우
    for c in spec["cameras"]:
        fn_ = f"wp{c['k']:02d}"
        have = [(out / f"{fn_}_{sd}.png").exists() for sd in "LR"]
        if not any(have):                               # --side-range·--side-list 밖은 옆 뷰가 없다
            continue
        blank = Image.new("RGB", (64, 36), "gray")
        rows += [(f"{fn_}_L" if have[0] else f"{fn_}_L (없음)", Image.open(out / f"{fn_}_L.png") if have[0] else blank),
                 (f"{fn_} w={c['w_mean']:.2f}", Image.open(out / f"{fn_}.png")),
                 (f"{fn_}_R" if have[1] else f"{fn_}_R (없음)", Image.open(out / f"{fn_}_R.png") if have[1] else blank)]
    kfgen_tiles_sheet(rows, out / "sides_strip.jpg", cols=3)
    json.dump({"args": vars(a), "steps": stats}, open(out / "sides_params.json", "w"), indent=1, default=str)
    print("→", out / "sides_strip.jpg", f"총 {time.time() - t0:.0f}s")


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
