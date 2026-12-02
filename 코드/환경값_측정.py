"""v3 ① 환경값 측정 — 장면 프레임에서 환경값 벡터 e 를 뽑는다.

    e = (나무, 지면, 하늘, 기타 | 야자비율, 모래비율, 길비율 | 지면녹색도, 밝기, 색온도)
         └ 분할 화소 비율, 합 = 1 ┘ └ 구성 비율 (조건부) ┘   └──── 이미지 통계 ────┘

🔴 11/30 리뷰 (계획 v3.12) 로 바뀐 것
   - e 를 닫는다: 지면 = 흙바위 + 모래 + 풀 + 길, '기타' 도 e 에 넣어 나무 + 지면 + 하늘 + 기타 = 1.
     (전에는 길·기타가 빠져 A 의 포장길, B 의 건물 0.17 이 섞을 때 조용히 사라졌다)
   - 구성 비율을 따로 둔다 — 야자비율 = 야자/나무, 모래비율 = 모래/지면, 길비율 = 길/지면.
     환경 필드가 성분마다 다른 구동 변수로 섞을 수 있게 (나무는 고도, 모래·야자는 바다 근접 …).
   - 밝기·색온도는 **하늘·사람을 뺀 화소**로 잰다. 화면 전체로 재면 하늘 비율과 엉킨다 —
     B 의 8,300 K 는 해변 색보다 하늘 48 % 의 결과였을 수 있다. 전체 값은 '_전체' 로 비교용으로 남긴다.
   - 🔴 모래 ↔ 흙 이 마른 풀 ↔ 흙처럼 프레임마다 뒤집히는지 frames.csv 로 반드시 확인할 것.
     뒤집히면 모래비율 대신 지면 색(밝기·녹색도)으로 대신한다.

🔴 12/01 (계획 '12/01 리뷰', 시험 T1): ADE 'plant'(덤불·관목)를 '나무' 에서 떼어 '덤불' 그룹으로 센다.
   '나무' 는 그대로 tree + palm + plant 의 합이라 e 는 바뀌지 않고, 구성 비율 덤불비율 = 덤불/나무 가 늘어난다
   (csv·summary 에만 — E_KEYS 는 그대로, 환경필드.py 를 건드리지 않는다). 대리 세계가 B 의 비야자를 활엽수로
   지어 혼종이 나왔다 → 덤불을 따로 짓기 위한 값. 🔴 아래 풀↔흙 처럼 tree↔plant 가 프레임마다 뒤집히는지
   끝에 찍는 '덤불 안정성' 으로 먼저 본다.

🔴 '흙·바위' 와 '풀' 을 e 에서 따로 두지 않는다 (2026-11-29 실측).
   B(마른 평원)의 똑같이 생긴 마른 땅이 프레임에 따라 earth 로 갔다가 grass/field 로
   갔다: 풀 비율이 0.00 → 0.45 → 0.81 → 0.00 으로 뒤집혔다. 분할 모델은 마른 풀과
   흙을 안정적으로 가르지 못한다. 그래서 둘을 '지면' 으로 합치고(합은 안정적이다),
   '얼마나 푸른 땅인가' 는 라벨이 아니라 색으로 잰다 — 지면 화소의 녹색도
   ExG = 2g − r − b (색도 좌표 r,g,b = R,G,B / (R+G+B)). 라벨 대신 연속값이라
   마른 평원 ↔ 푸른 풀밭이 매끄럽게 이어진다. 흙바위·풀 각각의 비율도 csv 에는 남긴다.

계획(v3.3 ①, v3.5)의 두 원칙을 지킨다.
  1. 측정할 수 있는 것만 넣는다 — 분할 화소 비율과 이미지 통계뿐.
  2. 측정 모델과 채점 모델을 분리한다 — 생성 조건을 만들 때(측정)는 Mask2Former,
     생성 결과를 다시 잴 때(채점)는 SegFormer 를 쓴다. 같은 모델로 만들고 같은
     모델로 재면 자기채점이 된다 (v2 에서 지표에 여러 번 속은 교훈).

그룹은 ADE20K 150 클래스를 '이름'으로 묶는다 (id 를 하드코딩하지 않는다 — 모델마다
id2label 순서가 같다는 보장이 없다). 묶이지 않은 클래스는 '기타' 로 남겨서, 비율의
합이 항상 1 이 되고 무엇이 빠졌는지 보이게 한다. '길' 과 '사람' 은 e 에 넣지 않지만
따로 센다 — 길은 A(포장 산책로)에서 큰 몫이라 빠지면 나무·풀 비율이 왜곡돼 보이고,
사람은 3DGS floater 원인이었다(v2 11/27) — 사람이 찍힌 프레임을 걸러낼 때 쓴다.

출력 (--out 디렉터리):
  frames.csv     프레임별 그룹 비율 + 밝기 + 색온도
  summary.json   장면 전체 평균·표준편차, 그리고 경계 구간(앞/뒤 --edge 비율) 평균
                 → A 는 '뒤' 끝(출구), B 는 '앞' 끝(입구)이 이음새 쪽 값이다
  overlay/       분할 결과를 그룹 색으로 칠한 확인용 그림 (--overlays 장)
                 숫자만 믿지 말고 반드시 눈으로 볼 것

예:
  ~/venv/ltx/bin/python 코드/환경값_측정.py \
      --scene ~/data/dl3dv/4K/1dd87b9e... --out 결과/v3/환경값/A --stride 4
  # 채점용 모델로:
  ... --model nvidia/segformer-b5-finetuned-ade-640-640
"""
import argparse
import csv
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (AutoImageProcessor, AutoModelForSemanticSegmentation,
                          AutoModelForUniversalSegmentation)

MEASURE_MODEL = "facebook/mask2former-swin-large-ade-semantic"
SCORE_MODEL = "nvidia/segformer-b5-finetuned-ade-640-640"

# 그룹 → ADE20K 라벨 이름에 들어 있는 단어. 라벨은 "tree", "earth, ground",
# "rock, stone" 처럼 쉼표로 동의어가 붙어 있으므로 동의어 단위로 정확히 맞춘다.
# 12/02: 식생 그룹(나무·야자·덤불 …)은 식생_클래스.json 에서 — 대리 세계·생성 조건·채점과 같은 라벨 공간.
#   식생 그룹의 합이 e 의 '나무', base 가 아닌 그룹마다 구성 비율 (ratio = 그룹/나무). 12/01 T1 에서 plant 를 '덤불' 로 뗐다.
_v = importlib.util.spec_from_file_location("veg", Path(__file__).resolve().parent / "식생_클래스.py")
veg = importlib.util.module_from_spec(_v)
_v.loader.exec_module(veg)
VEG = list(veg.VEG_GROUPS)                                         # e '나무' = 식생 그룹 합
STRUCT = list(veg.STRUCT_GROUPS)                                    # 12/02: 건물 — 기타에서 떼어 센다, e '기타' 에는 그대로 들어간다
VEG_RATIOS = [(c["group"], c["ratio"]) for c in veg.subs(set(veg.KIND_TO_ADE))]
GROUPS = {
    **veg.GROUP_WORDS,
    "흙바위": ["earth", "ground", "rock", "stone", "mountain", "mount",
             "hill", "dirt track", "land", "soil"],
    "모래": ["sand"],
    "풀": ["grass", "field", "flower"],
    "하늘": ["sky"],
    "길": ["road", "route", "sidewalk", "pavement", "path", "stairs", "steps",
          "stairway", "staircase", "step", "stair"],
    "사람": ["person", "individual", "someone", "somebody", "mortal", "soul"],
}
# 환경값 벡터 e. 앞 넷은 화소 비율(합 1), 가운데 셋은 구성 비율, 뒤 셋은 이미지 통계.
E_KEYS = ["나무", "지면", "하늘", "기타", "야자비율", "모래비율", "길비율", "지면녹색도", "밝기", "색온도"]
ALL_KEYS = list(GROUPS) + ["기타"]
COLORS = {**veg.GROUP_OVERLAY, "흙바위": (160, 110, 60), "모래": (230, 210, 140), "풀": (150, 220, 80),
          "하늘": (110, 170, 255), "길": (200, 200, 200), "사람": (255, 0, 200),
          "기타": (40, 40, 40)}


def build_label_groups(id2label):
    """모델의 id2label 을 그룹 id 배열로 바꾼다. 어느 그룹에도 안 맞으면 '기타'."""
    lut = np.full(max(int(k) for k in id2label) + 1, ALL_KEYS.index("기타"), np.int64)
    used = {k: [] for k in ALL_KEYS}
    for i, name in id2label.items():
        syn = {s.strip().lower() for s in re.split(r"[,;]", name)}
        for g, words in GROUPS.items():
            if syn & set(words):
                lut[int(i)] = ALL_KEYS.index(g)
                used[g].append(name)
                break
    return lut, used


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def image_stats(rgb, mask=None):
    """밝기(0~1, sRGB 휘도 Y′)와 상관색온도(K, McCamy 근사). mask 가 있으면 그 화소만.

    색온도는 화소의 선형 RGB 평균(회색 세계 가정)을 XYZ → xy 로 바꿔 McCamy
    공식으로 근사한다. 절대값보다 A·B·생성 프레임 사이의 '상대 비교' 용이다.
    """
    x = rgb.astype(np.float64) / 255.0
    if mask is not None:
        if mask.sum() < 100:
            return float("nan"), float("nan")
        x = x[mask]
    luma = float((0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]).mean())
    lin = srgb_to_linear(x).reshape(-1, 3).mean(0)
    M = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    X, Y, Z = M @ lin
    s = X + Y + Z
    if s <= 1e-9:
        return luma, float("nan")
    cx, cy = X / s, Y / s
    n = (cx - 0.3320) / (0.1858 - cy)
    cct = 449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33
    return luma, float(cct)


def ground_greenness(rgb, mask):
    """지면 화소의 평균 녹색도 ExG = 2g − r − b (색도 좌표). 지면이 없으면 nan.

    마른 풀·흙은 0 근처나 음수, 푸른 풀은 양수. 노출에 덜 민감하도록 밝기로 나눈
    색도 좌표에서 잰다.
    """
    if mask.sum() < 100:
        return float("nan")
    x = rgb[mask].astype(np.float64)
    c = x / np.clip(x.sum(1, keepdims=True), 1e-6, None)
    return float((2 * c[:, 1] - c[:, 0] - c[:, 2]).mean())


class Segmenter:
    def __init__(self, model_id, device):
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        try:
            self.model = AutoModelForUniversalSegmentation.from_pretrained(model_id)
            self.kind = "universal"
        except (ValueError, KeyError):
            self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id)
            self.kind = "semantic"
        self.model.to(device).eval()
        if device.startswith("cuda"):
            self.model.half()
        self.device = device
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def __call__(self, img):
        inputs = self.proc(images=img, return_tensors="pt").to(self.device)
        if self.device.startswith("cuda"):
            inputs = {k: (v.half() if v.is_floating_point() else v) for k, v in inputs.items()}
        out = self.model(**inputs)
        seg = self.proc.post_process_semantic_segmentation(out, target_sizes=[img.size[::-1]])[0]
        return seg.cpu().numpy()


def list_frames(scene):
    scene = Path(scene).expanduser()
    for sub in ["images_4", "images_2", "images", ""]:
        d = scene / sub if sub else scene
        if d.is_dir():
            fs = sorted(p for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
            if fs:
                return fs
    raise SystemExit(f"프레임을 찾지 못했다: {scene}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="장면 디렉터리 (images_4/ 가 있는 곳) 또는 프레임 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MEASURE_MODEL, help=f"측정 기본값 {MEASURE_MODEL}, 채점은 {SCORE_MODEL}")
    ap.add_argument("--stride", type=int, default=4, help="몇 프레임마다 하나씩 잴지")
    ap.add_argument("--edge", type=float, default=0.1, help="경계 구간 비율 (앞/뒤)")
    ap.add_argument("--overlays", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞에서 N 장만")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    frames = list_frames(a.scene)[:: a.stride]
    if a.limit:
        frames = frames[: a.limit]
    out = Path(a.out)
    (out / "overlay").mkdir(parents=True, exist_ok=True)

    seg = Segmenter(a.model, a.device)
    lut, used = build_label_groups(seg.id2label)
    for g in GROUPS:
        if not used[g]:
            print(f"⚠️ 그룹 '{g}' 에 맞는 라벨이 이 모델에 없다")
    print("그룹 매핑:", json.dumps({g: v for g, v in used.items() if v}, ensure_ascii=False))

    ov_idx = set(np.linspace(0, len(frames) - 1, min(a.overlays, len(frames))).round().astype(int).tolist())
    rows = []
    for i, f in enumerate(frames):
        img = Image.open(f).convert("RGB")
        lab = lut[seg(img)]
        frac = np.bincount(lab.ravel(), minlength=len(ALL_KEYS)) / lab.size
        arr = np.asarray(img)
        ix = {k: ALL_KEYS.index(k) for k in ALL_KEYS}
        not_sky = (lab != ix["하늘"]) & (lab != ix["사람"])
        luma, cct = image_stats(arr, not_sky)                       # e 에 쓰는 값: 하늘·사람 뺀 화소
        luma_all, cct_all = image_stats(arr)                        # 비교용: 화면 전체 (11/30 이전 정의)
        row = {"frame": f.name, "t": i / max(len(frames) - 1, 1)}
        row.update({k: float(frac[j]) for j, k in enumerate(ALL_KEYS)})
        # e 를 닫는다: 나무(식생 그룹 합) + 지면(흙바위+모래+풀+길) + 하늘 + 기타(+사람) = 1
        row["나무만"] = row[veg.BASE["group"]]
        tot = sum(row[g] for g in VEG)
        row["나무"] = tot
        for g, rk in VEG_RATIOS:                                    # 야자비율·덤불비율 … = 그룹 / 나무
            row[rk] = row[g] / tot if tot > 1e-3 else float("nan")
        row["지면"] = row["흙바위"] + row["모래"] + row["풀"] + row["길"]
        row["기타"] = row["기타"] + row["사람"] + sum(row[g] for g in STRUCT)   # e 는 그대로 (건물은 기타 안)
        row["모래비율"] = row["모래"] / row["지면"] if row["지면"] > 1e-3 else float("nan")
        row["길비율"] = row["길"] / row["지면"] if row["지면"] > 1e-3 else float("nan")
        ground = np.isin(lab, [ix["흙바위"], ix["모래"], ix["풀"]])   # 녹색도는 길을 뺀 맨땅만
        row["지면녹색도"] = ground_greenness(arr, ground)
        row.update({"밝기": luma, "색온도": cct, "밝기_전체": luma_all, "색온도_전체": cct_all})
        rows.append(row)
        if i in ov_idx:
            pal = np.array([COLORS[k] for k in ALL_KEYS], np.uint8)
            mix = (0.45 * np.asarray(img) + 0.55 * pal[lab]).astype(np.uint8)
            Image.fromarray(np.concatenate([np.asarray(img), mix], 1)).save(out / "overlay" / f"{f.stem}.jpg", quality=85)
        if i % 20 == 0:
            print(f"[{i + 1}/{len(frames)}] {f.name} " + " ".join(f"{k}={row[k]:.2f}" for k in E_KEYS[:8] + ["사람"]))  # noqa

    keys = list(dict.fromkeys(ALL_KEYS + E_KEYS + [rk for _, rk in VEG_RATIOS] + ["나무만", "밝기_전체", "색온도_전체"]))
    with open(out / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "t"] + keys)
        w.writeheader()
        w.writerows(rows)

    def agg(rs):
        m = {k: float(np.nanmean([r[k] for r in rs])) for k in keys}
        sd = {k: float(np.nanstd([r[k] for r in rs])) for k in keys}
        return {"n": len(rs), "mean": m, "std": sd, "e": [m[k] for k in E_KEYS]}

    n_edge = max(1, int(round(len(rows) * a.edge)))
    summary = {
        "scene": str(a.scene), "model": a.model, "stride": a.stride,
        "e_keys": E_KEYS,
        "version": 2,
        "note": "v2 (11/30): 나무+지면+하늘+기타=1 로 닫힘, 구성 비율(야자·모래·길) 분리, 밝기·색온도는 하늘·사람 뺀 화소. "
                "흙바위·풀은 분할 모델이 마른 풀에서 뒤집으므로 e 에는 합친 '지면' 과 색 기반 '지면녹색도' 만 쓴다",
        "all": agg(rows), "head": agg(rows[:n_edge]), "tail": agg(rows[-n_edge:]),
        "person_frames": [r["frame"] for r in rows if r["사람"] > 0.002],
        "group_labels": {g: v for g, v in used.items() if v},
    }
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n== 장면 전체 평균 ==")
    for part in ["all", "head", "tail"]:
        m = summary[part]["mean"]
        print(f"  {part:4s} e: " + " ".join(f"{k}={m[k]:.3f}" for k in E_KEYS[:8]) + f" 밝기={m['밝기']:.3f} 색온도={m['색온도']:.0f}K"
              + f"  | (전체 화면: 밝기={m['밝기_전체']:.3f} 색온도={m['색온도_전체']:.0f}K) (흙바위={m['흙바위']:.3f} 모래={m['모래']:.3f} 풀={m['풀']:.3f} 길={m['길']:.3f})")
    print(f"  사람이 보이는 프레임 {len(summary['person_frames'])}/{len(rows)}")
    # T1 구성 비율 안정성: 이웃 측정 프레임 사이 비율이 크게 뛰면(풀↔흙 11/29: 0.00 → 0.45 → 0.81 → 0.00) 라벨을 못 믿는다
    for g, rk in VEG_RATIOS:
        sh = np.array([r[rk] for r in rows], float)
        ok = ~np.isnan(sh)
        if ok.sum() < 3:
            continue
        d = np.abs(np.diff(sh[ok]))
        print(f"  {g} 안정성: {rk} 평균 {np.nanmean(sh):.3f} ± {np.nanstd(sh):.3f}, 이웃 프레임 |Δ| 중앙 {np.median(d):.3f} "
              f"/ 90% {np.percentile(d, 90):.3f}, |Δ| > 0.3 인 곳 {int((d > 0.3).sum())}/{len(d)}  (나무 있는 프레임 {ok.sum()})")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
