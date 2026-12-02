"""종 일치율 — 생성 그림이 대리 세계가 정한 나무 종(활엽수/야자/덤불)을 따랐는가 (계획 '12/01 리뷰', 시험 T0·T2·T3).

대리 세계의 종 분할 <뷰>_kind.png (12/01 빌더, ADE tree/palm/plant 색) 를 정답으로, 생성 그림을
채점 모델(SegFormer — 측정 모델 Mask2Former 와 분리, 환경값_측정.py 원칙 2)로 분할해 비교한다.

  식생률    종 마스크 안에서 생성 그림이 식생(tree·palm·plant 중 하나)으로 잡힌 몫 — 나무를 그리긴 했나
  종 일치   식생으로 잡힌 화소 중 대리 종과 같은 클래스의 몫 — 맞는 종으로 그렸나
  혼종      종 마스크의 연결 성분(개체 근사, ≥ --min-area px) 중 식생 ≥ 50 % 인데 한 종 몫이 --purity 미만인 것
  오종      같은 성분 중 다수 종이 대리 종과 다른 것

마스크 경계는 --erode px 깎는다 (대리 윤곽과 그림 윤곽은 원래 조금 어긋난다).
한계: 연결 성분 = 개체가 아니다 (겹친 나무는 한 성분). 채점 모델이 마른 덤불을 earth/grass 로 볼 수 있다 — 식생률로 따로 본다.

실행 (윈도, ComfyUI 내장 파이썬 또는 transformers 가 있는 환경):
  python 코드/종_일치율.py --tag T0=_cum15:unity/out_T0 --tag T2=t2_kindseg:unity/out --views sides --range 4 6
    --tag 이름=<unity/out/kf 아래 결과 폴더>[:<그 세계의 렌더 폴더 — _kind.png 가 있는 곳, 기본 unity/out>]
    세계를 다시 지으면 unity/out 이 덮이므로 T0 렌더는 따로 복사해 둔다 (T0 도 12/01 빌더로 다시 렌더해야 _kind.png 가 있다).
"""
import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SCORE_MODEL = "nvidia/segformer-b5-finetuned-ade-640-640"
# 12/02: 종 목록·색·라벨 단어는 식생_클래스.json 에서 (측정·대리 세계와 같은 표)
_v = importlib.util.spec_from_file_location("veg", Path(__file__).resolve().parent / "식생_클래스.py")
veg = importlib.util.module_from_spec(_v)
_v.loader.exec_module(veg)
KINDS = tuple(veg.ADE_NAMES)
KIND_RGB = {k: tuple(v) for k, v in veg.ADE_RGB.items()}
LABEL_WORDS = veg.ADE_WORDS


def kind_map(png):
    """종 분할 그림 → 화소마다 0 = 나무 아님, 1.. = KINDS 순번."""
    seg = np.asarray(Image.open(png).convert("RGB")).astype(np.int16)
    out = np.zeros(seg.shape[:2], np.int8)
    for i, k in enumerate(KINDS, 1):
        out[np.abs(seg - np.array(KIND_RGB[k])).sum(-1) == 0] = i
    for name, rgb in veg.variant_palette().items():   # 12/02 출처 세계 모드: '<ade>@<세계>' 색 → 그 클래스
        out[np.abs(seg - np.array(rgb)).sum(-1) == 0] = KINDS.index(veg.ade_of(name)) + 1
    return out


def label_lut(id2label):
    lut = np.zeros(max(int(i) for i in id2label) + 1, np.int8)
    for i, name in id2label.items():
        syn = {s.strip().lower() for s in re.split(r"[,;]", name)}
        for j, k in enumerate(KINDS, 1):
            if syn & LABEL_WORDS[k]:
                lut[int(i)] = j
    return lut


def score_view(kind, pred, erode, min_area, purity):
    """kind, pred: 같은 크기 int 배열 (0 = 비식생, 1.. = KINDS). 클래스별 화소 집계와 성분 판정을 돌려준다."""
    res = {}
    for j, k in enumerate(KINDS, 1):
        m = kind == j
        if erode:
            m = ndimage.binary_erosion(m, iterations=erode)
        n = int(m.sum())
        veg = int((pred[m] > 0).sum())
        hit = int((pred[m] == j).sum())
        lab, nc = ndimage.label(m)
        hyb = wrong = comps = 0
        for c in range(1, nc + 1):
            cm = lab == c
            if cm.sum() < min_area:
                continue
            comps += 1
            p = pred[cm]
            cnt = np.bincount(p[p > 0], minlength=len(KINDS) + 1)[1:]
            if cnt.sum() < 0.5 * cm.sum():
                continue                             # 식생으로 거의 안 그렸다 — 식생률에서 본다
            share = cnt / cnt.sum()
            if share.max() < purity:
                hyb += 1
            elif share.argmax() + 1 != j:
                wrong += 1
        res[k] = {"px": n, "veg": veg, "hit": hit, "comps": comps, "hybrid": hyb, "wrong": wrong}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", action="append", required=True, help="이름=결과폴더[:렌더폴더]")
    ap.add_argument("--renders", default="unity/out")
    ap.add_argument("--spec", default="unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json")
    ap.add_argument("--views", choices=["sides", "fronts", "all"], default="sides")
    ap.add_argument("--range", type=int, nargs=2, default=None, metavar=("K0", "K1"), help="웨이포인트 K0~K1 자리만")
    ap.add_argument("--model", default=SCORE_MODEL)
    ap.add_argument("--erode", type=int, default=2)
    ap.add_argument("--min-area", type=int, default=400)
    ap.add_argument("--purity", type=float, default=0.7)
    ap.add_argument("--out", default="결과/v3/종_일치율")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(a.model)
    model = AutoModelForSemanticSegmentation.from_pretrained(a.model).to(dev).eval()
    lut = label_lut(model.config.id2label)

    @torch.no_grad()
    def segment(img):
        x = proc(images=img, return_tensors="pt").to(dev)
        out = model(**x)
        return lut[proc.post_process_semantic_segmentation(out, target_sizes=[img.size[::-1]])[0].cpu().numpy()]

    spec = json.load(open(a.spec, encoding="utf-8"))
    cams = [dict(c, name=f"wp{c['k']:02d}", k0=c["k"]) for c in spec["cameras"]] + spec.get("substeps", [])
    views = {"fronts": cams, "sides": spec.get("sides", []), "all": cams + spec.get("sides", [])}[a.views]
    if a.range:
        views = [v for v in views if a.range[0] <= v["k0"] <= a.range[1]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, summary = [], {}
    for t in a.tag:
        name, rest = t.split("=", 1)
        kdir, _, rdir = rest.partition(":")
        rdir = Path(rdir or a.renders)
        gdir = Path(a.renders) / "kf" / kdir
        tot = {k: {"px": 0, "veg": 0, "hit": 0, "comps": 0, "hybrid": 0, "wrong": 0} for k in KINDS}
        nv = 0
        for v in views:
            n = v["name"]
            gp, kp = gdir / f"{n}.png", rdir / f"{n}_kind.png"
            if not gp.exists() or not kp.exists():
                continue
            kind = kind_map(kp)
            img = Image.open(gp).convert("RGB").resize(kind.shape[::-1], Image.LANCZOS)
            res = score_view(kind, segment(img), a.erode, a.min_area, a.purity)
            nv += 1
            for k, r in res.items():
                rows.append({"tag": name, "view": n, "w": v.get("w_mean"), "kind": k, **r})
                for key in r:
                    tot[k][key] += r[key]
        summary[name] = {"views": nv, "by_kind": tot}
        print(f"\n== {name} ({kdir}, 렌더 {rdir}) 뷰 {nv}장")
        if nv == 0:
            print("  채점할 뷰가 없다 — 결과 폴더·_kind.png 를 확인")
        for k, r in tot.items():
            if r["px"] == 0:
                continue
            print(f"  {k:5s} 화소 {r['px']:8d}  식생률 {r['veg'] / r['px']:.2f}  종 일치 {r['hit'] / max(r['veg'], 1):.2f}"
                  f"  성분 {r['comps']:3d} (혼종 {r['hybrid']}, 오종 {r['wrong']})")
    with open(out / "views.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["tag", "view", "w", "kind", "px", "veg", "hit", "comps", "hybrid", "wrong"])
        w.writeheader()
        w.writerows(rows)
    json.dump({"args": vars(a), "summary": summary}, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→", out)


if __name__ == "__main__":
    main()
