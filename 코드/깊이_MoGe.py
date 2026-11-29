#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""이미지마다 MoGe-2 깊이(z, m)와 유효 마스크(하늘·무한원 = False)를 <이미지>.moge.npz 로 쓴다.

키프레임_연쇄.py 가 생성된 키프레임을 '그림 자체의 깊이' 로 옮기려고 한 장씩 부른다 (WSL ~/venv/moge).
알고 있는 수평 화각을 넣어 준다 — 대리 세계 카메라는 수직 50°, 16:9 → 수평 ≈79.3°.

  ~/venv/moge/bin/python 코드/깊이_MoGe.py --fov-x 79.3 a.png b.png
"""
import argparse
import sys

import numpy as np
import torch
from PIL import Image

MODEL = "Ruicheng/moge-2-vitl-normal"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*")
    ap.add_argument("--serve", action="store_true", help="표준 입력으로 경로를 한 줄씩 받아 처리하고 'ok' 를 낸다 (모델을 한 번만 올린다)")
    ap.add_argument("--fov-x", type=float, required=True)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    from moge.model.v2 import MoGeModel
    net = MoGeModel.from_pretrained(a.model).cuda().eval()
    def one(p):
        img = Image.open(p).convert("RGB")
        t = torch.tensor(np.asarray(img) / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
        with torch.no_grad():
            o = net.infer(t, fov_x=a.fov_x)
        dep = o["depth"].cpu().numpy().astype(np.float32)
        msk = o["mask"].cpu().numpy().astype(bool)
        dep[~msk | ~np.isfinite(dep)] = 0
        np.savez_compressed(p + ".moge.npz", depth=dep, mask=msk)
        print(f"{p}: 유효 {msk.mean():.0%}, 깊이 중앙 {np.median(dep[msk]):.1f} m", file=sys.stderr)

    for p in a.images:
        one(p)
    if a.serve:
        print("ready", flush=True)
        for line in sys.stdin:
            p = line.strip()
            if p:
                one(p)
                print("ok", flush=True)


if __name__ == "__main__":
    main()
