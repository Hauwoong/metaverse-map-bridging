#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ② 스케일 (B 용) — 단안 미터 깊이와 SfM 점 깊이의 비율로 미터 스케일을 잰다.

🔴 왜 (11/29): B(마른 평원)는 카메라 높이 1.6 m 가정에 기대는 방법이 모두 실패했다.
   - 3DGS 발밑 가우시안 9.5 / 3DGS 앞쪽 지면 평면 40.4 m/단위 (4배 어긋남, 3DGS 땅 깊이가 잡티)
   - SfM 점 지면 평면: 땅 가까운 점이 적고 고르지 않아, 범위를 넓히면 기울기 16°,
     카메라 높이 0.35~3.2 m, 걷는 속도 5~18 m/s — 말이 안 된다.
   그래서 '카메라 높이' 가정 대신 **장면 전체 거리**를 쓴다:
     scale = median( 단안 미터 깊이(px) / SfM 점의 카메라 깊이(단위) )
   단안 깊이는 개별 화소로는 부정확해도 수백~수천 점의 비율 중앙값은 안정적이다.
   A 에 먼저 돌려 SfM 지면 평면·3DGS 평면 두 방법이 맞춘 32.0 m/단위가 나오는지 확인한다.

좌표: sparse_pc.ply 와 transforms.json 의 transform_matrix 는 같은 '저장 좌표' 다 (OpenGL c2w).
      정규화 단위로의 환산은 dataparser 의 scale 만 곱하면 된다 (회전·이동은 길이를 안 바꾼다).

실행 (ltx venv — transformers 가 있다):
  ~/venv/ltx/bin/python 코드/스케일_단안깊이.py --run ~/data/runs_v3/G_B/splatfacto/run2 --data ~/data/dl3dv/3K/721fecd8... --out 결과/v3/지면/B/mono_scale.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from PIL import Image

MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"


def read_ply_xyz(path):
    with open(path, "rb") as fh:
        n = None
        while True:
            line = fh.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        rec = np.frombuffer(fh.read(n * 15), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                                      ("r", "u1"), ("g", "u1"), ("b", "u1")])
    return np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True, help="장면 디렉터리 (transforms.json·images_4·sparse_pc.ply)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--dmin", type=float, default=1.0, help="이보다 가까운 단안 깊이(m)는 버린다")
    ap.add_argument("--dmax", type=float, default=40.0, help="이보다 먼 단안 깊이(m)는 버린다 (먼 곳은 단안이 부정확)")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    run = Path(a.run).expanduser()

    # ltx venv 에는 nerfstudio 가 없어 config.yml(파이썬 객체 태그)을 못 읽는다 → --data 로 받는다
    data = Path(a.data).expanduser()
    tf = json.load(open(data / "transforms.json"))
    dp = json.load(open(run / "dataparser_transforms.json"))
    X = read_ply_xyz(data / tf["ply_file_path"])
    Xh = np.c_[X, np.ones(len(X))]

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(a.model)
    net = AutoModelForDepthEstimation.from_pretrained(a.model).cuda().eval().half()

    frames = sorted(tf["frames"], key=lambda f: f["file_path"])[:: a.every]
    ratios, per_frame = [], []
    for f in frames:
        img_path = data / "images_4" / Path(f["file_path"]).name
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        sx = W / tf["w"]
        fx, fy, cx, cy = tf["fl_x"] * sx, tf["fl_y"] * sx, tf["cx"] * sx, tf["cy"] * sx
        c2w = np.array(f["transform_matrix"])
        Xc = (Xh @ np.linalg.inv(c2w).T)[:, :3]                     # OpenGL 카메라: -z 앞
        z = -Xc[:, 2]
        ok = z > 1e-6
        u = fx * Xc[ok, 0] / z[ok] + cx
        v = -fy * Xc[ok, 1] / z[ok] + cy
        zi = z[ok]
        inb = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        u, v, zi = u[inb], v[inb], zi[inb]
        if len(zi) < 20:
            continue
        with torch.no_grad():
            inp = proc(images=img, return_tensors="pt").to("cuda")
            inp = {k: (t.half() if t.is_floating_point() else t) for k, t in inp.items()}
            pred = net(**inp).predicted_depth
            dm = torch.nn.functional.interpolate(pred[:, None].float(), size=(H, W), mode="bilinear")[0, 0].cpu().numpy()
        d = dm[np.round(v).astype(int), np.round(u).astype(int)]
        m = (d > a.dmin) & (d < a.dmax)
        if m.sum() < 20:
            continue
        r = d[m] / zi[m]                                            # m / 저장 단위
        ratios.append(r)
        per_frame.append({"frame": Path(f["file_path"]).name, "n": int(m.sum()), "median": float(np.median(r))})
    r = np.concatenate(ratios)
    pf = np.array([p["median"] for p in per_frame])
    s_saved = float(np.median(r))
    scale = s_saved / float(dp["scale"])                            # m / 정규화 단위
    res = {"run": str(run), "model": a.model, "n_frames": len(per_frame), "n_points": int(len(r)),
           "scale_m_per_unit": scale, "scale_m_per_saved_unit": s_saved,
           "frame_median_spread": {"p10": float(np.percentile(pf, 10) / dp["scale"]),
                                   "p90": float(np.percentile(pf, 90) / dp["scale"])},
           "per_frame": per_frame}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"프레임 {len(per_frame)}장, 점-화소 쌍 {len(r)}개")
    print(f"스케일 {scale:.3f} m/단위 (프레임별 중앙값 10~90%: {res['frame_median_spread']['p10']:.2f}~{res['frame_median_spread']['p90']:.2f})")


if __name__ == "__main__":
    main()
