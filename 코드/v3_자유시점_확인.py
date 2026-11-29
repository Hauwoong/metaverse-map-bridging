#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 — 학습한 3DGS 가 궤적 '밖' 에서도 멀쩡한지 눈으로 확인한다 (일정 11/30 기준).

학습 궤적 위 몇 지점에서 카메라를 비틀어 렌더하고 한 장의 격자로 모은다.
  열: 원본 사진 | 원래 시점 렌더 | 왼쪽 30° | 오른쪽 30° | 옆으로 이동 | 위로 이동
  행: 궤적 위 지점 (--points 개, 균등)

이동 거리는 장면 스케일을 모르므로(DL3DV 포즈는 미터가 아니다) **궤적 길이의 비율**로
준다 (--shift, 기본 0.1 = 궤적 전체 길이의 10%). 회전은 카메라 자신의 위쪽 축 기준.
v3 에서 다리를 만들 때 카메라는 A·B 궤적에서 벗어나므로, 여기서 무너지면 경계
키프레임의 깊이·img2img 초기값을 3DGS 렌더에서 가져오는 설계(v3.3 ④)가 흔들린다.

원래 시점 렌더는 원본과의 PSNR 도 함께 적는다 (학습 시점이라 높게 나오는 게 정상 —
낮으면 학습 자체가 잘못된 것).

실행 (gs 환경):
  source 코드/환경.sh
  python 코드/v3_자유시점_확인.py --run ~/data/runs_v3/G_A/splatfacto/run1 --out 결과/v3/자유시점_A.jpg
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def rot_about(axis, deg):
    a = np.deg2rad(deg)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="splatfacto run 디렉터리 (config.yml 이 있는 곳)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", type=int, default=4)
    ap.add_argument("--yaw", type=float, default=30.0)
    ap.add_argument("--shift", type=float, default=0.02, help="궤적 길이 대비 이동 비율 (0.1 은 너무 커서 덤불·비탈 속으로 들어갔다)")
    a = ap.parse_args()

    from nerfstudio.utils.eval_utils import eval_setup
    # 🔴 eval_setup 은 Path 를 요구한다
    _, pipeline, _, _ = eval_setup(Path(a.run).expanduser() / "config.yml", test_mode="inference")
    model = pipeline.model.eval()
    dev = next(model.parameters()).device
    ds = pipeline.datamanager.train_dataset
    cams = ds.cameras
    c2w_all = cams.camera_to_worlds.cpu().numpy()          # (N,3,4), nerfstudio 정규화 좌표
    pos = c2w_all[:, :, 3]
    traj_len = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
    d = a.shift * traj_len
    step = float(np.median(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
    print(f"학습 카메라 {len(pos)}대, 궤적 길이 {traj_len:.3f} (정규화 단위), 이동 {d:.3f} ≈ 걸음 {d / step:.1f} 프레임분")

    idx = np.linspace(0, len(pos) - 1, a.points + 2).round().astype(int)[1:-1]

    # 🔴 test_mode="inference" 에서는 nerfstudio-data 의 --downscale-factor 가 경로·해상도에
    #    적용되지 않는다: image_filenames 가 images/ (DL3DV 에서는 받지 않은 4K 원본)를
    #    가리키고 카메라도 3840x2160 이다. 축소본(images_N/)에서 직접 읽고 카메라를 그 크기로 줄인다.
    def gt_path(i):
        f = Path(ds.image_filenames[int(i)])
        if f.exists():
            return f
        for sub in ("images_4", "images_2", "images_8"):
            g = f.parent.parent / sub / f.name
            if g.exists():
                return g
        raise FileNotFoundError(f)

    gw = Image.open(gt_path(0)).width
    if int(cams.width[0]) != gw:
        cams.rescale_output_resolution(gw / float(cams.width[0]))
    W, H = int(cams.width[0]), int(cams.height[0])
    print(f"렌더 해상도 {W}x{H}")

    # 🔴 원본 사진은 렌즈 왜곡이 그대로고 splatfacto 렌더는 핀홀이다. DL3DV 의 접선 왜곡
    #    p2≈0.009 는 작아 보여도 960px 가장자리에서 ~12px 어긋나, 그대로 비교하면 PSNR 이
    #    17~21 dB 로 나온다 (학습 기록의 평가 PSNR 은 25.7). 원본을 같은 K 로 펴서 비교한다.
    import cv2
    K = np.array([[float(cams.fx[0]), 0, float(cams.cx[0])],
                  [0, float(cams.fy[0]), float(cams.cy[0])], [0, 0, 1]])
    dp = cams.distortion_params[0].cpu().numpy() if cams.distortion_params is not None else np.zeros(6)
    dist = np.array([dp[0], dp[1], dp[4], dp[5], dp[2]])  # nerfstudio [k1,k2,k3,k4,p1,p2] → cv2 [k1,k2,p1,p2,k3]

    def render(i, c2w):
        cam = cams[int(i):int(i) + 1].to(dev)
        cam.camera_to_worlds = torch.tensor(c2w, dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            o = model.get_outputs_for_camera(cam)
        return (np.clip(o["rgb"].cpu().numpy(), 0, 1) * 255).astype(np.uint8)

    cols = ["원본(왜곡 보정)", "원래 시점", f"왼쪽 {a.yaw:.0f}°", f"오른쪽 {a.yaw:.0f}°", f"옆 {a.shift:.0%}", f"위 {a.shift:.0%}"]
    tw, th = W // 2, H // 2
    sheet = Image.new("RGB", (tw * len(cols), th * len(idx) + 40), "white")
    try:
        font = ImageFont.truetype("/mnt/c/Windows/Fonts/malgunbd.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    dr = ImageDraw.Draw(sheet)
    for c, name in enumerate(cols):
        dr.text((c * tw + 8, 8), name, fill="black", font=font)

    for r, i in enumerate(idx):
        c2w = c2w_all[i]
        R, t = c2w[:, :3], c2w[:, 3]
        right, up = R[:, 0], R[:, 1]                         # nerfstudio/OpenGL: x 오른쪽, y 위, -z 앞
        gt = cv2.undistort(np.asarray(Image.open(gt_path(i)).convert("RGB").resize((W, H))), K, dist)
        views = [gt, render(i, c2w)]
        for yaw in (a.yaw, -a.yaw):
            views.append(render(i, np.concatenate([rot_about(up, yaw) @ R, t[:, None]], 1)))
        views.append(render(i, np.concatenate([R, (t + d * right)[:, None]], 1)))
        views.append(render(i, np.concatenate([R, (t + d * up)[:, None]], 1)))
        mse = np.mean((views[1].astype(np.float64) - gt.astype(np.float64)) ** 2)
        psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-9))
        for c, v in enumerate(views):
            sheet.paste(Image.fromarray(v).resize((tw, th)), (c * tw, 40 + r * th))
        dr.text((tw + 8, 40 + r * th + 8), f"PSNR {psnr:.1f}", fill="yellow", font=font)
        print(f"  지점 {i}: 원래 시점 PSNR {psnr:.2f} dB")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=88)
    print("→", a.out)


if __name__ == "__main__":
    main()
