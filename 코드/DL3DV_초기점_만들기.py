#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DL3DV 장면에 SfM 초기점(ply)을 붙인다 — splatfacto 가 무작위 초기화로 떨어지지 않게.

🔴 왜 필요한가 (11/29 실측)
   DL3DV 960P 의 transforms.json 에는 ply_file_path 가 없다. 그러면 splatfacto 는
   random_init=False 여도 시드 점이 없어서 **무작위 점 5만 개**로 시작한다. 무늬가 풍부한
   A(숲길)는 그래도 맞았지만, 무늬가 잘고 반복되는 B(마른 평원)는 땅이 지평선만큼 먼
   배경판처럼 학습됐다 — 학습 시점 렌더는 멀쩡해 보여도 깊이가 엉망이라 지면·스케일
   측정이 불가능했고, Unity 에서 걸으면 땅이 깨져 보였을 것이다.

하는 일
  1. DL3DV-ALL-ColmapCache 의 sparse/0 (points3D.bin, images.bin) 을 읽는다.
  2. COLMAP 세계 좌표 → transforms.json 좌표 변환을 **추정하지 않고 검증한다**:
     transforms.json 의 applied_transform(A) 으로 COLMAP 카메라 중심을 옮겨, 같은 이름
     프레임의 transform_matrix 위치와 비교한다. 오차가 크면 멈춘다.
     (앞서 transforms.json 을 손으로 읽다가 축 변환을 빠뜨려 위쪽이 97° 틀렸다.)
  3. 점을 같은 변환으로 옮겨 sparse_pc.ply 로 쓰고, transforms.json 에 ply_file_path 를 넣는다.
     원본은 transforms.json.orig 로 한 번만 백업한다.

실행 (gs 환경):
  python 코드/DL3DV_초기점_만들기.py --scene ~/data/dl3dv/3K/721fecd8... \
      --colmap ~/data/dl3dv/colmap/3K/721fecd8.../colmap/sparse/0
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from nerfstudio.data.utils.colmap_parsing_utils import (qvec2rotmat, read_images_binary,
                                                        read_points3D_binary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="transforms.json 이 있는 장면 디렉터리")
    ap.add_argument("--colmap", required=True, help="sparse/0 디렉터리")
    ap.add_argument("--max-err", type=float, default=1e-3, help="카메라 중심 일치 허용 오차 (장면 크기 대비)")
    ap.add_argument("--max-reproj", type=float, default=2.0, help="이보다 재투영 오차가 큰 점은 버린다 (px)")
    a = ap.parse_args()
    scene, cm = Path(a.scene).expanduser(), Path(a.colmap).expanduser()

    tf_path = scene / "transforms.json"
    orig = scene / "transforms.json.orig"
    if not orig.exists():
        shutil.copy(tf_path, orig)
    tf = json.load(open(orig))
    A = np.eye(4)
    if "applied_transform" in tf:
        A[:3, :4] = np.array(tf["applied_transform"])
    print("applied_transform:\n", A[:3].round(4))

    ims = read_images_binary(cm / "images.bin")
    by_name = {Path(im.name).name: im for im in ims.values()}
    errs, scale_ref = [], []
    for f in tf["frames"]:
        n = Path(f["file_path"]).name
        if n not in by_name:
            continue
        im = by_name[n]
        R = qvec2rotmat(im.qvec)
        C = -R.T @ im.tvec                                          # COLMAP 카메라 중심 (세계)
        C_t = (A @ np.append(C, 1.0))[:3]
        T = np.array(f["transform_matrix"])[:3, 3]
        errs.append(np.linalg.norm(C_t - T))
        scale_ref.append(T)
    errs = np.array(errs)
    extent = float(np.ptp(np.array(scale_ref), axis=0).max())
    rel = errs.max() / max(extent, 1e-9)
    print(f"카메라 중심 일치: {len(errs)}대, 최대 오차 {errs.max():.2e} (장면 크기 {extent:.2f} 대비 {rel:.1e})")
    if rel > a.max_err:
        raise SystemExit("🔴 COLMAP → transforms 변환이 맞지 않는다. 멈춘다.")

    pts = read_points3D_binary(cm / "points3D.bin")
    xyz = np.array([p.xyz for p in pts.values()])
    rgb = np.array([p.rgb for p in pts.values()], dtype=np.uint8)
    err = np.array([p.error for p in pts.values()])
    keep = err < a.max_reproj
    xyz = (np.c_[xyz[keep], np.ones(keep.sum())] @ A.T)[:, :3]
    rgb = rgb[keep]
    print(f"점 {len(err)}개 중 재투영 < {a.max_reproj}px {keep.sum()}개 사용")

    ply = scene / "sparse_pc.ply"
    with open(ply, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz.T
        rec["r"], rec["g"], rec["b"] = rgb.T
        fh.write(rec.tobytes())
    tf["ply_file_path"] = "sparse_pc.ply"
    json.dump(tf, open(tf_path, "w"), indent=2)
    print("→", ply, "/ transforms.json 에 ply_file_path 추가 (원본은 transforms.json.orig)")


if __name__ == "__main__":
    main()
