#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DL3DV 포즈를 고정한 채 COLMAP 으로 점만 다시 삼각측량한다 (960x540 축소본, 더 촘촘한 SIFT).

🔴 왜 (11/29): DL3DV 가 B(마른 평원)에 남긴 COLMAP 점은 603개(재투영 2px 이하 371개)뿐이다.
   307장 중 212장만 등록된 것도 같은 원인 — 무늬가 잘고 반복되는 땅에서 매칭이 무너졌다.
   점 371개로는 넓은 평원의 지면을 초기화할 수 없다. 포즈는 DL3DV 것을 그대로 쓰고
   (포즈 추정이 아니라 점만 만드는 일이다), 특징점을 더 많이·더 약한 문턱으로 뽑아
   전수 매칭 후 point_triangulator 로 점만 만든다.

순서
  1. 작업 폴더에 등록된(포즈 있는) 프레임만 images_4 에서 링크한다.
  2. feature_extractor: OPENCV 한 카메라, DL3DV 4K 내부 파라미터를 960x540 로 1/4 축소해 고정.
     SIFT max_num_features·peak_threshold 를 인자로 받는다.
  3. exhaustive_matcher (guided matching).
  4. 입력 모델(txt): DL3DV 포즈 + 데이터베이스의 image_id(이름으로 맞춤), 점 없음.
  5. point_triangulator (refine_intrinsics 0, 포즈 고정).
  6. 결과를 bin 으로 남긴다 → `DL3DV_초기점_만들기.py --colmap <out>/sparse` 로 ply 를 만든다.

실행 (gs 환경 — sqlite3·nerfstudio colmap 파서를 쓴다, COLMAP 은 colmap 환경 바이너리):
  python 코드/고정포즈_삼각측량.py --scene ~/data/dl3dv/3K/721fecd8... \
      --colmap ~/data/dl3dv/colmap/3K/721fecd8.../colmap/sparse/0 --work ~/data/v3_tri/B
"""
import argparse
import os
import sqlite3
import subprocess
import time
from pathlib import Path

from nerfstudio.data.utils.colmap_parsing_utils import read_cameras_binary, read_images_binary

COLMAP = os.path.expanduser("~/miniconda3/envs/colmap/bin/colmap")


def run(args, log):
    t = time.time()
    print("$ colmap", args[0], flush=True)
    with open(log, "a") as fh:
        r = subprocess.run([COLMAP] + args, stdout=fh, stderr=subprocess.STDOUT)
    print(f"  종료 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    if r.returncode:
        raise SystemExit(f"colmap {args[0]} 실패 — {log} 참고")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--colmap", required=True, help="DL3DV sparse/0")
    ap.add_argument("--work", required=True)
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--max-features", type=int, default=16384)
    ap.add_argument("--peak", type=float, default=0.004)
    a = ap.parse_args()
    scene, cm, work = (Path(p).expanduser() for p in (a.scene, a.colmap, a.work))
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    log = work / "colmap.log"

    cam = list(read_cameras_binary(cm / "cameras.bin").values())
    assert len(cam) == 1 and cam[0].model == "OPENCV", cam
    cam = cam[0]
    src = scene / a.images
    w = next(src.iterdir())
    from PIL import Image
    W, H = Image.open(w).size
    sx, sy = W / cam.width, H / cam.height
    fx, fy, cx, cy, *dist = cam.params
    params = [fx * sx, fy * sy, cx * sx, cy * sy, *dist]
    print(f"카메라 {cam.width}x{cam.height} → {W}x{H}, 내부 파라미터 축소 ×{sx:.3f}")

    ims = read_images_binary(cm / "images.bin")
    names = sorted(Path(im.name).name for im in ims.values())
    for n in names:
        d = img_dir / n
        if not d.exists():
            d.symlink_to(src / n)
    print(f"등록 프레임 {len(names)}장 링크")

    db = work / "database.db"
    if db.exists():
        db.unlink()
    run(["feature_extractor", "--database_path", str(db), "--image_path", str(img_dir),
         "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "OPENCV",
         "--ImageReader.camera_params", ",".join(f"{p:.10g}" for p in params),
         "--FeatureExtraction.use_gpu", "1",
         "--SiftExtraction.max_num_features", str(a.max_features),
         "--SiftExtraction.peak_threshold", str(a.peak)], log)
    run(["exhaustive_matcher", "--database_path", str(db),
         "--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"], log)

    con = sqlite3.connect(db)
    ids = {n: i for i, n in con.execute("SELECT image_id, name FROM images")}
    cam_id = con.execute("SELECT camera_id FROM cameras").fetchone()[0]
    nkp = con.execute("SELECT SUM(rows) FROM keypoints").fetchone()[0]
    nm = con.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
    con.close()
    print(f"특징점 {nkp}개 (장당 {nkp / len(ids):.0f}), 검증된 매칭 쌍 {nm}")

    inp = work / "input"
    inp.mkdir(exist_ok=True)
    (inp / "cameras.txt").write_text(f"{cam_id} OPENCV {W} {H} " + " ".join(f"{p:.10g}" for p in params) + "\n")
    with open(inp / "images.txt", "w") as fh:
        for im in ims.values():
            n = Path(im.name).name
            q, t = im.qvec, im.tvec
            fh.write(f"{ids[n]} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {cam_id} {n}\n\n")
    (inp / "points3D.txt").write_text("")

    out = work / "sparse"
    out.mkdir(exist_ok=True)
    run(["point_triangulator", "--database_path", str(db), "--image_path", str(img_dir),
         "--input_path", str(inp), "--output_path", str(out), "--refine_intrinsics", "0"], log)
    run(["model_analyzer", "--path", str(out)], log)
    print(open(log).read().split("model_analyzer")[-1][-800:])
    print("→", out)


if __name__ == "__main__":
    main()
