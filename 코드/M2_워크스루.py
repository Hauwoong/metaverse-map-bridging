#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 M2 — 합동 3DGS 를 Unity 에서 A → 다리 → B 로 걸으며 렌더해 영상으로 (계획 v3.7 12/08).

합동 학습(코드/병합_v3_학습.sh)의 PLY 는 nerfstudio 정규화 좌표 = dataparser transform·scale 을 사양 좌표에 건 것
(축·원점 유지, 크기만). 그 역을 사양 → Unity 와 곱해 GaussianSplatRenderer 에 건다 (SplatOverlay.cs).

경로: 길 중심선 y = 0 과 옆으로 비켜선 --offsets (이탈 내성 — 계획 v3.5: 경로에서 d m 벗어났을 때 깨지는가) 마다
x = --x0 … --x1 을 --step m 간격, 눈높이 = 대리 지형 + 1.6 m, 앞(+x)을 본다.
출력 unity/out/m2/<tag>/: 프레임 PNG, walk_y<오프셋>.mp4, 그리고 오프셋을 위아래로 붙인 walk_stack.mp4.

실행 (윈도, 학습이 끝나고 PLY 를 unity/out/splats/ 로 복사한 뒤):
  python 코드/M2_워크스루.py --tag run1 --ply unity/out/splats/G_v3_M.ply \\
      --dp //wsl.localhost/Ubuntu-24.04/home/hauwoong/data/runs_v3/G_v3_M/splatfacto/run1/dataparser_transforms.json
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UNITY = "C:/Program Files/Unity/Hub/Editor/6000.3.12f1/Editor/Unity.exe"
S2U = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0]], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dp", required=True, help="학습 run 의 dataparser_transforms.json")
    ap.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    ap.add_argument("--x0", type=float, default=-25.0)
    ap.add_argument("--x1", type=float, default=85.0)
    ap.add_argument("--step", type=float, default=0.4)
    ap.add_argument("--offsets", default="0,2", help="길에서 옆으로 비켜선 거리들 (m, 왼쪽 +)")
    ap.add_argument("--eye", type=float, default=1.6)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--unity", default=UNITY)
    ap.add_argument("--sky", action="store_true", help="12/03 신경 하늘: 배경을 A·B 파노라마 (Assets/Sky) 를 w(x) 로 섞은 하늘 상자로")
    ap.add_argument("--field", default=str(ROOT / "결과/v3/필드/대리세계/field.json"))
    ap.add_argument("--sky-comp", default="화풍")
    a = ap.parse_args()

    spec = json.load(open(a.spec, encoding="utf-8"))
    t = spec["terrain"]
    Z = np.fromfile(Path(a.spec).parent / t["heights_file"], "<f4").reshape(t["ny"], t["nx"])

    def zt(x, y):
        return float(Z[int(np.clip(round((y - t["y0"]) / t["dy"]), 0, t["ny"] - 1)), int(np.clip(round((x - t["x0"]) / t["dx"]), 0, t["nx"] - 1))])

    dp = json.load(open(a.dp, encoding="utf-8"))
    T = np.eye(4)
    T[:3, :4] = np.array(dp["transform"])
    T[:3, :] *= float(dp["scale"])                                          # 정규화 = scale · (T · 사양)
    U = np.eye(4)
    U[:3, :3] = S2U
    m = U @ np.linalg.inv(T)                                                # 정규화 → Unity

    out = ROOT / "unity/out/m2" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    offs = [float(v) for v in a.offsets.split(",")]
    xs = np.arange(a.x0, a.x1 + 1e-6, a.step)
    shots = []
    fld = json.load(open(a.field, encoding="utf-8"))
    wsky = lambda x: float(np.interp(x, fld["x_m"], fld["w_comp_center"][a.sky_comp], left=1.0, right=0.0))
    for oy in offs:
        for i, x in enumerate(xs):
            p = np.array([x, oy, zt(x, oy) + a.eye])
            shots.append({"name": f"y{oy:+.0f}_{i:04d}", "pos": (S2U @ p).tolist(), "fwd": (S2U @ np.array([1.0, 0, 0])).tolist(),
                          "up": (S2U @ np.array([0, 0, 1.0])).tolist(), "vfov": spec["intrinsics"]["vfov_deg"],
                          "sky_w": wsky(x)})
    pal = {p_["name"]: (p_["r"], p_["g"], p_["b"]) for p_ in spec["palette"]}
    cfg = {"out_dir": str(out).replace("\\", "/"), "width": spec["intrinsics"]["width"], "height": spec["intrinsics"]["height"],
           "sky": [c / 255 for c in pal["sky"]], "modes": ["splat"], "sky_blend": bool(a.sky),
           "splats": [{"name": "merged", "path": str(Path(a.ply).resolve()).replace("\\", "/"), "m": m.ravel().tolist()}], "shots": shots}
    cp = out / "walk.json"
    json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=1)
    log = ROOT / "unity" / f"walk_{a.tag}.log"
    rc = subprocess.run([a.unity, "-batchmode", "-force-d3d12", "-projectPath", str(ROOT / "unity/ProxyWorld"),
                         "-executeMethod", "SplatOverlay.Render", "-overlayConfig", str(cp), "-quit", "-logFile", str(log)]).returncode
    for line in open(log, encoding="utf-8", errors="replace"):
        if "[SplatOverlay]" in line or "Exception" in line:
            print("  ", line.rstrip())
    if rc != 0:
        raise SystemExit(f"Unity 실패 (코드 {rc}) — {log}")

    vids = []
    for oy in offs:
        v = out / f"walk_y{oy:+.0f}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(a.fps), "-i", str(out / f"y{oy:+.0f}_%04d_splat.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(v)], check=True)
        vids.append(v)
    if len(vids) > 1:
        args = ["ffmpeg", "-y", "-v", "error"]
        for v in vids:
            args += ["-i", str(v)]
        args += ["-filter_complex", f"vstack=inputs={len(vids)}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "walk_stack.mp4")]
        subprocess.run(args, check=True)
    print(f"→ {out}: 오프셋 {offs} × {len(xs)} 프레임, " + ", ".join(v.name for v in vids) + (", walk_stack.mp4" if len(vids) > 1 else ""))


if __name__ == "__main__":
    main()
