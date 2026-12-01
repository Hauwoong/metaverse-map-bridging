#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""3DGS PLY 를 이음새에서 자른다 — 대리 세계 좌표(장면_정렬.py)로 옮긴 위치가 이음새 뒤인 가우시안만 남긴다.

왜 (12/02): A 영상은 같은 길을 갔다 돌아온 것이라 A 3DGS 가 출구(wp00, x = 0) 앞 x ≈ 43 m 까지 실사로 덮는다.
그 앞은 생성 다리 구간이므로 병합·시연에서는 A 를 x ≤ 0 (B 는 x ≥ 마지막 웨이포인트) 만 쓴다.
PLY 자체는 정규화 좌표 그대로 두고 (Unity 가 norm → Unity 변환을 GameObject 에 건다) 행만 고른다.

nerfstudio ns-export gaussian-splat 의 PLY (binary_little_endian, vertex 속성 전부 float) 만 읽는다.

실행 (어디서나 — numpy 만):
  python 코드/스플랫_자르기.py --ply ~/data/ply_v3/G_A/splat.ply --scene A --x-max 0 --out unity/out/splats/A_crop.ply
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def read_ply(path):
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline().decode("ascii").rstrip("\n")
            header.append(line)
            if line == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise SystemExit(f"{path}: binary_little_endian PLY 만 읽는다")
        n = next(int(h.split()[-1]) for h in header if h.startswith("element vertex"))
        props = [h.split()[-1] for h in header if h.startswith("property")]
        if any(h.split()[1] != "float" for h in header if h.startswith("property")):
            raise SystemExit(f"{path}: float 아닌 속성이 있다")
        data = np.frombuffer(fh.read(n * 4 * len(props)), "<f4").reshape(n, len(props))
    return header, props, data


def write_ply(path, header, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = [f"element vertex {len(data)}" if h.startswith("element vertex") else h for h in header]
    with open(path, "wb") as fh:
        fh.write(("\n".join(out) + "\n").encode("ascii"))
        fh.write(np.ascontiguousarray(data, "<f4").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--scene", required=True, choices=["A", "B"])
    ap.add_argument("--align", default=str(ROOT / "결과/v3/대리세계/정렬.json"))
    ap.add_argument("--x-min", type=float, default=None, help="사양 x 가 이보다 작은 가우시안은 버린다")
    ap.add_argument("--x-max", type=float, default=None, help="사양 x 가 이보다 큰 가우시안은 버린다")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    M = np.array(json.load(open(a.align, encoding="utf-8"))["scenes"][a.scene]["norm_to_spec"])
    header, props, data = read_ply(Path(a.ply).expanduser())
    xyz = data[:, [props.index(k) for k in ("x", "y", "z")]].astype(np.float64)
    X = xyz @ M[:3, :3].T + M[:3, 3]
    keep = np.ones(len(X), bool)
    if a.x_min is not None:
        keep &= X[:, 0] >= a.x_min
    if a.x_max is not None:
        keep &= X[:, 0] <= a.x_max
    write_ply(Path(a.out), header, data[keep])
    q = np.percentile(X[:, 0], [1, 50, 99])
    print(f"{a.scene}: {keep.sum()}/{len(X)} 남김 ({keep.mean():.0%}), 사양 x 1·50·99% = {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f} m → {a.out}")


if __name__ == "__main__":
    main()
