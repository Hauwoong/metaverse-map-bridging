#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 12/02 리뷰 문제 2 '지표 먼저' — 정답 없이 합동 3DGS 의 길 밖 floater 를 잰다 (계획 실행 순서 4 의 첫 몫).

두 지표 (둘 다 대리 세계 = 설계를 기준으로, 정답 그림이 필요 없다)
  1. 오프셋 시점 지면 깊이 — 정면 카메라를 길에서 옆으로 y = 0, ±1, ±2 m 밀어(같은 yaw) gsplat 으로 깊이를 렌더하고,
     대리 지형 높이 격자를 광선 추적한 지면 깊이와 비교한다. 개체(나무·건물)에 가릴 수 있는 광선은 개체 외곽 원으로
     보수적으로 뺀다 → 남는 화소 = '여기는 지면이 보여야 한다'.
       깊이 오차   median |log(z_3DGS / z_대리)|
       앞막힘 비율  z_3DGS < 0.7 · z_대리 인 화소 몫 — 지면 앞에 무언가 떠 있다 (floater, 내려온 하늘)
  2. 통로 빈 공간 위반 — 불투명 가우시안(σ(o) > 0.5) 중 걷는 통로 부피(0 ≤ x ≤ L, |y| ≤ --corridor, 지형 위
     0.4–2.5 m) 안에 있고 어떤 개체 외곽 원(+0.3 m)에도 들지 않는 것의 수와, 같은 기둥(높이 무관) 안 불투명 가우시안
     대비 몫.

좌표: 합동 학습 PLY 는 정규화 = scale · 사양 (orientation·center none, dataparser transform = 단위 행렬 — 확인함).
출력: 결과/v3/지표/<태그>.json, 결과/v3/지표/<태그>_views.jpg (오프셋 렌더 대조)
실행 (WSL gs):
  source 코드/환경.sh && python 코드/v3_지표.py --tag run2 --ply ~/data/ply_v3/G_v3_M_run2/splat.ply \\
      --dp ~/data/runs_v3/G_v3_M/splatfacto/run2/dataparser_transforms.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SH_C0 = 0.28209479177387814


def load_ply(path, dp):
    s = importlib.util.spec_from_file_location("crop", HERE / "스플랫_자르기.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    _, props, data = m.read_ply(Path(path).expanduser())
    col = lambda *ks: data[:, [props.index(k) for k in ks]].astype(np.float32)
    T = np.array(dp["transform"], np.float64)
    assert np.allclose(T[:3, :3], np.eye(3)) and np.allclose(T[:3, 3], 0), "회전·이동이 있는 dataparser 는 아직 안 다룬다"
    sc = float(dp["scale"])
    return {"means": col("x", "y", "z") / sc, "scales": np.exp(col("scale_0", "scale_1", "scale_2")) / sc,
            "quats": col("rot_0", "rot_1", "rot_2", "rot_3"), "opac": 1 / (1 + np.exp(-col("opacity")[:, 0])),
            "rgb": np.clip(0.5 + SH_C0 * col("f_dc_0", "f_dc_1", "f_dc_2"), 0, 1)}


def objects(spec):
    """개체마다 (x, y, 외곽 반지름)."""
    out = []
    for t in spec["trees"]:
        r = 0.5
        for p in t.get("parts", []):
            r = max(r, np.hypot(p["cx"] - t["x"], p["cy"] - t["y"]) + 0.5 * max(p["sx"], p["sy"], p["sz"]))
        out.append((t["x"], t["y"], r))
    return np.array(out)


def terrain(spec, sd):
    T = spec["terrain"]
    Z = np.fromfile(sd / T["heights_file"], "<f4").reshape(T["ny"], T["nx"]).astype(np.float64)
    return Z, T["x0"], T["y0"], T["dx"]


def zt_at(Zg, x, y):
    from scipy import ndimage
    Z, x0, y0, dx = Zg
    return ndimage.map_coordinates(Z, [np.clip((y - y0) / dx, 0, Z.shape[0] - 1), np.clip((x - x0) / dx, 0, Z.shape[1] - 1)], order=1)


def ground_hit(C, D, Zg, tmax=40.0, step=0.1):
    """광선 C + t·D 가 지형 아래로 처음 들어가는 t (없으면 0). 거친 걸음 뒤 이분 다듬기."""
    n = len(D)
    t_hit = np.zeros(n)
    alive = np.ones(n, bool)
    prev = np.full(n, 0.2)
    for t in np.arange(0.2 + step, tmax, step):
        idx = np.where(alive)[0]
        if not len(idx):
            break
        P = C + D[idx] * t
        below = P[:, 2] <= zt_at(Zg, P[:, 0], P[:, 1])
        hit = idx[below]
        lo, hi = prev[hit], np.full(len(hit), t)
        for _ in range(8):
            mid = (lo + hi) / 2
            Pm = C + D[hit] * mid[:, None]
            b = Pm[:, 2] <= zt_at(Zg, Pm[:, 0], Pm[:, 1])
            hi = np.where(b, mid, hi)
            lo = np.where(b, lo, mid)
        t_hit[hit] = hi
        alive[hit] = False
        prev[idx] = t
    return t_hit


def render(g, C, yaw, W, H, f, dev):
    import gsplat
    import torch
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    fwd, left = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    Rcw = np.stack([-left, np.array([0, 0, -1.0]), fwd], 1)          # OpenCV 카메라 축 (오른쪽, 아래, 앞) → 세계
    vm = np.eye(4)
    vm[:3, :3] = Rcw.T
    vm[:3, 3] = -Rcw.T @ C
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
    q = g["_q"]
    img, alpha, _ = gsplat.rasterization(g["_m"], q, g["_s"], g["_o"], g["_c"], T(vm)[None], T(K)[None], W, H,
                                         near_plane=0.05, far_plane=1000.0, render_mode="RGB+ED")
    rgb = img[0, ..., :3].clamp(0, 1).cpu().numpy()
    z = img[0, ..., 3].cpu().numpy()
    return rgb, z, alpha[0, ..., 0].cpu().numpy(), fwd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dp", required=True, help="dataparser_transforms.json")
    ap.add_argument("--spec", default=str(ROOT / "unity/ProxyWorld/Assets/StreamingAssets/proxy_world.json"))
    ap.add_argument("--offsets", type=float, nargs="+", default=[0.0, 1.0, -1.0, 2.0, -2.0])
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--corridor", type=float, default=2.5)
    ap.add_argument("--show", nargs="+", default=["wp02", "wp05", "wp07"])
    a = ap.parse_args()
    import torch
    dev = "cuda"
    spec = json.load(open(a.spec, encoding="utf-8"))
    sd = Path(a.spec).parent
    Zg = terrain(spec, sd)
    L = float(spec["terrain"]["path_x1"])
    obj = objects(spec)
    g = load_ply(a.ply, json.load(open(Path(a.dp).expanduser())))
    g["_m"] = torch.as_tensor(g["means"], device=dev)
    q = torch.as_tensor(g["quats"], device=dev)
    g["_q"] = q / q.norm(dim=-1, keepdim=True)
    g["_s"] = torch.as_tensor(g["scales"], device=dev)
    g["_o"] = torch.as_tensor(g["opac"], device=dev)
    g["_c"] = torch.as_tensor(g["rgb"], device=dev)
    print(f"가우시안 {len(g['means'])}", flush=True)

    # ── 지표 2: 통로 빈 공간 위반 ──
    P = g["means"].astype(np.float64)
    zt = zt_at(Zg, P[:, 0], P[:, 1])
    col = (P[:, 0] >= 0) & (P[:, 0] <= L) & (np.abs(P[:, 1]) <= a.corridor) & (g["opac"] > 0.5)
    free = col & (P[:, 2] - zt > 0.4) & (P[:, 2] - zt < 2.5)
    idx = np.where(free)[0]
    inobj = np.zeros(len(idx), bool)
    for ox, oy, r in obj:
        inobj |= np.hypot(P[idx, 0] - ox, P[idx, 1] - oy) < r + 0.3
    viol = idx[~inobj]
    xb = np.arange(0, L + 1e-6, 10.0)
    hist = np.histogram(P[viol, 0], bins=xb)[0].tolist()
    m2 = {"corridor_opaque": int(col.sum()), "violations": int(len(viol)), "ratio": float(len(viol) / max(col.sum(), 1)),
          "violations_per_10m": dict(zip([f"{int(x)}-{int(x + 10)}" for x in xb[:-1]], hist))}
    print("통로 빈 공간 위반:", m2, flush=True)

    # ── 지표 1: 오프셋 시점 지면 깊이 ──
    W = a.width
    H = W * 9 // 16
    f = (H / 2) / np.tan(np.radians(spec["intrinsics"]["vfov_deg"] / 2))
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    cams = sorted(spec["cameras"], key=lambda c: c["k"])
    views = [dict(c, name=f"wp{c['k']:02d}") for c in cams] + list(spec.get("substeps", []))
    rows, shots = [], {}
    for v in views:
        for off in a.offsets:
            C = np.array([v["x"], v["y"] + off, 0.0])
            C[2] = zt_at(Zg, C[:1], C[1:2])[0] + 1.6
            yaw = v.get("yaw_deg", 0.0)
            rgb, z, acc, fwd = render(g, C, yaw, W, H, f, dev)
            c_, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            left = np.array([-s_, c_, 0.0])
            D = fwd[None, None] * 1.0 + left[None, None] * (-(uu - W / 2) / f)[..., None] + np.array([0, 0, 1.0]) * (-(vv - H / 2) / f)[..., None]
            Dn = D / np.linalg.norm(D, axis=-1, keepdims=True)
            sel = (vv > H / 2 + 2).ravel()                                    # 지평선 아래만 지면 후보
            t = np.zeros(H * W)
            t[sel] = ground_hit(C, Dn.reshape(-1, 3)[sel], Zg)
            t = t.reshape(H, W)
            ok = t > 0
            Pg = C + Dn * t[..., None]
            # 개체에 가릴 수 있는 광선 빼기: 카메라 → 지면점 선분(xy)이 개체 외곽 원을 지나면
            near = (np.abs(obj[:, 0] - C[0]) < 45) & (np.abs(obj[:, 1] - C[1]) < 45)
            seg_a, seg_b = C[:2], Pg[ok][:, :2]
            occ = np.zeros(len(seg_b), bool)
            ab = seg_b - seg_a
            l2 = np.maximum((ab ** 2).sum(-1), 1e-9)
            for ox, oy, r in obj[near]:
                tt = np.clip(((np.array([ox, oy]) - seg_a) * ab).sum(-1) / l2, 0, 1)
                d_ = np.hypot(seg_a[0] + tt * ab[:, 0] - ox, seg_a[1] + tt * ab[:, 1] - oy)
                occ |= d_ < r
            ok[ok] = ~occ
            zp = t * (Dn @ fwd)                                                 # 대리 z 깊이
            good = ok & (z > 0)
            if good.sum() < 200:
                continue
            lr = np.abs(np.log(np.maximum(z[good], 1e-3) / zp[good]))
            rows.append({"view": v["name"], "x": v["x"], "offset": off, "px": int(good.sum()),
                         "depth_err": float(np.median(lr)), "front_block": float((z[good] < 0.7 * zp[good]).mean()),
                         "empty": float((acc[ok] < 0.5).mean())})
            if v["name"] in a.show:
                shots[(v["name"], off)] = (rgb, z, good, zp)
        print(v["name"], " ".join(f"{r['offset']:+.0f}:{r['depth_err']:.2f}/{r['front_block']:.0%}" for r in rows if r["view"] == v["name"]), flush=True)

    summ = {}
    for off in a.offsets:
        for zn, lo, hi in (("A 숲 x<30", -1, 30), ("전이 30–50", 30, 50), ("B 해변 x≥50", 50, 1e9)):
            r_ = [r for r in rows if r["offset"] == off and lo <= r["x"] < hi]
            if r_:
                wts = np.array([r["px"] for r in r_], float)                    # 지면 화소 수로 가중 (화소 적은 뷰가 흔들지 않게)
                summ[f"{off:+.0f} m | {zn}"] = {"n": len(r_), "px": int(wts.sum()),
                                               "depth_err": float(np.average([r["depth_err"] for r in r_], weights=wts)),
                                               "front_block": float(np.average([r["front_block"] for r in r_], weights=wts))}
    print("\n오프셋 | 구간           깊이 오차  앞막힘")
    for k, s_ in summ.items():
        print(f"  {k:24s} {s_['depth_err']:.3f}   {s_['front_block']:.1%}")
    out = ROOT / "결과/v3/지표"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"tag": a.tag, "ply": a.ply, "corridor": m2, "offset_summary": summ, "views": rows},
              open(out / f"{a.tag}.json", "w"), ensure_ascii=False, indent=1)
    # 그림: 보여 줄 뷰 × 오프셋 — RGB(SH DC) 위에 앞막힘 화소를 빨강으로
    offs = a.offsets
    tw, th = 384, 216
    sheet = Image.new("RGB", (tw * len(offs), th * len(a.show)), "white")
    for i, n in enumerate(a.show):
        for j, off in enumerate(offs):
            if (n, off) not in shots:
                continue
            rgb, z, good, zp = shots[(n, off)]
            im = (rgb * 255).astype(np.uint8)
            fb = good & (z < 0.7 * zp)
            im[fb] = (0.5 * im[fb] + [127, 0, 0]).astype(np.uint8)
            t_ = Image.fromarray(im).resize((tw, th))
            ImageDraw.Draw(t_).text((4, 2), f"{n} y{off:+.0f}m", fill="yellow")
            sheet.paste(t_, (tw * j, th * i))
    sheet.save(out / f"{a.tag}_views.jpg", quality=88)
    print("→", out / f"{a.tag}.json")


if __name__ == "__main__":
    main()
