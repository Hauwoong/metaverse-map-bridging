#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ② 지면·고도·스케일 측정 — 장면의 위쪽, 미터 스케일, 경로 고도 단면, 경계의 길 방향·가로 경사.

입력은 학습된 splatfacto run 디렉터리 하나 — 가우시안 중심은 체크포인트에서, 전 프레임
포즈는 학습 때와 같은 nerfstudio 데이터 파서로 읽는다. 모두 nerfstudio 정규화 좌표에서
계산한다 (렌더와 같은 좌표라 이후 단계에서 그대로 쓴다).

절차
  1. 위쪽 u = 카메라 위쪽 축(OpenGL c2w 의 y 열) 평균 → +z 로 돌린다. nerfstudio 가
     orientation=up 으로 이미 맞춰 두었으므로 0° 근처가 정상이다 (출력에 적는다).
  2. 스케일: 카메라마다 아래 원기둥(반지름 ρ) 안 가우시안 높이의 --ground-pct 백분위를
     지면으로 잡고, 카메라 높이 H_i 의 **중앙값**을 --cam-height(1.6 m)로 둔다.
     걷는 속도(m/s)도 함께 적어 스케일을 따로 확인할 수 있게 한다.
  3. 고도 단면: **카메라 궤적 − 1.6 m** 를 지면 고도로 쓴다.
     🔴 가우시안으로 카메라 아래 지면을 프레임마다 잡는 방식은 버렸다 (11/29 실측):
        카메라가 앞을 보고 걸어서 발밑 지면은 거의 찍히지 않고, 원기둥 안에 비탈 아래쪽
        점과 floater 가 섞여 단면이 −7 m 까지 꺼졌다. 반면 사람은 카메라를 거의 같은
        높이로 들고 걷기 때문에 궤적이 훨씬 매끄럽다. 가우시안 지면은 스케일(중앙값)에만 쓴다.
  4. 길 방향 경사: 경계 구간(앞/뒤 --edge-m 미터)의 고도 단면에 직선을 맞춘 dz/ds.
     A 는 '뒤'(출구), B 는 '앞'(입구)이 이음새 쪽이다. 진행 방향 기준.
  5. 가로 경사: A 처럼 길은 평평하고 **비탈이 길 옆에 있는** 장면이 있다. 경계 구간의
     카메라마다 길 방향 ±--along-m, 좌우 --lat-m 안의 가우시안을 모아 옆 위치(왼쪽 +)
     0.5 m 칸별로 지면(백분위)을 잡고 직선을 맞춘다. 양수 = 왼쪽이 높다.

출력 (--out 디렉터리)
  ground.json  위쪽 회전, 스케일, 카메라 높이 분포, 걷는 속도, 경로 길이, 고도 변화,
               경계별 길 방향 경사·가로 경사, 고도 단면 표본
  profile.png  위: 옆에서 본 단면 (경로 근처 가우시안·카메라·고도 단면·경계 경사선)
               아래: 경계 구간의 가로 단면 (옆 위치별 지면 높이와 맞춘 직선)

실행 (gs 환경):
  source 코드/환경.sh
  python 코드/지면_고도_측정.py --run ~/data/runs_v3/G_A/splatfacto/run1 --out 결과/v3/지면/A
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree


def rot_to_z(u):
    """단위벡터 u 를 +z 로 보내는 회전 (Rodrigues)."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    c = float(u @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def load_poses(run):
    """학습 때와 같은 nerfstudio 데이터 파서로 전 프레임(train + val) 포즈를 읽는다.

    🔴 transforms.json 의 transform_matrix 에 dataparser_transforms.json 의 transform·scale 만
       곱하면 틀린다 — 파서가 DL3DV 의 applied_transform 등 축 변환을 더 한다. 손으로 흉내
       냈더니 카메라 위쪽이 nerfstudio z 와 97° 어긋났다 (11/29). 파서를 그대로 쓴다.
    """
    import yaml
    cfg = yaml.load((Path(run) / "config.yml").read_text(), Loader=yaml.Loader)
    dpc = cfg.pipeline.datamanager.dataparser
    dpc.data = cfg.pipeline.datamanager.data or dpc.data        # ns-train --data 는 datamanager 쪽에 들어간다
    parser = dpc.setup()
    c2w, names = [], []
    for split in ("train", "val"):
        o = parser.get_dataparser_outputs(split=split)
        c2w.append(o.cameras.camera_to_worlds.numpy().astype(np.float64))
        names += [Path(f).name for f in o.image_filenames]
    c2w = np.concatenate(c2w)
    order = np.argsort(names)                                       # 영상 순서
    return c2w[order], [names[i] for i in order], cfg


def camera_vfov_deg(cfg):
    """학습 데이터 파서의 첫 카메라 세로 화각 (도). 대리 세계 보정 카메라를 실제 촬영과 맞출 때 쓴다 (v3.12 문제 5)."""
    dpc = cfg.pipeline.datamanager.dataparser
    dpc.data = cfg.pipeline.datamanager.data or dpc.data
    cams = dpc.setup().get_dataparser_outputs(split="train").cameras
    fy, h = float(cams.fy[0]), float(cams.height[0])
    return float(np.degrees(2 * np.arctan(h / (2 * fy))))


def ground_under(tree, pts, cam_xy, cam_z, rho, pct, min_pts=30):
    """카메라마다 아래 원기둥 안 가우시안 높이의 pct 백분위. 점이 모자라면 nan."""
    g = np.full(len(cam_xy), np.nan)
    for i, (xy, z) in enumerate(zip(cam_xy, cam_z)):
        zz = pts[tree.query_ball_point(xy, rho), 2]
        zz = zz[zz < z]
        if len(zz) >= min_pts:
            g[i] = np.percentile(zz, pct)
    return g


def running(x, win, fn=np.median):
    h = win // 2
    return np.array([fn(x[max(0, i - h): i + h + 1]) for i in range(len(x))])


def edge_mask(s, edge_m, head):
    return s <= s[0] + edge_m if head else s >= s[-1] - edge_m


def cross_slope(tree, pts, P, tang, idx, scale, along_m, lat_m, pct, bin_m=0.5):
    """경계 카메라들에서 옆 위치(왼쪽 +, m)별 지면 높이(카메라 높이 기준, m)를 모아 직선을 맞춘다."""
    bins = np.arange(-lat_m, lat_m + 1e-9, bin_m)
    rows = []
    for i in idx:
        d = tang[i]
        n = np.array([-d[1], d[0]])                                  # 왼쪽
        near = tree.query_ball_point(P[i, :2], np.hypot(along_m, lat_m) / scale)
        if not near:
            continue
        q = pts[near]
        rel = (q[:, :2] - P[i, :2]) * scale
        al, la = rel @ d, rel @ n
        zz = (q[:, 2] - P[i, 2]) * scale
        keep = (np.abs(al) < along_m) & (np.abs(la) < lat_m) & (zz < 0)
        la, zz = la[keep], zz[keep]
        row = np.full(len(bins) - 1, np.nan)
        for b in range(len(bins) - 1):
            m = (la >= bins[b]) & (la < bins[b + 1])
            if m.sum() >= 15:
                row[b] = np.percentile(zz[m], pct)
        rows.append(row)
    if not rows:
        return float("nan"), None, None
    prof = np.nanmedian(np.array(rows), axis=0)
    centers = (bins[:-1] + bins[1:]) / 2
    ok = ~np.isnan(prof)
    if ok.sum() < 3:
        return float("nan"), centers, prof
    k, _ = np.polyfit(centers[ok], prof[ok], 1)
    return float(k), centers, prof


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cam-height", type=float, default=1.6, help="손에 든 카메라 높이 가정 (m)")
    ap.add_argument("--scale-json", default=None, help="스케일을 이 JSON 의 scale_m_per_unit 으로 쓴다 (평면 스윕 결과)")
    ap.add_argument("--up", choices=["camera", "ply"], default="camera",
                    help="위쪽: 카메라 위쪽 축 평균(A) / SfM 지면 평면 법선(B — 건물을 올려다봐 카메라 위쪽이 11° 기울었다)")
    ap.add_argument("--radius-m", type=float, default=0.6, help="스케일용 원기둥 반지름 (m)")
    ap.add_argument("--ground-pct", type=float, default=10.0)
    ap.add_argument("--min-opacity", type=float, default=0.5)
    ap.add_argument("--edge-m", type=float, default=10.0, help="경계 구간 길이 (m)")
    ap.add_argument("--smooth-m", type=float, default=3.0, help="고도 단면 평활 창 (m)")
    ap.add_argument("--along-m", type=float, default=1.5, help="가로 경사: 길 방향 반폭 (m)")
    ap.add_argument("--lat-m", type=float, default=5.0, help="가로 경사: 좌우 범위 (m)")
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(glob.glob(str(run / "nerfstudio_models/*.ckpt"))[0], map_location="cpu", weights_only=False)
    sd = ck["pipeline"]
    means = sd["_model.gauss_params.means"].numpy().astype(np.float64)
    opa = torch.sigmoid(sd["_model.gauss_params.opacities"]).numpy().ravel()
    pts = means[opa > a.min_opacity]

    c2w, names, cfg = load_poses(run)
    up = c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    if a.up == "ply":
        # SfM 지면 법선은 저장 좌표에서 구하고, 정규화 좌표로는 회전만 옮긴다.
        # 저장→정규화 = dataparser transform @ applied_transform⁻¹ (지면_SfM_스케일.py 의 주석 참고)
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from importlib import import_module
        data = Path(cfg.pipeline.datamanager.data)
        tf = json.load(open(data / "transforms.json"))
        c2w_saved = np.array([f["transform_matrix"] for f in tf["frames"]])
        n_s, frac, dev = import_module("지면_SfM_스케일").ply_ground_normal(data, c2w_saved)
        dp = json.load(open(run / "dataparser_transforms.json"))
        T = np.eye(4)
        T[:3, :4] = np.array(dp["transform"])
        Ap = np.eye(4)
        Ap[:3, :4] = np.array(tf["applied_transform"])
        up = (T @ np.linalg.inv(Ap))[:3, :3] @ n_s
        up /= np.linalg.norm(up)
        print(f"위쪽 = SfM 지면 평면 법선 (채택 {frac:.0%}, 카메라 위쪽 평균과 {dev:.1f}° 차이)")
    R = rot_to_z(up)
    tilt = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
    P = c2w[:, :3, 3] @ R.T
    pts = pts @ R.T
    tree = cKDTree(pts[:, :2])
    print(f"카메라 {len(P)}대, 가우시안 {len(pts)}개 (불투명도>{a.min_opacity})")
    print(f"위쪽: nerfstudio z 축과 {tilt:.2f}° 차이")

    # ── 2. 스케일 ──
    step = float(np.median(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)))
    g1 = ground_under(tree, pts, P[:, :2], P[:, 2], 3 * step, a.ground_pct)
    scale = a.cam_height / np.nanmedian(P[:, 2] - g1)
    g = ground_under(tree, pts, P[:, :2], P[:, 2], a.radius_m / scale, a.ground_pct)
    H = P[:, 2] - g
    scale = a.cam_height / np.nanmedian(H)
    if a.scale_json:
        # 🔴 발밑 가우시안 스케일은 A 에서 17% 치우쳤고 B_old 에서는 무의미했다 (11/29).
        #    평면 스윕(스케일_평면스윕.py)이 3DGS·SfM·단안 깊이와 독립으로 A 를 2.8% 안에서 맞췄으므로
        #    두 장면 모두 그 값을 쓴다. 발밑 값은 비교용으로 함께 남긴다.
        print(f"발밑 가우시안 스케일 {scale:.3f} → {a.scale_json} 의 값으로 바꾼다")
        scale = float(json.load(open(a.scale_json))["scale_m_per_unit"])
    Hm = H * scale
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]) * scale
    n_img = len(list((Path(cfg.pipeline.datamanager.data) / "images_4").glob("*.png")))
    fps_guess = None
    print(f"스케일 {scale:.3f} m/단위 — 카메라 높이 중앙 {np.nanmedian(Hm):.2f} m "
          f"(10~90% {np.nanpercentile(Hm, 10):.2f}~{np.nanpercentile(Hm, 90):.2f}, 지면 못 잡음 {int(np.isnan(g).sum())}/{len(g)})")
    print(f"경로 수평 길이 {s[-1]:.1f} m, 한 프레임 걸음 중앙 {step * scale:.3f} m "
          f"(포즈 {len(P)} / 사진 {n_img}장 — 영상 길이로 나누면 걷는 속도로 스케일을 따로 확인할 수 있다)")

    # ── 3. 고도 단면 = 카메라 − 1.6 m ──
    zc = P[:, 2] * scale
    ds = np.median(np.diff(s)) if len(s) > 1 else 1.0
    win = max(3, int(round(a.smooth_m / max(ds, 1e-6))) | 1)
    terr = running(running(zc, win, np.median), win, np.mean) - a.cam_height
    terr -= terr[0]                                                 # 시작 지점 = 0 m
    rise = float(terr[-1] - terr[0])

    # ── 4·5. 경계 경사 ──
    Ps = np.stack([running(P[:, 0], win, np.mean), running(P[:, 1], win, np.mean)], 1)
    tang = np.gradient(Ps, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    # 카메라 앞 방향 (OpenGL: 카메라는 −z 를 본다) → 위쪽 정렬 좌표에서 고개 각도 (위 = +)
    fwd = -(c2w[:, :3, 2] @ R.T)
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))
    edges = {}
    for name, head in (("head", True), ("tail", False)):
        m = edge_mask(s, a.edge_m, head)
        k, _ = np.polyfit(s[m], terr[m], 1) if m.sum() >= 3 else (float("nan"), 0)
        kc, cen, prof = cross_slope(tree, pts, P, tang, np.where(m)[0], scale, a.along_m, a.lat_m, a.ground_pct)
        edges[name] = {"frames": int(m.sum()), "length_m": float(s[m][-1] - s[m][0]),
                       "pitch_deg": float(np.mean(pitch[m])), "pitch_deg_std": float(np.std(pitch[m])),
                       "slope": float(k), "slope_deg": float(np.degrees(np.arctan(k))),
                       "cross_slope_left_up": kc, "cross_slope_deg": float(np.degrees(np.arctan(kc))),
                       "cross_profile": None if cen is None else {"lat_m": cen.tolist(),
                                                                  "z_rel_cam_m": [None if np.isnan(v) else float(v) for v in prof]}}
    print(f"고도 변화 처음→끝 {rise:+.2f} m (최저 {terr.min():+.2f}, 최고 {terr.max():+.2f})")
    for nm, lab in (("head", "앞(입구)"), ("tail", "뒤(출구)")):
        e = edges[nm]
        print(f"  {lab} {e['length_m']:.1f} m: 길 방향 {e['slope']:+.3f} ({e['slope_deg']:+.1f}°), "
              f"가로 {e['cross_slope_left_up']:+.3f} ({e['cross_slope_deg']:+.1f}°, 양수=왼쪽이 높다)")

    res = {
        "run": str(run), "up_rotation": R.tolist(), "up_tilt_deg": tilt,
        "scale_m_per_unit": float(scale), "cam_height_assumed_m": a.cam_height,
        "cam_height_m": {"median": float(np.nanmedian(Hm)), "p10": float(np.nanpercentile(Hm, 10)),
                         "p90": float(np.nanpercentile(Hm, 90)), "missing": int(np.isnan(g).sum())},
        "step_m": step * scale, "n_posed": len(P), "n_images": n_img,
        "path_length_m": float(s[-1]), "rise_m": rise, "edge_m": a.edge_m, "edges": edges,
        "vfov_deg": camera_vfov_deg(cfg),
        "profile": {"frame": names, "s_m": s.tolist(), "terrain_m": terr.tolist(),
                    "cam_m": (zc - zc[0] + (terr[0] + a.cam_height)).tolist()},
    }
    json.dump(res, open(out / "ground.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ── 그림 ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    off = zc[0] - a.cam_height - terr[0]                            # 고도 0 에 해당하는 절대 높이(m)
    d, j = cKDTree(P[:, :2]).query(pts[:, :2])
    near = d < 2 * a.radius_m / scale
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(2, 1, 1)
    ax.scatter(s[j[near]], pts[near, 2] * scale - off, s=0.3, c="0.6", alpha=0.2, rasterized=True, label="경로 근처 가우시안")
    ax.plot(s, zc - off, c="tab:blue", lw=1.2, label="카메라")
    ax.plot(s, terr, c="tab:red", lw=2.2, label="고도 단면 = 카메라 − 1.6 m (평활)")
    for nm in ("head", "tail"):
        m = edge_mask(s, a.edge_m, nm == "head")
        k = edges[nm]["slope"]
        b = np.mean(terr[m] - k * s[m])
        ax.plot(s[m], k * s[m] + b, "--", c="k", lw=2)
    ax.set_xlabel("경로 수평 거리 s (m)")
    ax.set_ylabel("높이 (m)")
    lo, hi = terr.min() - 3, (zc - off).max() + 2
    ax.set_ylim(lo, hi)
    ax.set_title(f"{run.parent.parent.name}: 스케일 {scale:.2f} m/단위, 경로 {s[-1]:.0f} m, 고도 변화 {rise:+.1f} m — "
                 f"입구 {edges['head']['slope_deg']:+.1f}° / 출구 {edges['tail']['slope_deg']:+.1f}° (길 방향)")
    ax.legend(loc="upper right", markerscale=10, fontsize=9)
    ax.grid(alpha=0.3)
    for c, (nm, lab) in enumerate((("head", "입구"), ("tail", "출구"))):
        ax2 = fig.add_subplot(2, 2, 3 + c)
        e = edges[nm]
        if e["cross_profile"]:
            cen = np.array(e["cross_profile"]["lat_m"])
            pr = np.array([np.nan if v is None else v for v in e["cross_profile"]["z_rel_cam_m"]])
            ax2.plot(cen, pr, "o-", c="tab:red")
            k = e["cross_slope_left_up"]
            ok = ~np.isnan(pr)
            if ok.sum() >= 3:
                b = np.mean(pr[ok] - k * cen[ok])
                ax2.plot(cen, k * cen + b, "--", c="k")
        ax2.axvline(0, c="tab:blue", lw=1)
        ax2.axhline(-a.cam_height, c="0.5", lw=0.8, ls=":")
        ax2.set_xlabel("옆 위치 (m, 왼쪽 +)")
        ax2.set_ylabel("지면 높이 (m, 카메라 기준)")
        ax2.set_title(f"{lab} 가로 단면: {e['cross_slope_deg']:+.1f}° (양수 = 왼쪽이 높다)")
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "profile.png", dpi=105)
    print("→", out)


if __name__ == "__main__":
    import matplotlib
    from matplotlib import font_manager
    for f in ("/mnt/c/Windows/Fonts/malgun.ttf",):
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            matplotlib.rcParams["axes.unicode_minus"] = False
    main()
