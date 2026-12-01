#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v3 ④ 대리 세계 보정 — A·B 끝에서 렌더한 화면 비율이 실측 e_A·e_B 와 맞도록 세계 매개변수를 찾는다.

왜 (계획 v3.12 문제 2·5)
  e 는 사진의 '화소 비율' (화면 공간) 인데, 11/30 이전에는 그것을 세계의 위치마다 섞었다.
    - 하늘은 섞을 수 있는 양이 아니다 — 나무가 가리지 않은 결과(종속 변수)다.
    - 화소 비율은 카메라(화각·고개 각도·길 폭)에 따라 바뀐다.
  그래서 세계 매개변수 θ (지금은 나무 남길 확률 ρ) 를 A·B 끝에서 '실제 촬영과 같은 카메라' 로
  렌더해 맞춘다. 그 θ 를 세계에서 섞고 렌더하면 화면 비율 목표 e(x) 가 나오고, 하늘은 저절로 맞는다.

하는 일
  ρ_A 후보와 ρ_B 후보를 짝지어 (A 쪽 나무는 B 쪽 보정 카메라에 거의 안 보이므로 두 끝을 한 번에 잰다)
    1. 대리세계_사양.py --rho-a ρ_A --rho-b ρ_B --calib-only   → 사양
    2. Unity 배치 모드 BuildAndRender                           → unity/out/calA*_seg.png, calB*_seg.png
    3. 보정 카메라 3대 평균 화면 비율 (나무 / 지면 = earth + sand + path / 하늘) vs 실측
       실측은 '기타'(건물 등 대리 세계에 없는 것)를 빼고 다시 1 로 맞춘 값과 비교한다.
  오차 L1 = |Δ나무| + |Δ지면| + |Δ하늘| 이 가장 작은 ρ 를 끝마다 고른다.

실행 (윈도 쪽 파이썬 — numpy·scipy·PIL 이 있는 것, 예: ComfyUI 의 python_embeded):
  python 코드/대리세계_보정.py --field 결과/v3/필드/대리세계/field.json \\
      --ground-a 결과/v3/지면/A/ground.json --ground-b 결과/v3/지면/B/ground.json \\
      --env-a 결과/v3/환경값/A/summary.json --env-b 결과/v3/환경값/B/summary.json \\
      --unity "C:/Program Files/Unity/Hub/Editor/6000.3.12f1/Editor/Unity.exe" \\
      --out 결과/v3/대리세계/보정.json
  그다음 보정값으로 전체 세계를 다시 짓는다:
  python 코드/대리세계_사양.py ... --calib 결과/v3/대리세계/보정.json   → Unity BuildAndRender
  ⚠️ 이 스크립트는 StreamingAssets/proxy_world.json 과 unity/out/ 을 덮어쓴다 — 끝나면 반드시 다시 짓는다.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GROUND = ("earth", "sand", "path")
_v = importlib.util.spec_from_file_location("veg", Path(__file__).resolve().parent / "식생_클래스.py")
veg = importlib.util.module_from_spec(_v)
_v.loader.exec_module(veg)


def measured(summary_path, part):
    m = json.load(open(summary_path, encoding="utf-8"))[part]["mean"]
    other = m.get("기타")
    if other is None:                                               # 11/30 이전 형식
        other = max(0.0, 1 - m["나무"] - m["지면"] - m["하늘"])
    keep = max(1e-6, 1 - other)
    return {"나무": m["나무"] / keep, "지면": m["지면"] / keep, "하늘": m["하늘"] / keep, "기타_뺀_몫": other}


def fractions(seg_png, pal_names, pal_arr):
    seg = np.asarray(Image.open(seg_png).convert("RGB")).astype(np.int16)
    lab = np.abs(seg[:, :, None, :] - pal_arr[None, None]).sum(-1).argmin(-1)
    f = {n: float((lab == i).mean()) for i, n in enumerate(pal_names)}
    # 12/01: --kind-seg 면 나무가 종별 ADE 색으로 갈린다 — 실측 '나무'(식생 그룹 합, 식생_클래스.json)와 같게 합친다
    return {"나무": sum(f.get(t, 0.0) for t in veg.ADE_NAMES), "지면": sum(f.get(g, 0.0) for g in GROUND), "하늘": f.get("sky", 0.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", required=True)
    ap.add_argument("--ground-a", required=True)
    ap.add_argument("--ground-b", required=True)
    ap.add_argument("--env-a", required=True)
    ap.add_argument("--env-b", required=True)
    ap.add_argument("--unity", required=True, help="Unity.exe 경로 (6000.3.12f1)")
    ap.add_argument("--project", default=str(ROOT / "unity" / "ProxyWorld"))
    ap.add_argument("--spec", default=str(ROOT / "unity" / "ProxyWorld" / "Assets" / "StreamingAssets" / "proxy_world.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "unity" / "out"))
    ap.add_argument("--out", required=True, help="보정값 json")
    ap.add_argument("--rho-a-grid", default="0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--rho-b-grid", default="0.0,0.05,0.1,0.15,0.2,0.3,0.4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spec-args", default="", help="대리세계_사양.py 에 그대로 넘길 추가 인자")
    a = ap.parse_args()

    tgt = {"A": measured(a.env_a, "tail"), "B": measured(a.env_b, "head")}
    for s in "AB":
        print(f"실측 {s} (기타 {tgt[s]['기타_뺀_몫']:.2f} 를 빼고 다시 맞춤): "
              + " ".join(f"{k} {tgt[s][k]:.3f}" for k in ("나무", "지면", "하늘")))
    ga = [float(v) for v in a.rho_a_grid.split(",")]
    gb = [float(v) for v in a.rho_b_grid.split(",")]
    n = max(len(ga), len(gb))
    rows = []
    for i in range(n):
        rA, rB = ga[min(i, len(ga) - 1)], gb[min(i, len(gb) - 1)]
        cmd = [sys.executable, str(ROOT / "코드" / "대리세계_사양.py"), "--field", a.field,
               "--ground-a", a.ground_a, "--ground-b", a.ground_b, "--env-a", a.env_a, "--env-b", a.env_b,
               "--out", a.spec, "--seed", str(a.seed), "--rho-a", str(rA), "--rho-b", str(rB), "--calib-only"]
        cmd += a.spec_args.split()
        subprocess.run(cmd, check=True, cwd=ROOT)
        log = Path(a.out_dir).parent / f"calib_{i}.log"
        subprocess.run([a.unity, "-batchmode", "-projectPath", a.project,
                        "-executeMethod", "ProxyWorldBuilder.BuildAndRender", "-quit", "-logFile", str(log)], check=True)
        spec = json.load(open(a.spec, encoding="utf-8"))
        names = [p["name"] for p in spec["palette"]]
        arr = np.array([[p["r"], p["g"], p["b"]] for p in spec["palette"]], np.int16)
        row = {"rho_A": rA, "rho_B": rB}
        for s in "AB":
            fs = [fractions(Path(a.out_dir) / f"cal{s}{j}_seg.png", names, arr) for j in range(3)]
            f = {k: float(np.mean([x[k] for x in fs])) for k in ("나무", "지면", "하늘")}
            row[f"render_{s}"] = f
            row[f"err_{s}"] = float(sum(abs(f[k] - tgt[s][k]) for k in f))
        rows.append(row)
        print(f"[{i + 1}/{n}] ρ_A {rA:.2f} → A 렌더 " + " ".join(f"{k} {row['render_A'][k]:.2f}" for k in row["render_A"])
              + f" (오차 {row['err_A']:.3f}) | ρ_B {rB:.2f} → B 렌더 "
              + " ".join(f"{k} {row['render_B'][k]:.2f}" for k in row["render_B"]) + f" (오차 {row['err_B']:.3f})", flush=True)

    bestA = min(rows, key=lambda r: r["err_A"])
    bestB = min(rows, key=lambda r: r["err_B"])
    envA = json.load(open(a.env_a, encoding="utf-8"))["tail"]["mean"]
    envB = json.load(open(a.env_b, encoding="utf-8"))["head"]["mean"]
    res = {"rho_A": bestA["rho_A"], "rho_B": bestB["rho_B"],
           "palm_A": envA.get("야자비율"), "palm_B": envB.get("야자비율"),
           "err_A": bestA["err_A"], "err_B": bestB["err_B"],
           "render_A": bestA["render_A"], "render_B": bestB["render_B"], "target": tgt,
           "table": rows, "seed": a.seed,
           "note": "ρ 만 보정한다 (나무 남길 확률). 하늘은 맞추는 값이 아니라 결과다 — 하늘 오차가 크면 나무 모양(잎 덩어리 크기)이나 카메라가 원인"}
    if res["palm_A"] is not None and res["palm_A"] != res["palm_A"]:
        res["palm_A"] = 0.0                                         # 나무가 없으면 nan — A 숲에는 야자가 없다
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"→ ρ_A {res['rho_A']:.2f} (오차 {res['err_A']:.3f}), ρ_B {res['rho_B']:.2f} (오차 {res['err_B']:.3f}) → {a.out}")
    print("⚠️ 사양·렌더가 보정 마지막 후보로 덮였다 — 대리세계_사양.py --calib 로 다시 짓고 BuildAndRender 할 것")


if __name__ == "__main__":
    main()
