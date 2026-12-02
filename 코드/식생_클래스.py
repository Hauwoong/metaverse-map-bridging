#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""식생 클래스 표 (식생_클래스.json) 를 읽는다 — 12/02, 계획 '12/01 리뷰' 의 일반 구조.

원칙 (리뷰에서 정함)
  - 혼종을 막는 것은 '개체 하나 = 한 클래스' 라는 규칙이지 특정 종 목록이 아니다 → 종 목록은 코드에 박지 않고 이 표에.
  - 측정 → 프록시 → 조건 → 채점이 한 라벨 공간 (ADE20K 클래스 이름 `ade`).
  - 종 결정은 3D(대리 세계) 에서 한 번 — 그림마다 정하지 않는다.

표의 칸
  kind       대리 세계 안 종 이름 (사양의 trees[].kind)
  base       true 인 클래스 하나 = 나머지 종이 아닌 나무 전부 (지금 활엽수)
  ade, rgb   ADE20K 클래스 이름과 색 (mmseg ade.py 색표 — ControlNet union 'segment' 가 이 색으로 학습)
  ade_words  측정·채점 모델의 id2label 동의어 중 이 클래스로 셀 단어
  group      환경값_측정.py 의 그룹 이름 (화면 비율 열). 식생 그룹의 합이 e 의 '나무'
  overlay    측정 확인 그림의 칠 색
  shape      대리세계_사양.py 의 모양 생성기 이름
  text       생성 조건의 개체 문장 (ConditioningSetMask 로 그 종 마스크에만, 시험 T3)
  base 가 아닌 클래스만:
    ratio    실측 구성 비율 키 = 그룹 / 식생 전체 (환경값 summary)
    driver   섞을 때 쓰는 필드 성분 (환경필드 components) — 확률 p = w·s_A + (1 − w)·s_B
    stream   "main" = 주 난수열에서 base 모양보다 먼저 정한다 (11/30 세계의 야자)
             "kind" = 따로 된 난수열에서 base 모양을 뽑은 뒤 정한다 — 이 클래스를 켜고 꺼도
                      배치·키·다른 나무 모양이 같다 (T0 ↔ T2 통제 비교). 새 클래스는 "kind" 로 넣는다.
    optional true 면 대리세계_사양.py --kinds 로 켤 때만 짓는다
    fallback 실측도 보정값도 없을 때: [A, B] 고정값, 또는 "quadratic" = (1 − w)² (11/30 이전 야자 규칙)

🔴 12/02 리뷰 문제 3 — 출처 세계 모드 (대리세계_사양.py --origin)
  같은 라벨도 환경마다 모습이 다르다 (B 의 tree = 둥근 수관의 낮은 나무, B 의 plant = 사구 띠, B 기타 = 건물).
  개체마다 출처 세계를 '개체' 성분 하나로 한 번 뽑고, 클래스·모양·크기·문장을 모두 그 세계 표('worlds')에서.
  표의 칸 (classes) 에 더해:
    category     "vegetation" (e 의 '나무' 에 들어간다) / "structure" (건물 — e 의 '기타' 에 들어간다)
    origin_only  true 면 출처 세계 모드에서만 쓴다 (옛 모드의 subs()·몫 계산에서 빠진다)
  worlds.<W>.classes.<kind>:
    form         "instance" (개체로 짓는다) / "cover" (지면 피복 층 — 지면 종류 지도에 ADE 색으로)
    shape, size  모양 생성기와 크기 범위 (H 키, crown 수관 폭/키 비, 건물은 W·D·H) — size_src 에 출처
    text         그 세계 개체의 문장 (개체별 마스크 텍스트)
    share        (선택) 개체 중 이 클래스 확률 고정. 없으면 실측 화면 비율 / 기대 실루엣 넓이 로 개체 수 몫을 낸다
    pixel_fallback (선택) 실측 그룹이 없을 때 쓸 summary 키 (예: 건물 → 기타)
    setback      (건물) 길 가장자리에서 띄울 거리 m
  종 분할(_kind.png)은 출처까지 가른다: 이름 '<ade>@<W>' 마다 고유 색 (variant_rgb) — 생성 조건 분할(_seg.png)은 ADE 색 그대로.

몫 s (끝마다): 명령행 > 보정 json 의 <kind>_A/_B > 실측 ratio 를 '앞 클래스가 가져가고 남은 나무' 안의 몫으로
  (s = ratio / (1 − 앞 클래스들 s 합)) > fallback. 표의 순서가 정하는 순서다.

다른 스크립트에서 (ComfyUI 내장 파이썬은 스크립트 폴더를 sys.path 에 넣지 않는다):
  _v = importlib.util.spec_from_file_location("veg", Path(__file__).resolve().parent / "식생_클래스.py")
  veg = importlib.util.module_from_spec(_v); _v.loader.exec_module(veg)
"""
import json
from pathlib import Path

TABLE = Path(__file__).resolve().with_name("식생_클래스.json")
_SUB_KEYS = ("ratio", "driver", "stream", "optional", "fallback")


def load(path=TABLE):
    cls = json.load(open(path, encoding="utf-8"))["classes"]
    bases = [c for c in cls if c.get("base")]
    if len(bases) != 1:
        raise ValueError(f"{path}: base 클래스가 정확히 하나여야 한다 ({len(bases)})")
    for key in ("kind", "ade", "group"):
        vals = [c[key] for c in cls]
        if len(set(vals)) != len(vals):
            raise ValueError(f"{path}: {key} 가 겹친다 {vals}")
    for c in cls:
        if not c.get("base") and not c.get("origin_only"):
            miss = [k for k in _SUB_KEYS if k not in c]
            if miss:
                raise ValueError(f"{path}: {c['kind']} 에 {miss} 가 없다")
            if c["stream"] not in ("main", "kind"):
                raise ValueError(f"{path}: {c['kind']} stream 은 main/kind")
    return cls


CLASSES = load()
WORLDS = json.load(open(TABLE, encoding="utf-8")).get("worlds", {})
BASE = next(c for c in CLASSES if c.get("base"))
ADE_NAMES = [c["ade"] for c in CLASSES]                                 # 표 순서 (base 먼저)
KIND_TO_ADE = {c["kind"]: c["ade"] for c in CLASSES}
ADE_RGB = {c["ade"]: list(c["rgb"]) for c in CLASSES}
ADE_TEXT = {c["ade"]: c["text"] for c in CLASSES}
ADE_WORDS = {c["ade"]: set(c["ade_words"]) for c in CLASSES}
GROUP_WORDS = {c["group"]: list(c["ade_words"]) for c in CLASSES}       # 환경값_측정 그룹
GROUP_OVERLAY = {c["group"]: tuple(c["overlay"]) for c in CLASSES}


def subs(enabled=()):
    """base 가 아닌 클래스 중 켜진 것 (optional 이 아니거나 enabled 에 있는 것), 표 순서."""
    return [c for c in CLASSES if not c.get("base") and not c.get("origin_only")
            and (not c["optional"] or c["kind"] in enabled)]


# ── 12/02 출처 세계 모드 ──
BY_KIND = {c["kind"]: c for c in CLASSES}
VEG_ADE = [c["ade"] for c in CLASSES if c.get("category", "vegetation") == "vegetation"]   # e '나무' 에 드는 ADE
VEG_GROUPS = [c["group"] for c in CLASSES if c.get("category", "vegetation") == "vegetation"]
STRUCT_GROUPS = [c["group"] for c in CLASSES if c.get("category") == "structure"]          # e '기타' 에 드는 그룹
LEGACY = [c for c in CLASSES if not c.get("origin_only")]


def variant_name(ade, world):
    return f"{ade}@{world}"


def ade_of(name):
    """'tree@B' → 'tree', 'tree' → 'tree'."""
    return name.split("@", 1)[0]


def variant_rgb(ade, world):
    """출처 갈린 종 분할 색 — ADE 색에서 세계마다 정해진 만큼 옮긴다 (채점·마스크 전용, ControlNet 에는 안 들어간다)."""
    j = sorted(WORLDS).index(world) + 1
    r, g, b = BY_KIND[next(k for k, c in BY_KIND.items() if c["ade"] == ade)]["rgb"]
    return [(r + 97 * j) % 256, (g + 53 * j) % 256, (b + 151 * j) % 256]


def variant_palette():
    """{'<ade>@<W>': rgb} — 모든 세계의 instance 클래스. ADE 색·서로와 겹치지 않는지 확인한다."""
    pal = {}
    for w, W in sorted(WORLDS.items()):
        for kind, v in W["classes"].items():
            if v.get("form", "instance") == "instance":
                ade = BY_KIND[kind]["ade"]
                pal[variant_name(ade, w)] = variant_rgb(ade, w)
    used = [tuple(c["rgb"]) for c in CLASSES] + [tuple(v) for v in pal.values()]
    if len(set(used)) != len(used):
        raise ValueError("variant_rgb 색이 겹친다 — 옮김 상수를 바꿀 것")
    return pal
