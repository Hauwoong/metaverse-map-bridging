# Generative Map Bridging — 고도 구동 환경 필드와 대리 세계로 실사 3DGS 자연 지형 잇기

메타버스컴퓨팅 기말고사 대체 프로젝트 (국민대학교, 2026-2학기) · 제출 2026-12-18

환경이 크게 다른 두 실사 3D Gaussian Splatting 장면 A(해안 숲 비탈), B(모래사장) 사이에 **걸어다닐 수 있는 전이 구간**을 생성해 하나의 맵으로 잇는다. 두 장면에서 측정한 환경값과 지면 고도로 **환경 필드**를 만들고, 그 필드로 **Unity 대리 세계**(높이맵·지면 레이어·나무 배치)를 세운 뒤, 대리 세계를 렌더한 깊이·분할 지도로 실사 키프레임을 생성한다. 서로 다른 두 장소 사이에는 정답이 없으므로 의도한 환경·고도를 결과에서 다시 재는 **추종 오차** 등으로 정답 없이 평가한다.

```
A·B 3DGS (DL3DV-10K) → ① 환경값 측정 · ② 지면 고도·경사
   → ③ 환경 필드 w(x) = σ(sgn Δh · (h₀ − h + η)/τ)   (A 쪽이 언제나 w = 1)
   → ④ Unity 대리 세계 (높이 격자 메시 · 지면 종류 · 나무 부품 — 밀도·종류를 w 로)
   → ⑤ 웨이포인트마다 깊이·분할 렌더 → SDXL + ControlNet + IP-Adapter 키프레임
        (앞 키프레임을 대리 깊이로 옮겨 화소별 강도로 다시 그리는 연쇄 — 같은 세계가 되게)
   → ⑥ LTX-Video 로 키프레임 사이 + 길 옆 팬 (가시성 기반 뷰 선택)
   → ⑦ A · 생성 구간 · B 합동 3DGS → Unity 1인칭 워크스루
```

> v2(실내 복도에서 중간 구간을 숨겨 정답으로 재현)는 예비 연구로 남았다. 그 결과 — 양 끝만 주면 생성 모델이 섞는다, 포즈가 정답에 기대면 오라클이 된다, 3DGS 는 촬영선 위에서만 선다 — 가 v3 설계의 근거다.

## 문서
| 파일 | 내용 |
|---|---|
| [보고서_초안.md](보고서_초안.md) | 논문 형식 보고서 (v3). v2 초안: [보고서_초안_v2_백업.md](보고서_초안_v2_백업.md) |
| [프로젝트_계획.md](프로젝트_계획.md) | **맨 위 v3 절**이 현재 계획·일정·기술 스택·한계·진행 기록. §0 이후는 v2 기록 (v1: [프로젝트_계획_v1_백업.md](프로젝트_계획_v1_백업.md)) |
| [촬영지침_v2.md](촬영지침_v2.md) | 자체 촬영 지침 — v3 에서는 데이터셋이 막힐 때의 예비안 |
| [모델_학습자료.md](모델_학습자료.md) | COLMAP, 3DGS, VGGT, LTX-Video, RIFE/FILM, Sim(3), 평가 지표 정리 |
| [1주_커리큘럼.md](1주_커리큘럼.md), [2일차_학습자료.md](2일차_학습자료.md) | 사전 학습 (World model, DIAMOND, DDPM/EDM) |

## 폴더
- `코드/` — 측정·필드·생성·학습·평가 스크립트 (WSL2 Ubuntu + RTX 5060 Ti 16GB 기준). v3 순서대로: `v3_3dgs_학습.sh` → `환경값_측정.py` → `지면_고도_측정.py`·`스케일_평면스윕.py` → `환경필드.py` → `대리세계_사양.py` → (Unity) → `대리세계_렌더확인.py` → `키프레임_생성.py`·`키프레임_연쇄.py` → `키프레임_일관성.py`
- `unity/ProxyWorld/` — Unity 대리 세계 프로젝트 (Unity 6000.3.12f1). 세계를 정하는 숫자는 모두 `대리세계_사양.py` 가 `Assets/StreamingAssets/proxy_world.json` 으로 내보내고, `Assets/Editor/ProxyWorldBuilder.cs` 는 그것을 읽어 짓고 웨이포인트마다 분할·깊이를 렌더한다 (`BuildAndRender`, 배치 모드 가능). 렌더 결과 `unity/out/` 과 `Library/`·`Scenes/` 는 올리지 않는다
- `결과/` — 측정 로그와 산출물. v3 는 `결과/v3/` (환경값·지면·필드·키프레임·자유시점), v2 는 그 밖의 폴더
- `그림/` — 보고서 그림

## 사용하는 것
- 데이터: [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) (접근 승인 필요, 비상업 라이선스) — A = Hiking-Trails 49번 (해안 사이프러스 숲 비탈), B = Beaches 207번 (맑은 날 모래사장). 처음 고른 B(Forest-Mountains 1번)는 제자리에서 둘러본 영상이라 11/30 교체
- 3DGS: nerfstudio 1.1.5 splatfacto · 분할: Mask2Former (측정) / SegFormer (채점) · 깊이: MoGe-2
- 생성: ComfyUI + RealVisXL V5.0 + controlnet-union-sdxl-promax, LTX-Video 0.9.5
- 엔진: Unity 6 (대리 세계는 Terrain 이 아니라 격자 메시) + [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) (시연)

## 참고
- 데이터셋 원본, 촬영 원본 영상(`*.MOV`), 3DGS 체크포인트, 모델 가중치는 용량·라이선스 문제로 포함하지 않는다.
- `코드/*.sh` 의 프로젝트 경로는 `MV_PROJ` 환경 변수로 바꿀 수 있다 (기본값: 작성 환경의 `/mnt/c/Users/a0103/metaverse-map-bridging`). 작업 데이터는 `$HOME/data` 를 쓴다.
- 과제 공지문(강의 자료)은 포함하지 않는다.
