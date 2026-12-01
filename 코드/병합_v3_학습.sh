#!/usr/bin/env bash
# v3 ⑦ A · 생성 다리 · B 합동 3DGS 학습 (계획 v3.7 12/07). 데이터셋은 코드/병합_v3_데이터셋.py.
#
#   포즈 고정 — 카메라 최적화 끔 (B_old 에 켰더니 21.4 로 떨어졌다, v3.12). 좌표는 대리 세계 사양 좌표 그대로:
#   --orientation-method none --center-method none (축·원점 유지), 크기만 auto-scale (dataparser_transforms.json 에 남는다).
#   마스크(masks/)는 nerfstudio 가 손실에서 뺀다 — A·B 구역 밖, 생성 그림의 대리 깊이 불일치.
#   --eval-mode all: 정답 없는 다리라 떼어 둘 평가 프레임이 없다 — 판정은 자유 시점 렌더로 (내삽 PSNR 로 판정하지 않는다).
#
# 🔴 실행법 (3dgs_학습.sh 와 같다): setsid nohup 으로 WSL 안에서 떼어 띄운다. /mnt/c 에서 직접 돌리지 않는다.
#    호스트 메모리가 빡빡하면 윈도 쪽 wsl.exe 가 죽으면서 세션 프로세스 트리가 끌려간다.
#    이어받기(--load-dir)는 쓰지 않는다 — gsplat 밀도화 상태가 복원되지 않는다.
#
# 실행:  setsid nohup bash 코드/병합_v3_학습.sh [데이터셋 이름=M] [실행 이름=run1] > /dev/null 2>&1 &
#        로그 ~/data/train_v3_<데이터셋>.log
set -u
source "$(dirname "$0")/환경.sh"
DS=${1:-M}
RUN=${2:-run1}
DATA=~/data/scenes_v3/$DS
LOG=~/data/train_v3_$DS.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "==== 합동 학습 G_v3_$DS/$RUN — $(python -c "import json;print(len(json.load(open('$DATA/transforms.json'))['frames']))") 프레임 ===="
T0=$SECONDS
ns-train splatfacto \
  --data "$DATA" \
  --output-dir ~/data/runs_v3 \
  --experiment-name "G_v3_$DS" \
  --timestamp "$RUN" \
  --vis tensorboard \
  --max-num-iterations 30000 \
  --steps-per-save 5000 \
  --steps-per-eval-all-images 100000 \
  --steps-per-eval-image 5000 \
  --logging.local-writer.enable False \
  --pipeline.model.camera-optimizer.mode off \
  --pipeline.datamanager.cache-images cpu \
  nerfstudio-data \
  --orientation-method none --center-method none --auto-scale-poses True \
  --eval-mode all --downscale-factor 1 --load-3D-points True \
  >> "$LOG" 2>&1 < /dev/null
RC=$?
say "끝 (코드 $RC, $(( (SECONDS - T0) / 60 )) 분)"
if [ $RC -eq 0 ]; then
  ns-export gaussian-splat --load-config ~/data/runs_v3/G_v3_$DS/splatfacto/$RUN/config.yml \
    --output-dir ~/data/ply_v3/G_v3_$DS >> "$LOG" 2>&1 && say "PLY → ~/data/ply_v3/G_v3_$DS/splat.ply"
fi
