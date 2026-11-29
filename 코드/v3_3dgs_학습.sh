#!/usr/bin/env bash
# v3: DL3DV 장면 쌍(A = 49 숲 비탈 산길, B = 1 마른 평원)을 splatfacto 로 학습한다.
#
# 데이터: ~/data/dl3dv/<batch>/<hash>/  (transforms.json + images_4/, 960x540)
#   transforms.json 의 file_path 는 images/... 이지만 nerfstudio-data 파서에
#   --downscale-factor 4 를 주면 images_4/ 를 읽는다. 축소본을 따로 만들 필요 없다.
#
# 실행법은 3dgs_학습.sh 와 같다 (/mnt/c 에서 직접 돌리지 않는다, setsid 로 떼어 놓는다):
#    cp 코드/v3_3dgs_학습.sh 코드/환경.sh ~/bin/ && sed -i 's/\r$//' ~/bin/*.sh
#    wsl.exe -d Ubuntu-24.04 -- bash -lc "setsid nohup bash ~/bin/v3_3dgs_학습.sh \
#        > ~/data/v3_train_outer.log 2>&1 < /dev/null & disown"
#
# 이어받기(--load-dir)는 쓰지 않는다 — 이유는 3dgs_학습.sh 주석 참고. 중단되면 처음부터.
set -u
source "$(dirname "$0")/환경.sh"

DL=~/data/dl3dv
RUN=~/data/runs_v3
LOG=~/data/v3_train.log
TRIES=3
# 결과 폴더 이름. 예: TAG=run2 bash v3_3dgs_학습.sh A
#   🔴 시작할 때 이 폴더를 지운다 (이어받기 불가) — 남겨 둘 결과가 있으면 TAG 를 바꿀 것.
#   run1 = 무작위 초기화 (ply 없음, B 의 땅이 배경판처럼 학습됐다)
#   run2 = DL3DV_초기점_만들기.py 로 붙인 SfM 점 초기화
TAG=${TAG:-run1}
declare -A SCENE=(
  [A]=4K/1dd87b9e7aecf331960bf0a702a7110a3599fe8e919008f68dbb159cfdd31784   # 49 숲 비탈 산길
  [B]=3K/721fecd89f6e29527dafb19cbb05a925ce91df44c2ae4778116a08d20c6ab8b6   # 1  마른 평원
)
mkdir -p "$RUN"
ts() { date +%H:%M:%S; }
say() { echo "[$(ts)] $*" | tee -a "$LOG"; }

say "================ v3 3DGS 학습 시작 ================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"

# 인자로 장면을 고를 수 있다 (예: `v3_3dgs_학습.sh B`). 없으면 A B 둘 다.
# 🔴 WSL VM 이 꺼지면(PC 절전·유휴 종료) setsid 로 떼어 놓은 학습도 같이 죽는다 —
#    11/29 B 가 10k 스텝에서 이렇게 죽었다. 긴 학습 전에는 절전을 끌 것.
for S in "${@:-A B}"; do
  for S in $S; do
  D="$DL/${SCENE[$S]}"
  N=$(ls "$D/images_4" | wc -l)
  OUT="$RUN/G_$S/splatfacto/$TAG"
  echo "" | tee -a "$LOG"
  say "---- G_$S  (프레임 $N, 960x540, $D) ----"
  T0=$SECONDS
  RC=1
  for T in $(seq 1 $TRIES); do
    rm -rf "$OUT"
    say "  시도 $T: 처음부터"
    ns-train splatfacto \
      --data "$D" \
      --output-dir "$RUN" \
      --experiment-name "G_$S" \
      --timestamp "$TAG" \
      --vis tensorboard \
      --max-num-iterations 30000 \
      --steps-per-save 5000 \
      --steps-per-eval-all-images 30000 \
      --steps-per-eval-image 5000 \
      --logging.local-writer.enable False \
      nerfstudio-data --downscale-factor 4 \
      >> "$LOG" 2>&1 < /dev/null
    RC=$?
    [ $RC -eq 0 ] && break
    say "  !! 시도 $T 종료 코드 $RC"
    sleep 5
  done
  say "G_$S 종료 코드 $RC, $((SECONDS-T0))초"
  if [ $RC -ne 0 ]; then
    say "!! G_$S 최종 실패 ($TRIES 회 시도)"
    tail -25 "$LOG"
    exit $RC
  fi
  done
done

echo "" | tee -a "$LOG"
say "================ 결과 ================"
for S in A B; do
  say "  G_$S  $(ls "$RUN/G_$S/splatfacto/$TAG/nerfstudio_models/"*.ckpt 2>/dev/null | sort | tail -1)"
done
say "끝"
