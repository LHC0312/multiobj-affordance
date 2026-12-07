#!/bin/bash
# Ours v1 학습(F 체크포인트 6런) VM: colab/vm_setup.sh 가 끝난 VM에서 같은 나무 캐시·같은 데이터로 학습.
# 작업 줄: 이름 hps_aff.py 인자...   usage (VM): setsid -f bash /content/aff/colab/vm_affactor.sh /content/aff/colab/jobs_af.txt 3 > /content/aff/vm_af.out 2>&1 < /dev/null
set -uo pipefail; cd /content/aff
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
export LASO_ROOT=/content/aff/data/LASO_dataset PF_CKPT=/content/aff/pretrained/partfield_objaverse.ckpt TREE_CACHE=/content/aff/cache
export INTENT_Q=/content/aff/intent_queries_final.json
unset TEXT_CACHE
L=/content/aff/vm_af.log; log(){ echo "== $* $(date +%T)" >> $L; }
log start $(ls cache | wc -l) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)
mkdir -p runs_af; JOBS=$1; P=${2:-3}
run(){ N=$(echo "$1" | awk '{print $1}'); A=$(echo "$1" | cut -d' ' -f2-)
  [ -f runs_af/$N/status.json ] && return 0
  log run $N; python src/hps_aff.py train --out runs_af/$N $A > runs_af/$N.log 2>&1; log end $N rc=$?; }
export -f run log; export L
grep -v '^#' $JOBS | grep -v '^$' | xargs -P $P -I{} bash -c 'run "{}"'
log QUEUEDONE
