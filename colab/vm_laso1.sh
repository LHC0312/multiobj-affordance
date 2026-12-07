#!/bin/bash
# Ours v1 LASO 공식 단일 물체판(analysis/ours/v1/single/FAIR_PLAN.md) VM: colab/vm_setup.sh 로 준비한 설치·나무 캐시·데이터. 출력 runs_laso1/.
# 학습 = hps_aff.py --arch aff(v1 F와 같은 모델·8000 step·하이퍼파라미터) + --single 1 --qset laso. INTENT_Q는 이 판에서 쓰이지 않는다(LASO Question1~14).
# usage (VM): setsid -f bash /content/aff/colab/vm_laso1.sh /content/aff/colab/jobs_laso1.txt P > /content/aff/vm_laso1.out 2>&1 < /dev/null
set -uo pipefail; cd /content/aff
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LASO_ROOT=/content/aff/data/LASO_dataset PF_CKPT=/content/aff/pretrained/partfield_objaverse.ckpt TREE_CACHE=/content/aff/cache
export INTENT_Q=/content/aff/intent_queries_final.json
unset TEXT_CACHE AFF_TEXT_CACHE AFF_ORACLE AFF_LLM_MAP
L=/content/aff/vm_laso1.log; log(){ echo "== $* $(date +%T)" >> $L; }
log start $(md5sum src/hps.py src/hps_aff.py | awk '{print $1}' | tr "\n" " ") $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)
mkdir -p runs_laso1; JOBS=$1; P=${2:-2}
run(){ N=$(echo "$1" | awk '{print $1}'); A=$(echo "$1" | cut -d' ' -f2-)
  [ -f runs_laso1/$N/status.json ] && return 0
  log run $N; python src/hps_aff.py $A --out runs_laso1/$N > runs_laso1/$N.log 2>&1; log end $N rc=$?; }
export -f run log; export L
grep -v '^#' $JOBS | grep -v '^$' | xargs -P $P -I{} bash -c 'run "{}"'
log QUEUEDONE
