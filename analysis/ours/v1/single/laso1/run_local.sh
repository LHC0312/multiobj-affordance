#!/bin/bash
# LASO 공식 단일 물체판 로컬(RTX 3060) 순차 학습 + 평가. 학습은 한 번에 하나. 평가는 CPU(DEV=cpu)로 다음 학습과 겹쳐 돈다.
# usage: setsid -f bash run_local.sh LASO1_seen_s0:seen:0 LASO1_unseen_s0:unseen:0 > run_local.out 2>&1 < /dev/null
set -u; A=/home/super/capstone/아포던스; E=/home/super/capstone/3DV/analysis/ours/v1/single/laso1; PY=$A/.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
unset INTENT_Q TEXT_CACHE AFF_TEXT_CACHE AFF_ORACLE AFF_LLM_MAP
L=$E/run_local.log; log(){ echo "== $* $(date '+%F %T')" >> $L; }
log start md5 $(md5sum $A/src/hps.py $A/src/hps_aff.py | awk '{print $1}' | tr '\n' ' ')
evalrun(){ N=$1; mkdir -p $E/eval
  W="import sys,runpy; sys.path.insert(0,'$A/src'); import hps_aff; f=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(f, run_name='__main__')"
  for arm in open model; do
    o=$E/eval/${arm}_$N.csv; [ -s ${o%.csv}.json ] && continue
    case $arm in
      open) M=$E/../map_open.json; for t in $(seq 120); do [ -s $M ] && break; sleep 60; done; [ -s $M ] || { log skip open $N; continue; }
            export AFF_ORACLE=llm AFF_LLM_MAP=$M;;
      model) unset AFF_ORACLE AFF_LLM_MAP;;
    esac
    DEV=cpu THREADS=6 $PY -c "$W" $E/eval_laso1.py $o $A/runs_laso1/$N/ckpt/best.pt > ${o%.csv}.log 2>&1; log eval $N $arm rc=$? $(tail -c 300 ${o%.csv}.log | grep -o '"IoU_official": [0-9.]*' | head -1)
  done; unset AFF_ORACLE AFF_LLM_MAP; }
mkdir -p $A/runs_laso1; cd $A
for job in "$@"; do IFS=: read N S SEED <<< "$job"; O=runs_laso1/$N
  [ -f $O/status.json ] || for t in $(seq 30); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    [ $free -lt 4800 ] && { log wait $N free=$free; sleep 120; continue; }
    log train $N try=$t free=$free
    $PY src/hps_aff.py train --arch aff --setting $S --out $O --seed $SEED --workers 3 --single 1 --qset laso >> $O.log 2>&1   # 나머지 인자 = v1 F 기본값(8000 step, bs32, lr2e-4 …)
    rc=$?; [ -f $O/status.json ] && break
    grep -q "OutOfMemory\|out of memory" $O.log && { log oom $N; sleep 120; continue; }; log fail $N rc=$rc; break   # last.pt에서 이어감
  done
  [ -f $O/status.json ] && { log done $N $(cat $O/status.json); evalrun $N & }
done
wait; log ALLDONE
