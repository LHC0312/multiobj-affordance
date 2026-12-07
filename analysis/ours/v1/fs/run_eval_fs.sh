#!/bin/bash
# Ours v1 평가: F 체크포인트 + AFF_ORACLE=llm, 맵 = open_llm_fs_map.json(Qwen3-8B few-shot). 한 번에 한 프로세스(순차), OOM 시 60초 뒤 재시도. usage: run_eval_fs.sh unseen
A=/home/super/capstone/아포던스; V=/home/super/capstone/3DV/analysis/ours/v1; O=$V/eval
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 THREADS=4 DEV=${DEV:-cuda} INTENT_Q=/home/super/capstone/3DV/analysis/multiobj/intent_queries_final.json
export AFF_LLM_MAP=$V/open_llm_fs_map.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; P=V1openfs
for st in ${1:-unseen seen}; do for s in 0 1 2; do n=${P}_${st}_s$s
  for try in 1 2 3 4 5 6 7 8 9 10; do
    [ -s $O/$n.csv ] && break
    (cd $A/src && AFF_ORACLE=llm $A/.venv/bin/python eval_multi_v2.py eval $A/runs_af_vm/F_${st}_s$s/ckpt/best.pt $O/$n.csv > $O/$n.log 2>&1); rc=$?
    echo "done $n rc=$rc try=$try $(date +%T)"
    if [ ! -s $O/$n.csv ]; then grep -q "OutOfMemory\|CUDA out of memory" $O/$n.log && sleep 60 || break; fi
  done
done; done
echo ALLDONE
