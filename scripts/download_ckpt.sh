#!/bin/bash
# GitHub Release(v1-ckpt)의 체크포인트를 코드가 기대하는 배치로 받는다:
#   runs_af_vm/<RUN>/ckpt/best.pt + runs_af_vm/<RUN>/args.json   (F_{unseen,seen}_s{0,1,2})
#   runs_laso1/<RUN>/ckpt/best.pt + runs_laso1/<RUN>/args.json   (LASO1_{seen,unseen}_s0)
# hps.load_for_eval 은 ckpt/../args.json 을 읽으므로 이 배치가 필요하다.  usage: bash scripts/download_ckpt.sh  (저장소 루트에서, gh 로그인 필요)
set -euo pipefail
REPO=${REPO:-LHC0312/multiobj-affordance}; TAG=${TAG:-v1-ckpt}; T=$(mktemp -d)
gh release download "$TAG" -R "$REPO" -D "$T"
(cd "$T" && sha256sum -c SHA256SUMS)
for f in "$T"/*_best.pt; do
  n=$(basename "$f" _best.pt); case $n in LASO1_*) d=runs_laso1/$n;; *) d=runs_af_vm/$n;; esac
  mkdir -p "$d/ckpt"; mv "$f" "$d/ckpt/best.pt"; mv "$T/${n}_args.json" "$d/args.json"
  [ -f "$T/${n}_status.json" ] && mv "$T/${n}_status.json" "$d/status.json"; echo "$d"
done
rm -rf "$T"
