#!/bin/bash
# Colab GPU VM 준비(v1·LASO1 학습 공통): 의존성 -> PartField 체크포인트 -> Recap-CLIP -> LASO -> PartField 특징·Ward 나무 캐시.
# 전제: 저장소가 /content/aff 에 있고 src/partfield 가 있음(scripts/fetch_partfield.sh), intent_queries_final.json 을 /content/aff 에 복사.
# usage (VM): bash /content/aff/colab/vm_setup.sh > /content/aff/setup.out 2>&1
set -uo pipefail; cd /content/aff
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
export LASO_ROOT=/content/aff/data/LASO_dataset PF_CKPT=/content/aff/pretrained/partfield_objaverse.ckpt TREE_CACHE=/content/aff/cache
L=/content/aff/setup.log; log(){ echo "== $* $(date +%T)" >> $L; }
log start
pip install -q open_clip_torch yacs einops gdown safetensors 2>&1 | tail -1
mkdir -p pretrained data cache
[ -s pretrained/partfield_objaverse.ckpt ] || curl -sSL --retry 10 -o pretrained/partfield_objaverse.ckpt https://huggingface.co/mikaelaangel/partfield-ckpt/resolve/main/model_objaverse.ckpt
python -c "import open_clip; open_clip.create_model_and_transforms('hf-hub:UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP')" > /dev/null 2>&1
[ -s data/LASO_dataset.zip ] || gdown -q 1P4CwQeSALtUOgzhg1ILCiKovE-tcXlSu -O data/LASO_dataset.zip
[ -d data/LASO_dataset ] || tar xzf data/LASO_dataset.zip -C data
log laso $(ls data/LASO_dataset | wc -l)
[ -s cache/sids_test.json ] || PF_BS=32 python src/cache_tree.py cache train val test > cache.log 2>&1
log SETUPDONE $(ls cache | tr '\n' ' ')
