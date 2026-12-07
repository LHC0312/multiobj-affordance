# Ours v1 — 다물체 3D affordance 접지(multi-object 3D affordance grounding)

여러 물체가 놓인 3D 점구름 장면(point cloud scene)과 의도 문장(intent query, 예: "I'm exhausted and want to sleep through the whole night.")이 주어지면,
알맞은 물체의 알맞은 부위(part)에 affordance 지도(heatmap)를 그리거나, 알맞은 물체가 없으면 기권(abstention)하는 과제다.
벤치마크는 LASO 사람 정답(ground truth)을 CompassAD식으로 합성한 **LASO-Multi 의도판(intent version) v2**이고, 주 판정은 **처음 보는 15조합(held-out compositions)**에서 한다.
이 저장소에는 최종 모델(Ours v1, Qwen3-8B few-shot 라벨)만 들어 있다.

## 개요

### 핵심 아이디어
- **문장 → affordance 라벨(label)**: 부위 판단에서 문장 cross-attention을 없애고, 오픈 LLM이 문장을 LASO 18종 affordance 중 하나로 읽는다. 그 원-핫(one-hot)을 p(a|q) 자리에 넣는다. 리더는 Qwen3-8B(NF4 4비트, 생각 모드 끔, 제약 디코딩(constrained decoding), 학습 문장 few-shot 예시 r16c2)다.
- **부위 = 문장 없는 노드 부호기(node encoder) × 범주 공유 affordance별 판별기(discriminator)**: 후보는 물체별 PartField 특징의 Ward 계층 군집(hierarchical clustering) 나무 노드다. s_i = σ(w_a·LN(g_i) + b_a)이고, g_i는 같은 물체 노드끼리 self-attention하는 4층 부호기 출력이다(`src/hps_aff.py`).
- **물체 선택·기권(Stage A)은 문장을 읽는다**: v3.1(HPS3) 디코더(문장 토큰 cross-attention → 장면 노드 self-attention → FFN)와 DETR식 ∅ 토큰을 그대로 쓴다. 점 지도는 물체 확률 π × 노드 점수의 noisy-OR이다.

구조 비교 그림(F13v2)과 해설 페이지: [`report/index.html`](report/index.html) (로컬에서 브라우저로 열기)

![Affogato(Espresso-3D)와 Ours v1 비교 (F13v2)](report/fig/F13v2_method_vs_affogato.png)

빨간 번호는 Affogato가 깨지는 곳, 초록 번호는 우리가 바꾼 곳이다. 물체 선택·기권(②③)은 v3.1의 Stage A를 그대로 쓰는 임시 모듈이라 **거짓 기권은 고치지 못했다**(처음 보는 짝 양성 장면의 거짓 기권: Affogato 61% → Ours 70%).

### 주요 결과 1 — LASO-Multi 의도판 v2, unseen 설정, 처음 보는 15조합의 새 문장 238(H238), 장면 aIoU(%, 조합 macro)
출처: [`analysis/ours/v1/RESULT.md`](analysis/ours/v1/RESULT.md) §2, [`analysis/ours/v1/out/judge_v1_openfs.json`](analysis/ours/v1/out/judge_v1_openfs.json). 판정 규칙: 이득 = Δ > max(2×기준 시드 SD, 1.0) ∧ 시드 짝 3개 모두 양수 ∧ 문장 군집 부트스트랩(cluster bootstrap) 95% 하한 > 0.

| 팔(arm) | s0 / s1 / s2 | vs B (v3.1) Δ [95%] | vs O (Affogato) Δ [95%] |
|---|---|---|---|
| **Ours v1** (Qwen3-8B few-shot 라벨, H238 라벨 정확도 79.1%) | 2.69 / 2.59 / 2.97 | **+1.14** [0.83, 1.43] **이득** | **+1.10** [0.70, 1.46] **이득** |
| B = v3.1 (HPS3, 기준선) | 1.87 / 1.22 / 1.74 | — | — |
| O = Affogato (Espresso-3D 점별 재구현, 기준선) | 1.97 / 1.51 / 1.48 | — | — |

- 강제 aIoU(정답 물체 강제, H238) vs B: +2.80 [2.25, 3.36] 이득. 학습 조합 장면 aIoU: vs B +3.19, vs O +2.64 이득.
- N-acc(기권 정확도, H238 음성 장면): Ours 81.4, B 85.2, O 75.2. 반대로 처음 보는 짝 양성 장면에서 "없다"고 하는 거짓 기권은 Ours 70%로 Affogato 61%보다 많다(이득은 부위 쪽에서 나옴).
- 절대값이 낮은 이유: 처음 보는 조합 + 같은 affordance 경쟁 물체 + 음성 장면이 섞인 어려운 설정이다. 같은 unseen 모델의 학습 조합(seen pairs) 장면 aIoU는 13.86 / 13.54 / 13.79다.

### 주요 결과 2 — LASO 공식 단일 물체(single-object) 프로토콜, test 2,416 질의(Question0), 시드 1개
출처: [`analysis/ours/v1/single/FAIR_PLAN.md`](analysis/ours/v1/single/FAIR_PLAN.md) §5–6. 같은 v1 구조를 LASO 단일 물체·명시 질문(Question1~14)으로 학습한 런(`--single 1 --qset laso`). IoU(공식) = LASO `eval_lyc.py` 정의 = aIoU.

| 방법 | seen IoU | unseen IoU | 비고 |
|---|---|---|---|
| **Ours v1** (Qwen3-8B few-shot 라벨) | **20.15** | **18.47** | AUC 83.43 / 82.60, SIM 0.587 / 0.571, MAE 0.106 / 0.110 |
| PointRefer (LASO, CVPR24) | 20.8 | 14.6 | 논문 보고값 |
| Espresso-3D, Affogato 사전학습 없음 / 있음 | 20.4 / 21.9 | 18.7 / 20.8 | 논문 보고값 (Affogato arXiv 2506.12009 v2 표 2) |
| GEAL (CVPR25) | 22.0 | 16.7 | 논문 보고값 |
| GLANCE (ICCV25) | 23.3 | 18.7 | 논문 보고값 |
| BridgeAfford | 23.7 | 21.8 | 논문 보고값 |

- 시드 1개뿐이라 판정하지 않는다(s1·s2는 `colab/jobs_laso1.txt`에 남아 있음).

### 참고 — 맞닿은·쌓인 물체 장면 (정답 물체 분할 없이, 시드 1개, 판정 안 함)
물체를 붙여 쌓은 장면 500개에서 정답 분할 대신 장면 전체 PartField 특징의 Ward 나무로 장면을 쪼개면(K는 장면 최대 점 확률로 고름, 정답 사용 없음) 장면 aIoU가 Ours 8.74 → 6.62, Affogato 7.13 → 6.23이다. 이 실행의 코드·결과는 이 저장소에 없다(작업 기록 `stacked/RESULT_ward.md`).

## 구조

```
multiobj-affordance/
├── src/                 학습·평가·캐시 코드 (상대 import 유지)
│   ├── hps.py           공통: 데이터 스트림, Ward 나무 캐시 읽기, v3.1(HPS3) Stage A, 점별 기준선(pp), train/eval
│   ├── hps_aff.py       ★ v1(F) 모델: 분해 부위 헤드 + AFF_ORACLE 라벨 공급 + LASO 단일 물체판(--single 1 --qset laso)
│   ├── eval_multi_v2.py ★ LASO-Multi 의도판 v2 시험 장면 만들기(build)·평가(eval)·요약(summ)
│   ├── cache_tree.py    ★ LASO 물체별 PartField 특징 + Ward 나무 캐시
│   ├── espresso/        laso_multi.py(다물체 장면 생성기), data.py(LASO, held-out 정의), model.py(PartField·Recap-CLIP), metrics.py
│   └── text_cache.py, build_text_cache.py   Qwen3-Embedding-8B 문장 특징 캐시 (few-shot 예시 검색)
├── colab/               Colab VM 스크립트: vm_setup.sh(준비), vm_affactor.sh + jobs_af.txt(v1 F 6런), vm_laso1.sh + jobs_laso1.txt(단일 물체판)
├── scripts/             fetch_partfield.sh, download_ckpt.sh
├── analysis/
│   ├── ours/v1/         RESULT.md, judge_v1.py, open_llm.py, open_llm_fs_map.json(라벨 맵), fs/(LLM 리더), eval/(v1 평가 CSV), out/(판정·라벨 정확도), single/(LASO 단일 물체판)
│   ├── eval_fix/        judge_v2.py, new_subset_qids.json(H238 목록), test_queries_v2.json·sentences_v2_for_qwen.json(시험 문장), eval/(B·O 기준선 unseen 평가 CSV)
│   └── multiobj/        intent_queries_final.json (의도 문장)
├── results/README.md    결과 파일 색인
├── report/              index.html(해설 페이지) + fig/(PNG·PDF) + 그림 스크립트
└── docs/heldout_pairs.md  처음 보는 15조합 정의, 시험 문장 파일
```

평가 CSV(장면별 행)는 용량 때문에 `*.csv.gz`로 넣었다. 판정 스크립트를 돌리기 전에 푼다: `find analysis -name '*.csv.gz' -exec gunzip -k {} +`

## 재현 절차

모든 명령은 저장소 루트에서 실행한다. GPU 1개(원래: 학습 = Colab GPU VM, 평가·LLM 라벨 = RTX 3060 12GB)를 가정한다.

### 0. 경로 맞추기 (필수)
코드에는 원래 작업 경로가 박혀 있다(아래 "환경 변수와 경로" 표). 가장 간단한 방법은 두 접두어를 이 저장소로 바꾸는 것이다.
그러면 `data/`, `pretrained/`, `runs_*/`, `.venv/`가 저장소 루트 아래, 분석 파일이 `analysis/` 아래에 놓인다.
```bash
grep -rlI "/home/super/capstone/아포던스" src analysis colab scripts report | xargs sed -i "s#/home/super/capstone/아포던스#$PWD#g"
grep -rlI "/home/super/capstone/3DV/analysis" src analysis colab scripts report | xargs sed -i "s#/home/super/capstone/3DV/analysis#$PWD/analysis#g"
```

### 1. 환경
```bash
python3.12 -m venv .venv            # 원래: uv 0.12.19, CPython 3.12.14
.venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
bash scripts/fetch_partfield.sh     # PartField 모델 코드 → src/partfield (아래 설명)
```
- **PartField 코드는 이 저장소에 없다**(NVIDIA License, 비상업 연구용). `scripts/fetch_partfield.sh`가 공식 저장소 <https://github.com/nv-tlabs/PartField>(커밋 `373025d`)를 받아 `partfield/model/`만 `src/partfield/`에 놓는다. 그리고 원래 작업본과 같게 두 가지를 고친다: `torch_scatter.scatter_mean`을 순수 PyTorch(scatter_add)로 바꾸고, 쓰지 않는 `dnnlib_util` import를 뺀다. 결과는 원래 `src/partfield`와 파일 단위로 같다(확인함). 코드가 쓰는 것은 `partfield.model.PVCNN.encoder_pc.TriPlanePC2Encoder`, `partfield.model.triplane.TriplaneTransformer`다(`src/espresso/model.py`).

### 2. 데이터와 사전학습 가중치
```bash
mkdir -p pretrained data/LASO
# PartField Objaverse 체크포인트 (PartField README의 공식 링크)
curl -L -o pretrained/partfield_objaverse.ckpt https://huggingface.co/mikaelaangel/partfield-ckpt/resolve/main/model_objaverse.ckpt
# LASO 공식 데이터 (Google Drive; .zip 이름이지만 실제로는 tar.gz)
.venv/bin/gdown 1P4CwQeSALtUOgzhg1ILCiKovE-tcXlSu -O data/LASO_dataset.zip && tar xzf data/LASO_dataset.zip -C data/LASO
ls data/LASO/LASO_dataset   # Affordance-Question.csv anno_{train,val,test}.pkl objects_{train,val,test}.pkl
# Recap-CLIP 텍스트 타워 (HF 캐시로 받음)
.venv/bin/python -c "import open_clip; open_clip.create_model_and_transforms('hf-hub:UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP')"
```
Affogato-750K 데이터는 v1에 필요 없다(O 기준선 재현에만 쓰며, 그 코드는 이 저장소에 없다).

### 3. PartField 특징 + Ward 나무 캐시
```bash
export LASO_ROOT=$PWD/data/LASO/LASO_dataset PF_CKPT=$PWD/pretrained/partfield_objaverse.ckpt TREE_CACHE=$PWD/runs_multi/cache
PF_BS=32 .venv/bin/python src/cache_tree.py runs_multi/cache train val test
```
출력: `feats_<split>.npy`(fp16, train 약 12GB / val 0.9GB / test 1.8GB), `perm_<split>.npy`, `nodes_<split>.npz`(크기 ≥ 16점 노드), `sids_<split>.json`.

### 4. LASO-Multi 의도판 시험 장면
장면 생성기는 `src/espresso/laso_multi.py`(`LasoMulti`, `LasoMultiIntent`)다. 학습 장면은 학습 중에 매번 무작위로 만들고, 시험 장면은 문장마다 양성 8 + 음성 2로 고정한다.
```bash
.venv/bin/python src/eval_multi_v2.py build analysis/eval_fix/test_queries_v2.json runs_multi/test_scenes_intent_v2_s0.pkl --seed 0 --pos 8 --neg 2
```
출력 약 663MB. `eval_multi_v2.py`는 기본 장면 경로로 `runs_multi/test_scenes_intent_v2_s0.pkl`을 쓴다. 처음 보는 15조합 정의는 [`docs/heldout_pairs.md`](docs/heldout_pairs.md).

### 5. v1 학습 (F 체크포인트, 6런 = {unseen, seen} × 시드 {0,1,2})
```bash
export LASO_ROOT=$PWD/data/LASO/LASO_dataset PF_CKPT=$PWD/pretrained/partfield_objaverse.ckpt TREE_CACHE=$PWD/runs_multi/cache \
       INTENT_Q=$PWD/analysis/multiobj/intent_queries_final.json
unset TEXT_CACHE AFF_TEXT_CACHE AFF_ORACLE AFF_LLM_MAP
.venv/bin/python src/hps_aff.py train --arch aff --enc obj --setting unseen --seed 0 --out runs_af_vm/F_unseen_s0 \
  --steps 8000 --bs 32 --accum 1 --lr 2e-4 --text_lr 0.0 --wd 0.01 --layers 4 --gamma 2.0 --lam_map 1.0 \
  --neg_frac 0.2 --k1 0.2 --lam_aff 1.0 --eval_every 1000 --workers 3
```
- 인자는 `runs_af_vm/F_unseen_s0/args.json` 그대로다(기본값과 같음). 원래 Colab VM에서는 `colab/vm_setup.sh`로 준비한 뒤 `colab/vm_affactor.sh colab/jobs_af.txt 3`으로 6런을 3개씩 병렬로 돌렸고, 런당 약 111분 걸렸다(status.json). 출력: `<out>/ckpt/best.pt`(val aIoU 최고), `args.json`, `train_log.jsonl`, `val_log.jsonl`.
- 학습 때 p(a|q)는 Recap-CLIP pooled 위 MLP이고, 손실에 CE(p(a|q), 질의 affordance)가 들어간다. 외부 LLM 라벨은 **시험 때만** 넣는다(재학습 없음).
- 학습된 체크포인트는 Release에서 받을 수 있다: `bash scripts/download_ckpt.sh`.

### 6. LLM affordance 라벨 (문장 → 18종 중 하나)
라벨 맵 `analysis/ours/v1/open_llm_fs_map.json`(`{문장: affordance}`, 672문장)은 이미 들어 있다. 다시 만들 때만 아래를 돌린다. 설정 선택 기록은 `analysis/ours/v1/fs/CHOICE.md`.
```bash
pip install --target analysis/ours/v1/.pylib bitsandbytes==0.50.2 accelerate==1.16.0   # 원래 .venv를 건드리지 않으려고 따로 둠
# 선행: fs/common.py가 읽는 문장 특징 — analysis/ours/v1/fs/emb.pt(fs/embed.py),
#       Qwen3-Embedding-8B pooled 캐시 runs_af_vm/textcache/text_train.pt, runs_pg_vm/textcache_v2/text_test_v2.pt (src/build_text_cache.py)
.venv/bin/python src/build_text_cache.py analysis/multiobj/intent_queries_final.json data/LASO/LASO_dataset/Affordance-Question.csv runs_af_vm/textcache
(cd analysis/ours/v1/fs && ../../../../.venv/bin/python embed.py)
PYTHONPATH=analysis/ours/v1/.pylib .venv/bin/python analysis/ours/v1/fs/fs_llm.py run r16c2 analysis/ours/v1/fs/run_r16c2.json
.venv/bin/python -c "import json; r=json.load(open('analysis/ours/v1/fs/run_r16c2.json'))['res']['r16c2']; json.dump({q: v['pred'] for q, v in r.items()}, open('analysis/ours/v1/open_llm_fs_map.json','w'), ensure_ascii=False)"
.venv/bin/python analysis/ours/v1/fs/llm_acc_fs.py analysis/ours/v1/open_llm_fs_map.json analysis/ours/v1/out/llm_acc_fs.json   # 라벨 정확도
```
(위 변환은 들어 있는 `run_r16c2.json` → `open_llm_fs_map.json`이 정확히 같음을 확인했다: 672문장.)

### 7. 평가 (F 체크포인트 + 외부 라벨 원-핫, `AFF_ORACLE=llm`)
```bash
export TREE_CACHE=$PWD/runs_multi/cache INTENT_Q=$PWD/analysis/multiobj/intent_queries_final.json DEV=cuda THREADS=4
export AFF_ORACLE=llm AFF_LLM_MAP=$PWD/analysis/ours/v1/open_llm_fs_map.json
for s in 0 1 2; do
  (cd src && ../.venv/bin/python eval_multi_v2.py eval ../runs_af_vm/F_unseen_s$s/ckpt/best.pt ../analysis/ours/v1/eval/V1openfs_unseen_s$s.csv)
done
```
- 원래 스크립트: `analysis/ours/v1/fs/run_eval_fs.sh unseen`.
- 출력 CSV(장면별 aiou, aiou_t, forced, objok, leak, pmax)와 요약 JSON. `AFF_ORACLE=1`이면 정답 라벨(진단용), 설정하지 않으면 모델 자신의 p(a|q).

### 8. 판정
```bash
find analysis -name '*.csv.gz' -exec gunzip -k {} +
.venv/bin/python analysis/ours/v1/judge_v1.py      # → analysis/ours/v1/out/judge_v1_openfs.json (RESULT.md §2 표)
```
`judge_v1.py`는 `eval_fix/judge_v2.py`와 같은 계산(같은 `agg`·`cluster_boot`·`PARTS`, 부트스트랩 시드 고정)이고, B/O 기준 CSV(`analysis/eval_fix/eval/`)와 v1 CSV(`analysis/ours/v1/eval/`)를 읽는다. 들어 있는 JSON은 이 명령으로 다시 만든 것과 같다(확인함).

### 9. LASO 공식 단일 물체 프로토콜
```bash
export LASO_ROOT=$PWD/data/LASO/LASO_dataset PF_CKPT=$PWD/pretrained/partfield_objaverse.ckpt TREE_CACHE=$PWD/runs_multi/cache
unset INTENT_Q TEXT_CACHE AFF_TEXT_CACHE AFF_ORACLE AFF_LLM_MAP
.venv/bin/python src/hps_aff.py train --arch aff --setting seen --out runs_laso1/LASO1_seen_s0 --seed 0 --workers 3 --single 1 --qset laso
# 평가(Qwen3-8B few-shot 라벨) — analysis/ours/v1/single/laso1/run_local.sh 의 evalrun 과 같음
W="import sys,runpy; sys.path.insert(0,'$PWD/src'); import hps_aff; f=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(f, run_name='__main__')"
AFF_ORACLE=llm AFF_LLM_MAP=$PWD/analysis/ours/v1/single/map_open.json DEV=cuda \
  .venv/bin/python -c "$W" analysis/ours/v1/single/laso1/eval_laso1.py analysis/ours/v1/single/laso1/eval/open_LASO1_seen_s0.csv runs_laso1/LASO1_seen_s0/ckpt/best.pt
.venv/bin/python analysis/ours/v1/single/laso1/table.py      # FAIR_PLAN §6 표
```
- `--single 1`: 장면 = 물체 1개, 음성 없음. `--qset laso`: 학습 질의 = LASO Question1~14 무작위, 검증 = LASO val 1,215개 Question0(공식 best 선택과 같음). 나머지 인자는 v1 기본값.
- `eval_laso1.py`는 LASO 공식 평가 코드 `eval_lyc.py`(PointRefer 저장소 `code/eval_lyc.py`)의 함수 본문을 ast로 읽어 실행한다. 이 파일은 저장소에 없으니 PointRefer/LASO 공식 저장소에서 받아 `LYC` 경로(`baselines/pointrefer/code/eval_lyc.py`)에 둔다.
- 라벨 맵: `analysis/ours/v1/single/map_open.json`(Qwen3-8B few-shot, `fs_run_laso.py`). 문장 = `laso_q0_test.json`(58조합 Question0).

## 환경 변수와 경로

| 이름 | 쓰는 곳 | 기본값(원래 경로) | 뜻 |
|---|---|---|---|
| `LASO_ROOT` | hps.py, cache_tree.py | `/home/super/capstone/아포던스/data/LASO/LASO_dataset` | LASO 데이터 폴더 |
| `PF_CKPT` | hps.py, cache_tree.py | `/home/super/capstone/아포던스/pretrained/partfield_objaverse.ckpt` | PartField 체크포인트 |
| `TREE_CACHE` | hps.py, eval_multi_v2.py(setdefault), eval_laso1.py | `/home/super/capstone/아포던스/runs_multi/cache` | PartField 특징·Ward 나무 캐시 |
| `INTENT_Q` | hps.py (학습·val 장면) | 빈 값 = LASO 명시 질문판 | 의도 문장 파일. v1 학습은 `analysis/multiobj/intent_queries_final.json` |
| `AFF_ORACLE` | hps_aff.py | 없음(모델 p(a\|q)) | `llm` = `AFF_LLM_MAP` 라벨 원-핫, `1` = 정답 라벨 원-핫 (평가 전용) |
| `AFF_LLM_MAP` | hps_aff.py | 없음 | `{문장: affordance}` JSON (v1: `analysis/ours/v1/open_llm_fs_map.json`) |
| `AFF_TEXT_CACHE` | hps_aff.py | 없음 | 선택: p(a\|q) 입력만 Qwen 문장 캐시 (v1은 비움) |
| `TEXT_CACHE` | hps.py | 없음 | 선택: 문장 부호기를 Qwen 캐시로 (v1은 비움) |
| `AFF_INIT` | hps.py (`--arch pp`, O 기준선) | `/home/super/capstone/아포던스/runs/pretrain_affogato/ckpt/final.pt` | Espresso-3D Affogato 사전학습 가중치 (v1에는 쓰이지 않음) |
| `DEV` | eval_multi_v2.py(기본 cpu) | | 평가 장치 |
| `THREADS` | eval_multi_v2.py, eval_laso1.py | 6 / 4 | CPU 스레드 |
| `NODE_MIN` | cache_tree.py | 16 | 나무 노드 최소 점 수 |

코드에 박힌 절대 경로(환경 변수로 못 바꿈, 0단계의 sed로 바꿈):
| 파일 | 경로 |
|---|---|
| `src/eval_multi_v2.py` | `R = /home/super/capstone/아포던스` (`R/data/LASO/LASO_dataset`, `R/runs_multi/test_scenes_intent_v2_s0.pkl`), `INTENT_FINAL = /home/super/capstone/3DV/analysis/multiobj/intent_queries_final.json` |
| `analysis/ours/v1/judge_v1.py`, `analysis/eval_fix/judge_v2.py` | `sys.path`에 `.../아포던스/src`, 평가 CSV 경로 `H = /home/super/capstone/3DV/analysis` |
| `analysis/ours/v1/fs/*.py`, `open_llm.py`, `single/fs_run_laso.py` | `.../3DV/analysis/{ours/v1/fs/emb.pt, eval_fix/*.json}`, `.../아포던스/runs_af_vm/textcache/text_train.pt`, `.../아포던스/runs_pg_vm/textcache{,_v2}/text_test{,_v2}.pt` |
| `analysis/ours/v1/fs/*.sh`, `single/laso1/*` | `.../아포던스/.venv/bin/python`, `.../아포던스/runs_af_vm/F_*`, `.../아포던스/runs_laso1/*`, `.../아포던스/baselines/pointrefer/code/eval_lyc.py` |
| `report/*.py` | `.../아포던스/{src, runs_multi/cache, runs_af_vm/F_unseen_s0}`, 렌더 중간물 `report/_render*/`(저장소에 없음) |
| `colab/*.sh` | VM 경로 `/content/aff/...` |

## 한계
- **절대 성능이 낮다**: H238 장면 aIoU는 3점 안팎이다. 이득은 기준선 대비 상대 비교다.
- **부위 판별이 병목**: 처음 보는 조합의 부위 지도가 가장 큰 손실원이다. LASO 단일 물체 unseen의 보류 15조합 IoU는 12.56이다.
- **동작 어휘가 LASO 18종으로 닫혀 있다**: 18종 밖의 affordance는 표현하지 못한다.
- **거짓 기권이 남는다(고치지 못함)**: v1은 기권 경로(Stage A)를 바꾸지 않았다. 처음 보는 짝 양성 장면의 거짓 기권은 70%로 Affogato(61%)보다 많고, N-acc도 B보다 낮다(H238: 81.4 vs 85.2).
- **물체 분할이 주어진다고 가정**한다(CompassAD와 같은 가정). 맞닿은·쌓인 장면에서 분할 없이 Ward로 쪼개면 장면 aIoU가 8.74 → 6.62로 내려간다(위 참고, 시드 1개).
- **Affogato(O) 재구현은 논문값보다 약하다**(단일 물체에서 2.4–3.2점 낮음).
- **단일 물체 LASO 공정 비교는 시드 1개**라 판정하지 않았다. 다물체 v1은 unseen 설정만 평가했다.
- **라벨 리더의 예시 출처**: 의도 문장(학습·시험)은 LLM으로 생성·검수했고, few-shot 예시는 그 학습 문장이다(시험 문장은 예시로 쓰지 않음).
- **B·O 기준선은 평가 CSV만 들어 있다**: 판정은 다시 계산할 수 있지만, 기준선 학습 스크립트·체크포인트는 이 저장소에 없다.

## 체크포인트
GitHub Release [`v1-ckpt`](https://github.com/LHC0312/multiobj-affordance/releases/tag/v1-ckpt): `F_{unseen,seen}_s{0,1,2}_best.pt`(v1 F, 각 약 34MB) + `LASO1_{seen,unseen}_s0_best.pt`(단일 물체판), 각 런의 `*_args.json`·`*_status.json`, `SHA256SUMS`.
`bash scripts/download_ckpt.sh`가 받아서 `runs_af_vm/<RUN>/ckpt/best.pt` + `runs_af_vm/<RUN>/args.json` 배치로 놓는다(`hps.load_for_eval`이 `ckpt/../args.json`을 읽음).

## 라이선스·출처
- PartField 코드·가중치: NVIDIA License(비상업 연구용), 이 저장소에 포함하지 않음.
- LASO 데이터·평가 정의: LASO(Li et al., CVPR 2024) 공식 배포. Recap-CLIP: UCSC-VLAA. Qwen3-8B, Qwen3-Embedding-8B: Qwen.
