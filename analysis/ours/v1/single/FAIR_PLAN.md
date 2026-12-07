# Ours v1 — LASO 공식 단일 물체(single-object) 공정 비교

목적: v1(F 구조 + 시험 시 Qwen3-8B few-shot affordance 라벨)을 LASO 공식 단일 물체 규약으로 학습·평가해, LASO/PointRefer·GEAL·GLANCE·BridgeAfford와 같은 표에 놓는다. 학습 데이터·질문·검증 집합을 모두 LASO 공식과 맞춘다.

## 1. 규약 사실

| 항목 | 사실 | 근거 |
|---|---|---|
| 분할 | train 16,120 / val 1,215 / test 2,416 (`anno_{split}.pkl`, 58조합, 23범주, 18 affordance) | LASO 데이터 계수 |
| seen/unseen | unseen = train에서 15개 (물체, affordance) 조합 제외 → 11,558(논문 수와 일치). **val·test는 seen/unseen 공통**(LASO §5.2) | `src/espresso/data.py` LASO_UNSEEN_REMOVED |
| 질문 | 학습: `Question{randint(1,15)}` = Question1~14 무작위. val/test: Question0 고정 | 공식 `pointrefer/code/data_utils/shapenetpart.py`, `LasoMulti.question`도 같다 |
| 지표 정의 | 표본마다 IoU를 임계값 20개(linspace(0,1,20), 예측 ≥ th, 정답 ≥ 0.5 이진화)에서 평균, ROC-AUC, SIM, MAE. 전체 = 표본 합/표본 수 | 공식 `pointrefer/code/eval_lyc.py` |
| 이름 | 공식 코드는 "IOU", LASO 논문 표는 mIoU, GEAL·BridgeAfford는 **aIoU**로 부른다. 같은 양이다(GEAL·BridgeAfford 표의 PointRefer 행 20.8/14.6이 LASO 보고값과 같음) | arXiv 2610.21918 §4.1·표 1, arXiv 2412.09511 표 2 |
| 우리 sample_metrics | 공식 함수와 정의가 같다. LASO val·test에 정답이 빈 표본 0개 → nanmean = 합/개수 | `laso1/eval_laso1.py`가 두 계산을 함께 내고 소수점까지 같음 |

**대응 관계**: `IoU_official` = `aIoU_ours` ↔ LASO 표의 mIoU(IOU), GEAL·GLANCE·BridgeAfford의 aIoU. AUC는 %, SIM·MAE는 비율.

## 2. 학습 모드 (플래그)

- `src/hps_aff.py --single 1 --qset laso`(둘은 함께만 허용). 켜면 `use_laso1()`이 hps의 `SceneStream`·`val_scenes`·`quick_metrics`를 바꾼다.
  - 학습 스트림 `SingleStream`: `LasoMulti(ROOT, train, setting).sample(i, rng, negative=False, single=True)` — 물체 1개, 음성 없음, 질문 Question1~14 무작위, unseen은 15조합 제외(11,558). INTENT_Q는 무시.
  - 검증 `val_scenes_single`: LASO **val** 1,215개 전부, Question0, 단일 물체. best.pt = val aIoU 최고(공식 train.py와 같은 선택). test는 학습 중 쓰지 않는다.
  - 모델·손실·8000 step·bs32·lr 2e-4·wd 0.01·eval_every 1000 등은 v1 F와 같다. 바뀌는 것은 데이터 스트림·검증 집합뿐.
- 플래그를 끄면 `single`·`qset`를 args에서 지워 args.json이 v1과 같고, 덮어쓰기도 일어나지 않는다.
- **동일성 확인** (`laso1/check_identical.py`, CPU): v1 F_unseen_s0 인자 그대로, `H.train` 대신 args·첫 배치 2개(모든 텐서 md5 + 질문)·val 장면·초기 모델 state_dict md5를 덤프. 플래그 추가 전 vs 후 `ident_orig.json` = `ident_new.json` = `ident_orig2.json`(바이트 동일). 같은 PYTHONHASHSEED에서만 바이트 동일하므로 실행은 PYTHONHASHSEED=0으로 고정. 새 모드 덤프는 `ident_laso1.json`.

## 3. 명령

로컬(한 번에 학습 하나, 평가는 CPU):
```
cd analysis/ours/v1/single/laso1
setsid -f bash run_local.sh LASO1_seen_s0:seen:0 LASO1_unseen_s0:unseen:0 > run_local.out 2>&1 < /dev/null
# 출력: runs_laso1/<N>/, 평가: laso1/eval/{open,model}_<N>.json
```
VM:
```
setsid -f bash /content/aff/colab/vm_laso1.sh /content/aff/colab/jobs_laso1.txt 2 > /content/aff/vm_laso1.out 2>&1 < /dev/null
```
평가 단독(한 체크포인트):
```
W="import sys,runpy; sys.path.insert(0,'src'); import hps_aff; f=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(f, run_name='__main__')"
AFF_ORACLE=llm AFF_LLM_MAP=analysis/ours/v1/single/map_open.json DEV=cpu .venv/bin/python -c "$W" analysis/ours/v1/single/laso1/eval_laso1.py OUT.csv runs_laso1/N/ckpt/best.pt
# 모델 자신의 p(a|q)(외부 라벨 없음): AFF_ORACLE를 설정하지 않음
```
라벨: Qwen3-8B 4비트 few-shot r16c2(다물체 v1과 같은 리더, 예시 = 의도 학습 문장 588; `fs_run_laso.py` → `map_open.json`, 원시 출력 `map_open_raw.json`, 로그 `qwen.log`). 문장 = `laso_q0_test.json`(58조합 Question0). 라벨 정확도(`label_acc.py` → `label_acc.json`): 58문장 중 52 정답(89.7%), 표본 가중 95.0%, 보류 15조합 문장 80.0%.

## 4. 아직 같지 않은 것

1. **시험 시 외부 LLM 라벨**: v1은 p(a|q) 자리에 외부 LLM이 문장에서 읽은 affordance 원-핫을 넣는다. 방법의 일부(문장 → affordance 읽기를 LLM에 맡김)로 밝힌다.
2. **학습량**: 8000 step × bs32 = 256k 표본(seen 약 16 epoch, unseen 약 22 epoch). 공식 PointRefer는 bs16 50 epoch. v1 F와 같게 두었다.
3. **입력 특징**: PartField(Objaverse 사전학습) 부위 나무 노드와 Recap-CLIP 문장 부호기. 다른 논문의 백본·사전학습과 다르다.
4. **시드**: s0 하나만 돌렸다(s1·s2는 `colab/jobs_laso1.txt`). 판정하지 않는다.
5. **voting**: 공식 평가는 3회 투표 평균이지만 우리 모델은 결정적이라 1회와 같다.

## 5. 참고값 (논문 보고값, LASO test 2,416, Question0)

| 방법 | Seen aIoU | AUC | SIM | MAE | Unseen aIoU | AUC | SIM | MAE | 출처 |
|---|---|---|---|---|---|---|---|---|---|
| PointRefer (LASO, CVPR24) | 20.8 | 87.3 | 0.629 | 0.093 | 14.6 | 80.2 | 0.507 | 0.119 | BridgeAfford 표 1 |
| GEAL (CVPR25) | 22.0 | 86.7 | 0.634 | 0.092 | 16.7 | 80.9 | 0.567 | 0.106 | GEAL 표 2 |
| GLANCE (ICCV25) | 23.3 | 88.1 | 0.632 | 0.089 | 18.7 | 81.7 | 0.532 | 0.112 | BridgeAfford 표 1 |
| BridgeAfford | 23.7 | 86.8 | 0.646 | 0.086 | 21.8 | 83.0 | 0.597 | 0.099 | BridgeAfford 표 1 |

## 6. 결과

`laso1/table.py`로 `laso1/eval/*.json`에서 만든다. IoU(공식) = aIoU(ours)이고 소수점까지 같다. 보류 15조합(766개)과 학습 조합(1,650개)은 seen 설정에서도 같은 기준으로 나눈 값이다(seen에서는 둘 다 학습에 있음).

| run | 라벨 | n | IoU(공식) | AUC | SIM | MAE | 보류 15조합 IoU (766) | 학습 조합 IoU (1,650) |
|---|---|---|---|---|---|---|---|---|
| LASO1_seen_s0 | **open (Qwen3-8B few-shot)** | 2416 | **20.15** | 83.43 | 0.587 | 0.106 | 18.43 | 20.95 |
| LASO1_seen_s0 | model (자기 p(a\|q), 외부 라벨 없음) | 2416 | 20.05 | 83.05 | 0.583 | 0.107 | 19.15 | 20.47 |
| LASO1_unseen_s0 | **open (Qwen3-8B few-shot)** | 2416 | **18.47** | 82.60 | 0.571 | 0.110 | 12.56 | 21.21 |
| LASO1_unseen_s0 | model (자기 p(a\|q), 외부 라벨 없음) | 2416 | 19.11 | 80.00 | 0.569 | 0.116 | 14.60 | 21.20 |

- Seen(시드 1개): v1-open 20.15는 PointRefer 20.8보다 0.65 낮고, GEAL 22.0, GLANCE 23.3, BridgeAfford 23.7보다 낮다.
- Unseen(시드 1개): v1-open 18.47은 PointRefer 14.6, GEAL 16.7보다 높고 GLANCE 18.7, BridgeAfford 21.8보다 낮다.
- unseen의 보류 15조합에서는 외부 라벨 원-핫이 자기 p(a|q)보다 IoU가 낮다(12.56 vs 14.60). LASO Question0 문장은 affordance를 거의 직접 말하므로 라벨 읽기보다 보류 조합의 부위 지도(z_{i,a})가 병목이다.
- 시드가 1개뿐이라 판정하지 않는다.
