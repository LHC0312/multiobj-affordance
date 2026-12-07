# Ours v1 결과

v1 = F 체크포인트(문장 없는 노드 부호기 × 범주 공유 affordance 판별기, Stage A는 v3.1 그대로) + 시험 때 p(a|q) 자리에 **Qwen3-8B few-shot affordance 라벨** 원-핫. 재학습 없음.
수치 출처: `out/llm_acc_fs.json`(라벨 정확도), `fs/cv.json`·`fs/CHOICE.md`(리더 설정 선택), `out/judge_v1_openfs.json`(판정, `judge_v1.py`).

## 1. LLM 리더 (문장 → 18종 affordance 중 하나)
Qwen3-8B 공식 가중치, NF4 4비트(bitsandbytes), 생각 모드 끔, 제약 디코딩(constrained decoding, 18 라벨 로그우도 최댓값), 시스템 프롬프트 p5(`open_llm.py`의 SYS).
예시 = **학습 문장만**: 학습 문장 588(intent_queries_final split=train 중 학습 조합만; 처음 보는 15조합의 학습 문장 197과 시험 문장은 쓰지 않음). 코드 `fs/`.

### 1.1 설정 선택: 학습-검증(학습 조합 43개 단위 5겹; 검증 겹 문장의 예시는 나머지 겹에서만), 조합 macro %
적격 = 정답 라벨이 나머지 겹에 있는 조합(28조합 382문장). 시험 15조합은 라벨이 모두 학습에 있으므로 적격 기준으로 고른다.
| 설정 | 전체 | 적격 |
|---|---|---|
| zs (예시 없음) | 77.5 | 82.3 |
| r8: Qwen3-Embedding-8B 최근접 8개 | 78.3 | 85.9 |
| r16: 최근접 16개 | 77.4 | 85.8 |
| **r16c2: 최근접 16개, 조합당 최대 2개** | 79.5 | **87.5** |
| fx2: 라벨마다 중심 근처 2개 고정 | 84.0 | 85.8 |
| kNN k=20 단독 / LogReg 단독 | 27.7 / 44.9 | 42.6 / 68.9 |
| 투표 최고(r8 + LogReg, w=2) | 72.4 | 87.6 |
선택(시험 문장 측정 전 `fs/CHOICE.md`에 기록): r16c2, 투표 없음(투표 이득 +0.1 < 1점).

### 1.2 시험 문장 정확도 (선택 설정으로 한 번만 측정), 조합 macro %
| 칸 | 문장 수 | Qwen3-8B few-shot r16c2 |
|---|---|---|
| 처음 보는 15조합, 새 문장 (H238) | 238 | **79.1** |
| 아는 범주 8, 새 문장 | 131 | 67.4 |
| 새 범주 7, 새 문장 | 107 | 92.5 |
| 처음 보는 15조합, v2 전체 | 300 | 77.0 |
| 아는 범주 8, v2 전체 | 160 | 65.6 |
| 새 범주 7, v2 전체 | 140 | 90.0 |
| 학습 조합(시험 문장) | 192 | 85.6 |
| val(옛 시험) 문장 | 254 | 82.0 |
- 남은 큰 오류(v2 전체 20문장 중 정답 수): vase|wrap_grasp 4(grasp 12), table|move 6(grasp 6, lift 4), vase|contain 11(support 6), scissors|grasp 12(cut 8). 나머지 11조합은 15~20.
- 672문장(`eval_fix/sentences_v2_for_qwen.json`) 모두 라벨 안 출력. 맵 = `open_llm_fs_map.json`(원시 출력 `fs/run_r16c2.json`).

## 2. 판정 (judge_v2 규칙: Δ > max(2×기준 SD, 1.0) ∧ 시드 짝 3개 양수 ∧ 문장 군집 95% 하한 > 0)
unseen 설정 3시드, 조합 macro. 평가 `fs/run_eval_fs.sh unseen` → `eval/V1openfs_unseen_s*.csv`. 기준선 CSV `eval_fix/eval/{B,O}_unseen_s*.csv`. O가 낀 비교는 강제 aIoU 대신 aiou_t.

### 주 판정: 처음 보는 15조합 새 문장 238 (H238), 장면 aIoU
| 비교 | 팔 s0/s1/s2 | 기준 | Δ [군집 95%] | 판정 |
|---|---|---|---|---|
| **v1 vs B (v3.1)** | 2.69 / 2.59 / 2.97 | 1.87 / 1.22 / 1.74 | **+1.14** [0.83, 1.43] | **이득** |
| **v1 vs O (Affogato)** | 〃 | 1.97 / 1.51 / 1.48 | **+1.10** [0.70, 1.46] | **이득** |

### 함께 보는 것 (unseen)
| 비교 | 지표·부분 | Δ | 95% 구간 | 판정 |
|---|---|---|---|---|
| v1 vs B | 강제 aIoU, H238 | +2.80 | [2.25, 3.36] | 이득 |
| v1 vs B | 장면 / 강제, v2 전체 300 | +1.02 / +2.63 | [0.74, 1.29] / [2.13, 3.19] | 이득 / 이득 |
| v1 vs B | 학습 조합 장면 aIoU | +3.19 | [2.65, 3.72] | 이득 |
| v1 vs O | aiou_t, H238 | +0.89 | [0.46, 1.29] | 차이 없음 |
| v1 vs O | 장면 / aiou_t, v2 전체 300 | +0.94 / +0.73 | [0.59, 1.31] / [0.38, 1.13] | 차이 없음 / 차이 없음 |
| v1 vs O | 학습 조합 장면 aIoU | +2.64 | [1.90, 3.43] | 이득 |

### N-acc (기권 정확도, H238 음성 장면 pmax<0.5, %, 시드별 → 평균; 판정 대상 아님)
| 팔 | s0 / s1 / s2 | 평균 |
|---|---|---|
| v1 | 79.8 / 83.8 / 80.5 | 81.4 |
| B (v3.1) | 84.7 / 88.0 / 82.8 | 85.2 |
| O (Affogato) | 73.5 / 75.0 / 77.1 | 75.2 |
v1은 기권 경로(Stage A)를 바꾸지 않으므로 N-acc는 B보다 낮다.

## 3. 요약
- 학습 문장 few-shot만 쓴 오픈 모델 라벨(H238 정확도 79.1%)로 v1이 주 지표에서 v3.1(+1.14)과 Affogato(+1.10)를 모두 **이득**으로 넘는다. 강제 aIoU와 학습 조합도 이득이다.
- Affogato 대비 aiou_t와 v2 전체 300 장면 aIoU는 문턱(1.00) 아래라 차이 없음이다.
- 남은 약점: 기권 정확도(B보다 약 4점 낮음), 아는 범주 8조합의 라벨 정확도(67.4%).

## 파일
- 리더: `open_llm.py`(Qwen3-8B 로딩·제약 디코딩·시스템 프롬프트 p5), `fs/fs_llm.py`(few-shot), `fs/common.py`, `fs/embed.py`(문장 특징 emb.pt), `fs/knn_cv.py`, `fs/vote_cv.py`, `fs/cv.json`, `fs/cv_vote.json`, `fs/knn_cv.json`, `fs/CHOICE.md`, `fs/run_r16c2.json` → `open_llm_fs_map.json`
- 정확도: `fs/llm_acc_fs.py` → `out/llm_acc_fs.json`
- 평가: `fs/run_eval_fs.sh` → `eval/V1openfs_unseen_s*.{csv.gz,json,log}`
- 판정: `judge_v1.py` → `out/judge_v1_openfs.json`
- 단일 물체 LASO 공식 프로토콜: `single/FAIR_PLAN.md`
