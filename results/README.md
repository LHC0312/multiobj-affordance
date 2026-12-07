# 결과 파일 색인

수치의 원본은 `analysis/` 아래에 그대로 두었다(판정 스크립트가 같은 상대 경로를 읽기 때문). 이 파일은 색인이다.
장면별 평가 CSV는 `*.csv.gz`로 압축되어 있다: `find analysis -name '*.csv.gz' -exec gunzip -k {} +`

| 내용 | 파일 |
|---|---|
| v1 결과 보고(LLM 리더 설정 선택, 라벨 정확도, 판정, N-acc) | `analysis/ours/v1/RESULT.md` |
| v1 판정 JSON (vs B, O; H238 N-acc) | `analysis/ours/v1/out/judge_v1_openfs.json` (`judge_v1.py`로 재생성) |
| LLM 라벨 정확도 | `analysis/ours/v1/out/llm_acc_fs.json` |
| LLM 리더 설정 선택(학습-검증) | `analysis/ours/v1/fs/cv.json`, `cv_vote.json`, `knn_cv.json`, `CHOICE.md` |
| v1 장면별 평가 CSV | `analysis/ours/v1/eval/V1openfs_unseen_s*.csv.gz` (+ `.json` 요약) |
| 기준선 B(v3.1)·O(Affogato) 평가 | `analysis/eval_fix/eval/{B,O}_unseen_s*.*` |
| LASO 단일 물체 학습판(LASO1) | `analysis/ours/v1/single/FAIR_PLAN.md` §6, `single/laso1/eval/*.json`, `laso1/table.py` |
| 그림 | `report/fig/*.png, *.pdf`, 해설 `report/index.html` |
