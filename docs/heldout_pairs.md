# 처음 보는 15조합(held-out compositions) 정의

출처: `src/espresso/data.py`의 `LASO_UNSEEN_REMOVED`와 `laso_is_heldout(cls, aff)`. LASO 보충자료(supplementary) Table 6의 "affordance별 학습에서 뺀 물체 범주"를 그대로 옮긴 것이다.
unseen 설정(setting)에서는 이 (물체 범주, affordance) 조합을 학습 분할(train split)에서 뺀다(LASO 단일 물체 기준 16,120 → 11,558). val/test는 seen과 공유한다.

```python
LASO_UNSEEN_REMOVED = {"contain": ["microwave", "vase"], "cut": ["scissors"], "display": ["display"],
                       "grasp": ["mug", "scissors"], "move": ["table"], "open": ["microwave", "trashcan"],
                       "pour": ["mug", "trashcan"], "press": ["keyboard"], "stab": ["scissors"],
                       "support": ["chair"], "wrap_grasp": ["vase"]}

def laso_is_heldout(cls, aff):
    return cls.lower() in LASO_UNSEEN_REMOVED.get(aff, [])
```

| affordance | 뺀 범주 |
|---|---|
| contain | microwave, vase |
| cut | scissors |
| display | display |
| grasp | mug, scissors |
| move | table |
| open | microwave, trashcan |
| pour | mug, trashcan |
| press | keyboard |
| stab | scissors |
| support | chair |
| wrap_grasp | vase |

합계 15조합. 이 가운데 아는 범주(known category, 다른 affordance로는 학습에 나옴) 8조합과 새 범주(novel category) 7조합으로 나눠 보고한다(`analysis/ours/v1/RESULT.md` §1).

## 시험 문장
- 의도 문장(intent query) 원본: `analysis/multiobj/intent_queries_final.json` — `{"범주|affordance": [{q, split, ..., keep}, ...]}`.
- 시험판 v2: `analysis/eval_fix/test_queries_v2.json` — 492문장(처음 보는 15조합 × 20 = 300, 학습 조합 43개 192).
- 새 문장 부분집합(H238): `analysis/eval_fix/new_subset_qids.json` — 처음 보는 15조합 시험 문장 300개 중 옛 시험/val 문장과 원문이 다른 238개. 주 판정은 이 부분집합으로 한다.
