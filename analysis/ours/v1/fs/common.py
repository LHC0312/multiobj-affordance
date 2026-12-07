"""v1 few-shot 공통: 학습 문장 588(role=train, 학습 조합만; 처음 보는 15조합 학습 문장 197은 제외), Qwen3-Embedding-8B pooled 캐시,
 학습-검증 분할 = 학습 조합(43) 단위 5겹 GroupKFold (random.Random(0) 섞기). 지표 = 조합 macro 정확도."""
import json, random, numpy as np, torch
H = "/home/super/capstone/3DV/analysis"
E = torch.load(f"{H}/ours/v1/fs/emb.pt", weights_only=False)["rows"]
TR = [dict(q=r["q"], cat=r["cat"], aff=r["aff"], pair=r["cat"] + "|" + r["aff"]) for r in E if r["role"] == "train" and not r["heldout"]]
_Q = {}
for p in ("/home/super/capstone/아포던스/runs_af_vm/textcache/text_train.pt", "/home/super/capstone/아포던스/runs_pg_vm/textcache_v2/text_test_v2.pt"):
    _Q.update(torch.load(p, weights_only=False))
def feat(qs):
    X = torch.stack([_Q[q][0].float() for q in qs]).numpy(); return X / np.linalg.norm(X, axis=1, keepdims=True)
PAIRS = sorted({r["pair"] for r in TR}); _p = PAIRS[:]; random.Random(0).shuffle(_p)
NF = 5; FOLD = {p: i % NF for i, p in enumerate(_p)}
for r in TR: r["fold"] = FOLD[r["pair"]]
XTR = feat([r["q"] for r in TR])
def macro(rows, pred):
    ps = sorted({r["pair"] for r in rows})
    return round(100 * np.mean([np.mean([pred[r["q"]] == r["aff"] for r in rows if r["pair"] == p]) for p in ps]), 1)
