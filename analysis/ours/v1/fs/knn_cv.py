"""(c) kNN on train sentence embeddings: 학습-검증(조합 단위 5겹) 정확도. CPU."""
import sys, json, numpy as np; sys.path.insert(0, "/home/super/capstone/3DV/analysis/ours/v1/fs")
from common import *
from sklearn.linear_model import LogisticRegression
ELIG = [r for r in TR if r["aff"] in {x["aff"] for x in TR if x["fold"] != r["fold"]}]; print("elig", len(ELIG), len({r["pair"] for r in ELIG}))
AFFS = sorted({r["aff"] for r in TR}) ; res = {}; P = {}
for k in (1, 3, 5, 10, 20):
    for wt in ("uni", "sim"):
        pred = {}
        for f in range(NF):
            tri = [i for i, r in enumerate(TR) if r["fold"] != f]; vai = [i for i, r in enumerate(TR) if r["fold"] == f]
            S = XTR[vai] @ XTR[tri].T
            for a, i in enumerate(vai):
                o = np.argsort(-S[a])[:k]; v = {}
                for j in o: v[TR[tri[j]]["aff"]] = v.get(TR[tri[j]]["aff"], 0) + (1 if wt == "uni" else np.exp(S[a, j] / 0.05))
                pred[TR[i]["q"]] = max(v, key=v.get)
        res[f"knn_k{k}_{wt}"] = (macro(TR, pred), macro(ELIG, pred))
pred = {}
for f in range(NF):
    tri = [i for i, r in enumerate(TR) if r["fold"] != f]; vai = [i for i, r in enumerate(TR) if r["fold"] == f]
    c = LogisticRegression(C=10, max_iter=3000).fit(XTR[tri], [TR[i]["aff"] for i in tri])
    for i, p in zip(vai, c.predict(XTR[vai])): pred[TR[i]["q"]] = p
res["logreg_C10"] = (macro(TR, pred), macro(ELIG, pred))
print(json.dumps(res, indent=0)); json.dump(res, open("/home/super/capstone/3DV/analysis/ours/v1/fs/knn_cv.json", "w"), indent=1)
