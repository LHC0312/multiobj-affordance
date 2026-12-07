"""(c) LLM + 학습 문장 분류기 투표: score = log softmax(LLM logp) + w · log p_clf, clf = kNN(k=20) 또는 LogReg(C=10), 학습-검증 같은 5겹.
 usage: vote_cv.py cv.json"""
import sys, json, numpy as np; sys.path.insert(0, "/home/super/capstone/3DV/analysis/ours/v1/fs")
from common import *
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/home/super/capstone/3DV/analysis/ours/v1"); import open_llm as OL
AFFS = OL.AFFS; ELIG = [r for r in TR if r["aff"] in {x["aff"] for x in TR if x["fold"] != r["fold"]}]
PC = {"lr": {}, "knn": {}}
for f in range(NF):
    tri = [i for i, r in enumerate(TR) if r["fold"] != f]; vai = [i for i, r in enumerate(TR) if r["fold"] == f]
    c = LogisticRegression(C=10, max_iter=3000).fit(XTR[tri], [TR[i]["aff"] for i in tri]); pr = c.predict_proba(XTR[vai])
    S = XTR[vai] @ XTR[tri].T
    for a, i in enumerate(vai):
        v = np.full(18, 1e-3); v[[AFFS.index(x) for x in c.classes_]] += pr[a]; PC["lr"][TR[i]["q"]] = np.log(v / v.sum())
        v = np.full(18, 1e-3)
        for j in np.argsort(-S[a])[:20]: v[AFFS.index(TR[tri[j]]["aff"])] += 1 / 20
        PC["knn"][TR[i]["q"]] = np.log(v / v.sum())
cv = json.load(open(sys.argv[1]))["res"]; out = {}
for cfg, d in cv.items():
    for cl in ("lr", "knn"):
        for w in (0, 0.25, 0.5, 1, 2):
            pred = {}
            for q, r in d["rows"].items():
                lp = np.array(r["logp"]); lp = lp - np.logaddexp.reduce(lp); pred[q] = AFFS[int(np.argmax(lp + w * PC[cl][q]))]
            out[f"{cfg}+{cl}w{w}"] = (macro(TR, pred), macro(ELIG, pred))
for k, v in out.items(): print(k, v)
json.dump(out, open(sys.argv[1].replace(".json", "_vote.json"), "w"), indent=1)
