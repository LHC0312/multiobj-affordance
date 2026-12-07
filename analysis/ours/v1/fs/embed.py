"""few-shot 리더 준비: 고정 Recap-CLIP 문장 특징 뽑기 (학습 의도 문장 + v2 시험 문장 + 기존 시험 문장). CPU.
 출력 emb.pt(현재 폴더, analysis/ours/v1/fs 에서 실행): {sents, cat, aff, role(train/test_v2/test_old), heldout, pooled[N,512], tokens(list [L,768]), pad}"""
import sys, json, torch, numpy as np
sys.path.insert(0, "/home/super/capstone/아포던스/src")
from espresso.model import RecapCLIPText
from espresso.data import laso_is_heldout
torch.set_num_threads(4)
d = json.load(open("/home/super/capstone/3DV/analysis/multiobj/intent_queries_final.json"))
V = json.load(open("/home/super/capstone/3DV/analysis/eval_fix/test_queries_v2.json"))
rows = []
for k, lst in d.items():
    if k.startswith("_"): continue
    c, a = k.split("|")
    for e in lst:
        if e.get("keep", True): rows.append(dict(q=e["q"], cat=c, aff=a, role="train" if e["split"] == "train" else "test_old", qid=""))
for k, lst in V.items():
    c, a = k.split("|")
    for e in lst: rows.append(dict(q=e["q"], cat=c, aff=a, role="test_v2", qid=e["qid"]))
for r in rows: r["heldout"] = laso_is_heldout(r["cat"], r["aff"])
te = RecapCLIPText().eval(); P, T, M = [], [], []
with torch.no_grad():
    for i in range(0, len(rows), 64):
        p, t, m = te([r["q"] for r in rows[i:i + 64]], "cpu"); P.append(p.float()); T.append(t.float()); M.append(m)
P, T, M = torch.cat(P), torch.cat(T), torch.cat(M)
print(P.shape, T.shape, M.shape, M.float().mean())
torch.save(dict(rows=rows, pooled=P, tokens=T, pad=M), "emb.pt")
