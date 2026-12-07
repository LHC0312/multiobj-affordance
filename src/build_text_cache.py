"""part_gap: 고정 Qwen3-Embedding-8B 문장 특징 캐시 + affordance probe(Recap-CLIP probe와 같은 규칙).
 문장 = 의도판 전체(keep) + LASO Question0~14. 질의 지시문(모델 카드 권장 형식) 뒤 질의 토큰만 tokens로, 마지막 토큰을 pooled로.
 출력: OUT/text_train.pt (의도 train + Q1~14), OUT/text_test.pt (의도 test + Q0), OUT/text_probe_qwen.json
 usage: build_text_cache.py INTENT_JSON LASO_CSV OUT_DIR [MODEL]"""
import sys, json, os, numpy as np, torch, pandas as pd
from transformers import AutoTokenizer, AutoModel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from espresso.data import laso_is_heldout

IQ, CSV, OUT = sys.argv[1:4]; NAME = sys.argv[4] if len(sys.argv) > 4 else "Qwen/Qwen3-Embedding-8B"
INSTR = "Instruct: Given a person's request, identify which object and which part of it they would use\nQuery:"
d = json.load(open(IQ)); rows = []
for k, lst in d.items():
    if k.startswith("_"): continue
    c, a = k.split("|")
    for e in lst:
        if e.get("keep", True): rows.append((e["q"], c, a, e["split"], laso_is_heldout(c, a)))
Q = pd.read_csv(CSV); expl_tr = set(); expl_te = set()
for _, r in Q.iterrows():
    expl_te.add(r["Question0"])
    for j in range(1, 15): expl_tr.add(r[f"Question{j}"])
sent_tr = {r[0] for r in rows if r[3] == "train"} | expl_tr; sent_te = {r[0] for r in rows if r[3] != "train"} | expl_te
tok = AutoTokenizer.from_pretrained(NAME, padding_side="left")
model = AutoModel.from_pretrained(NAME, dtype=torch.bfloat16).cuda().eval()
npre = len(tok(INSTR, add_special_tokens=False)["input_ids"])


@torch.no_grad()
def embed(sents):
    out = {}; sents = sorted(sents)
    for i in range(0, len(sents), 32):
        ch = sents[i:i + 32]; enc = tok([INSTR + s for s in ch], padding=True, truncation=True, max_length=96, return_tensors="pt").to("cuda")
        h = model(**enc).last_hidden_state.float()
        for j, s in enumerate(ch):
            m = enc["attention_mask"][j].bool(); hs = h[j][m]          # 왼쪽 패딩 제거
            out[s] = (hs[-1].half().cpu(), hs[npre:].half().cpu())     # pooled = 마지막 토큰, tokens = 질의 부분
    return out


E_tr, E_te = embed(sent_tr), embed(sent_te)
torch.save(E_tr, f"{OUT}/text_train.pt"); torch.save(E_te, f"{OUT}/text_test.pt")
# probe (part_gap/text_probe.py와 같은 규칙)
from sklearn.linear_model import LogisticRegression
allE = {**E_tr, **E_te}
X = np.stack([allE[r[0]][0].float().numpy() for r in rows]); X /= np.linalg.norm(X, axis=1, keepdims=True)
aff = np.array([r[2] for r in rows]); tr = np.array([r[3] == "train" for r in rows]); ho = np.array([r[4] for r in rows]); res = {}
clf = LogisticRegression(max_iter=5000, C=10).fit(X[tr], aff[tr])
res["seen_all_test_acc"] = float((clf.predict(X[~tr]) == aff[~tr]).mean() * 100)
res["seen_heldoutpairs_test_acc"] = float((clf.predict(X[~tr & ho]) == aff[~tr & ho]).mean() * 100)
clf = LogisticRegression(max_iter=5000, C=10).fit(X[tr & ~ho], aff[tr & ~ho])
res["unseen_heldout_test_acc"] = float((clf.predict(X[~tr & ho]) == aff[~tr & ho]).mean() * 100)
res["unseen_seenpairs_test_acc"] = float((clf.predict(X[~tr & ~ho]) == aff[~tr & ~ho]).mean() * 100)
res.update(model=NAME, instr=INSTR, n_train_sent=len(E_tr), n_test_sent=len(E_te))
print(json.dumps(res, indent=1)); json.dump(res, open(f"{OUT}/text_probe_qwen.json", "w"), indent=1)
