"""F19·F18 렌더 준비(render_pc 규약). F19: 시험 장면 3개의 물체별(대상 물체는 GT). F18: v1(F_unseen_s0)로 칼 grasp/cut 상위 후보·최종 지도·GT."""
import os, sys, json, pickle, numpy as np, torch
os.environ.setdefault("TREE_CACHE", "/home/super/capstone/아포던스/runs_multi/cache"); torch.set_num_threads(8)
sys.path.insert(0, "/home/super/capstone/아포던스/src"); sys.path.insert(0, ".")
from render_pc import std
RD = "_render_v5"; items, meta, info = {}, [], {}
def best_view(P, g):
    Q = std(P); d = np.array([1., 1., 1.]) / np.sqrt(3); w = g / max(g.sum(), 1e-6)
    return 0 if (Q @ d * w).sum() >= (Q * np.array([-1, -1, 1]) @ d * w).sum() else 1
def add(nm, P, g, v): items[f"P_{nm}"] = P.astype(np.float32); items[f"G_{nm}"] = np.clip(g, 0, 1).astype(np.float32); meta.append(dict(name=nm, view=int(v)))
# ---- F19
R = "/home/super/capstone/아포던스"
S = pickle.load(open(f"{R}/runs_multi/test_scenes_intent_v2_s0.pkl", "rb"))
for j in (2580, 2588, 2350):
    s = S[j]
    for k in range(len(s["sids"])):
        m = s["obj"] == k; P = s["xyz"][m] - s["offs"][k]; tgt = (k == s["target"]) and not s["negative"]
        g = s["gt"][m].astype(np.float32) if tgt else np.zeros(m.sum(), np.float32)
        add(f"t{j}_o{k}", P, g, best_view(P, g) if tgt else 0)
# ---- F18
import hps as H, hps_aff as HA
from espresso.laso_multi import LasoMulti
m_, a_, dev = H.load_for_eval(f"{R}/runs_af_vm/F_unseen_s0/ckpt/best.pt"); m_.eval()
D = LasoMulti(H.ROOT, "test"); C = H.Cache("test")
an = [x for x in D.anno if x["class"] == "knife" and x["affordance"] == "grasp"][7]; sid = str(an["shape_id"])
gts = {x["affordance"]: np.asarray(x["mask"], np.float32) for x in D.anno if str(x["shape_id"]) == sid}
X0 = D.points(sid).astype(np.float32)
s = dict(xyz=X0, gt=gts["grasp"], obj=np.zeros(len(X0), int), sids=[sid], offs=np.zeros((1, 3), np.float32), q="", negative=False, target=0, aff="grasp")
b = H.collate([H.build_item(s, C, False)])
with torch.no_grad(): z = m_.part_logits(b, dev)[0].numpy()
st, en, perm = b["st"][0].numpy(), b["en"][0].numpy(), b["perm"][0].numpy(); M = len(st); mem = [perm[st[i]:en[i]] for i in range(M)]
U = np.linalg.svd(X0 - X0.mean(0), full_matrices=False)[2]; Pc = (X0 - X0.mean(0)) @ U.T; r2 = np.sqrt(2)
X = np.stack([(-Pc[:, 0] + Pc[:, 2]) / r2, Pc[:, 1], (Pc[:, 0] + Pc[:, 2]) / r2], 1).astype(np.float32)
for lab in ("grasp", "cut"):
    sv = 1 / (1 + np.exp(-z[:, HA.A2I[lab]])); top = np.argsort(-sv)[:4]
    l = np.zeros(len(X0))
    for i in range(M): l[mem[i]] += np.log1p(-min(sv[i], 1 - 1e-6))
    y = 1 - np.exp(l)
    info[lab] = dict(top=[(int(i), int(len(mem[i])), float(sv[i])) for i in top], ymax=float(y.max()))
    for r, i in enumerate(top):
        g = np.zeros(len(X0), np.float32); g[mem[i]] = 0.72; add(f"k_{lab}_top{r}", X, g, 0)
    add(f"k_{lab}_map", X, y / max(y.max(), 1e-6), 0); add(f"k_{lab}_gt", X, gts[lab], 0)
info["n_cand"] = M
np.savez_compressed(f"{RD}/items.npz", **items); json.dump(dict(meta=meta), open(f"{RD}/items.json", "w")); json.dump(info, open(f"{RD}/info.json", "w"), indent=1)
print(len(meta), json.dumps(info)[:300])
