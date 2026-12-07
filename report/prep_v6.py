"""구조도용 렌더 준비: 장면 2692(mug-grasp, 처음 보는 조합). 물체별 PartField 특징의 PCA→RGB, 머그 Ward 노드 몇 개(스칼라)."""
import sys, json, pickle, numpy as np
sys.path.insert(0, "/home/super/capstone/아포던스/src"); sys.path.insert(0, ".")
from scipy.cluster.hierarchy import linkage
R = "/home/super/capstone/아포던스"; C = f"{R}/runs_multi/cache"; RD = "_render_v6"
S = pickle.load(open(f"{R}/runs_multi/test_scenes_intent_v2_s0.pkl", "rb")); s = S[2692]
sids = json.load(open(f"{C}/sids_test.json")); F = np.load(f"{C}/feats_test.npy", mmap_mode="r")
M = {x["name"]: x for x in json.load(open("_render_b3/items.json"))["meta"]}
feats, Ps = [], []
for k, sid in enumerate(s["sids"]):
    m = s["obj"] == k; Ps.append((s["xyz"][m] - s["offs"][k]).astype(np.float32))
    f = np.asarray(F[sids.index(sid)], np.float32)
    # 캐시 특징은 LASO 물체 점 순서; 장면 점도 같은 물체의 같은 순서(LasoMulti.points) 이므로 그대로 대응
    feats.append(f)
A = np.concatenate(feats); A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9); mu = A.mean(0)
U = np.linalg.svd(A - mu, full_matrices=False)[2][:3]
proj = [((f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)) - mu) @ U.T for f in feats]
allp = np.concatenate(proj); lo, hi = np.percentile(allp, 2, 0), np.percentile(allp, 98, 0)
items, meta = {}, []
for k in range(len(s["sids"])):
    rgb = np.clip((proj[k] - lo) / (hi - lo), 0, 1) * 0.85 + 0.1
    nm = f"pf_o{k}"; items[f"P_{nm}"] = Ps[k]; items[f"RGB_{nm}"] = rgb.astype(np.float32); meta.append(dict(name=nm, view=M[f"s2692_o{k}_GT"]["view"], rgb=True))
# mug Ward nodes
k = s["target"]; f = feats[k] / (np.linalg.norm(feats[k], axis=1, keepdims=True) + 1e-9); n = len(f)
Z = linkage(f.astype(np.float64), "ward"); mem = {}
def pts(i):
    if i < n: return [i]
    if i not in mem: mem[i] = pts(int(Z[i - n, 0])) + pts(int(Z[i - n, 1]))
    return mem[i]
gt = s["gt"][s["obj"] == k] >= .5; cand = [i for i in range(2 * n - 1) if len(pts(i)) >= 16]
def iou(i): q = np.zeros(n, bool); q[pts(i)] = True; return (q & gt).sum() / max((q | gt).sum(), 1)
best = max(cand, key=iou); root = 2 * n - 2
# pick: root, best (handle), the largest disjoint node (body), and two small leaves-level candidates
body = max([i for i in cand if not set(pts(i)) & set(pts(best)) and len(pts(i)) < n], key=lambda i: len(pts(i)))
small = sorted([i for i in cand if len(pts(i)) < 60], key=lambda i: -iou(i))[:1] + sorted([i for i in cand if 16 <= len(pts(i)) < 40 and not set(pts(i)) & set(pts(best))], key=lambda i: len(pts(i)))[:1]
pick = {"root": root, "body": body, "handle": best, "small1": small[0], "small2": small[1]}
info = {}
for key, i in pick.items():
    g = np.zeros(n, np.float32); g[pts(i)] = 0.72; nm = f"mug_{key}"
    items[f"P_{nm}"] = Ps[k]; items[f"G_{nm}"] = g; meta.append(dict(name=nm, view=M[f"s2692_o{k}_GT"]["view"]))
    info[key] = dict(size=len(pts(i)), iou=round(float(iou(i)), 3))
info["n_cand"] = len(cand); info["classes"] = s["sids"]; info["target"] = int(k); info["q"] = s["q"]
np.savez_compressed(f"{RD}/items.npz", **items); json.dump(dict(meta=meta), open(f"{RD}/items.json", "w")); json.dump(info, open(f"{RD}/info.json", "w"), indent=1)
print(json.dumps(info))
