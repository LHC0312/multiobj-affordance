"""F15 렌더 준비: 칼(knife grasp #7)의 Ward 트리 위 4단계 노드 + GT. render_pc 규약(items.npz: P_name, G_name / items.json: name, view)."""
import sys, json, numpy as np
sys.path.insert(0, "/home/super/capstone/아포던스/src")
from espresso.laso_multi import LasoMulti
from scipy.cluster.hierarchy import linkage
sys.path.insert(0, "."); from render_pc import std
RD = "_render_v4"; C = "/home/super/capstone/아포던스/runs_multi/cache"
D = LasoMulti("/home/super/capstone/아포던스/data/LASO/LASO_dataset", "test")
sids = json.load(open(f"{C}/sids_test.json")); F = np.load(f"{C}/feats_test.npy", mmap_mode="r")
an = [a for a in D.anno if a["class"] == "knife" and a["affordance"] == "grasp"][7]; sid = str(an["shape_id"])
X0 = D.points(sid).astype(np.float32); U = np.linalg.svd(X0 - X0.mean(0), full_matrices=False)[2]; Pc = (X0 - X0.mean(0)) @ U.T
r2 = np.sqrt(2.0); X = np.stack([(-Pc[:, 0] + Pc[:, 2]) / r2, Pc[:, 1], (Pc[:, 0] + Pc[:, 2]) / r2], 1).astype(np.float32)   # 긴 축 → 화면 가로, 넓은 면 → 카메라
if (X[np.asarray(an["mask"]) > .5, 2].mean() - X[:, 2].mean()) > 0: X[:, [0, 2]] *= -1        # 손잡이를 왼쪽에
gt = np.asarray(an["mask"], np.float32); n = len(X)
f = np.asarray(F[sids.index(sid)], np.float64); f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
Z = linkage(f, "ward"); root = 2 * n - 2
kids = lambda k: [int(x) for x in Z[k - n, :2]] if k >= n else []
mem = {}
def pts(k):
    if k < n: return [k]
    if k not in mem: mem[k] = pts(kids(k)[0]) + pts(kids(k)[1])
    return mem[k]
levels = [[root]]
for d in range(3): levels.append([c for k in levels[-1] for c in kids(k)])
Q = std(X); dd = np.array([1., 1., 1.]) / np.sqrt(3); w = gt / gt.sum()
view = 0
items, meta, nodes = {}, [], []
items["P_w_gt"] = X; items["G_w_gt"] = gt; meta.append(dict(name="w_gt", view=view))
for d, lv in enumerate(levels):
    for k in lv:
        g = np.zeros(n, np.float32); g[pts(k)] = 0.72; nm = f"w_n{k}"
        items[f"P_{nm}"] = X; items[f"G_{nm}"] = g; meta.append(dict(name=nm, view=view))
        s = np.zeros(n, bool); s[pts(k)] = True; iou = float((s & (gt > .5)).sum() / max((s | (gt > .5)).sum(), 1))
        nodes.append(dict(k=k, depth=d, size=len(pts(k)), h=float(Z[k - n, 2]) if k >= n else 0.0, kids=kids(k), iou=round(iou, 3)))
np.savez_compressed(f"{RD}/items.npz", **items); json.dump(dict(meta=meta), open(f"{RD}/items.json", "w"))
json.dump(dict(nodes=nodes, n_cand=int(sum(1 for k in range(2 * n - 1) if len(pts(k)) >= 16)), root=root, sid=sid), open(f"{RD}/ward_nodes.json", "w"), indent=1)
print(len(meta), "items; view", view)
