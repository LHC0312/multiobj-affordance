"""장면 2692에서 v1(F_unseen_s0, LLM 라벨 grasp)의 π와 머그 후보 점수 s_i. 렌더한 노드(_render_v6)와 점 집합 IoU로 대응."""
import os, sys, json, pickle, numpy as np, torch
os.environ.setdefault("TREE_CACHE", "/home/super/capstone/아포던스/runs_multi/cache"); os.environ["AFF_ORACLE"] = "llm"
os.environ["AFF_LLM_MAP"] = "/home/super/capstone/3DV/analysis/ours/v1/open_llm_fs_map.json"; torch.set_num_threads(8)
sys.path.insert(0, "/home/super/capstone/아포던스/src")
import hps as H, hps_aff as HA
R = "/home/super/capstone/아포던스"; S = pickle.load(open(f"{R}/runs_multi/test_scenes_intent_v2_s0.pkl", "rb")); s = S[2692]
m, a, dev = H.load_for_eval(f"{R}/runs_af_vm/F_unseen_s0/ckpt/best.pt"); m.eval(); C = H.Cache("test")
b = H.collate([H.build_item(s, C, False)])
with torch.no_grad(): lo, ln = m(b, dev); z = m.part_logits(b, dev)[0].numpy()
pi = lo[0].exp().numpy(); lab = json.load(open(os.environ["AFF_LLM_MAP"])).get(s["q"])
k = s["target"]; nobj = b["nobj"][0].numpy(); st, en, perm = b["st"][0].numpy(), b["en"][0].numpy(), b["perm"][0].numpy()
off = np.where(s["obj"] == k)[0].min() if False else None
pobj = b["pobj"][0].numpy()
idx = [i for i in range(len(st)) if nobj[i] == k]
# 장면 점 번호 → 물체 내 번호
scene_ids = np.where(s["obj"] == k)[0]; loc = {g: j for j, g in enumerate(scene_ids)}
sv = 1 / (1 + np.exp(-z[:, HA.A2I[lab]]))
nodes = {i: set(loc[g] for g in perm[st[i]:en[i]]) for i in idx}
# 렌더 노드 점 집합
D = np.load("_render_v6/items.npz"); out = dict(label=lab, pi=dict(zip(["∅", "earphone", "microwave", "bed", "mug"], [round(float(x), 4) for x in pi])), n_nodes=len(idx))
for key in ("root", "body", "handle", "small1", "small2"):
    q = set(np.where(D[f"G_mug_{key}"] > 0)[0]); best = max(idx, key=lambda i: len(nodes[i] & q) / len(nodes[i] | q))
    out[key] = dict(s=round(float(sv[best]), 3), match_iou=round(len(nodes[best] & q) / len(nodes[best] | q), 3), size=len(nodes[best]))
top = sorted(idx, key=lambda i: -sv[i])[:3]; out["top3"] = [(len(nodes[i]), round(float(sv[i]), 3)) for i in top]
json.dump(out, open("_render_v6/scores.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(out, ensure_ascii=False))
