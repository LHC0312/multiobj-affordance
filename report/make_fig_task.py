"""F19: 과제 정의 — 실제 시험 장면(LASO-Multi 의도판 v2) 3개. 장면마다 한 줄, 물체마다 한 칸.
대상 물체: 정답 부위 빨강 + 나머지 진회색(파란 테두리). 경쟁 물체(같은 동작 가능): 보라 이름. 시점은 정답 부위가 앞을 보도록 고름."""
import pickle, textwrap, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/super/capstone/아포던스"
S = pickle.load(open(f"{R}/runs_multi/test_scenes_intent_v2_s0.pkl", "rb"))
anno = pickle.load(open(f"{R}/data/LASO/LASO_dataset/anno_test.pkl", "rb")); cls_of = {str(a["shape_id"]): a["class"] for a in anno}
affs_of = {}
for a in anno: affs_of.setdefault(a["class"], set()).add(a["affordance"])
J = [2580, 2588, 2350]
TAG = ["(a) positive\nheld-out pair mug–grasp", "(b) negative\nsame sentence, no mug", "(c) positive\nnew category microwave–open"]
def view_for(P, w):
    best, ba = -9, -60
    for az in range(-180, 180, 30):
        a = np.deg2rad(az); d = np.array([np.cos(np.deg2rad(20)) * np.cos(a), np.cos(np.deg2rad(20)) * np.sin(a), np.sin(np.deg2rad(20))])
        Q = np.stack([P[:, 0], P[:, 2], P[:, 1]], 1); Q = Q - Q.mean(0); sc = (Q @ d * w).sum() / max(w.sum(), 1e-6)
        if sc > best: best, ba = sc, az
    return ba
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig = plt.figure(figsize=(13, 8.4))
G = fig.add_gridspec(3, 5, width_ratios=[1.35, 1, 1, 1, 1], hspace=0.25, wspace=0.02)
for r, j in enumerate(J):
    s = S[j]; K = len(s["sids"])
    ax = fig.add_subplot(G[r, 0]); ax.axis("off")
    ax.text(0, 0.95, TAG[r], fontsize=9.5, weight="bold", va="top", transform=ax.transAxes)
    ax.text(0, 0.62, "\n".join(textwrap.wrap(f"“{s['q']}”", 30)), fontsize=9, style="italic", va="top", transform=ax.transAxes, linespacing=1.35)
    ans = "→ abstain: no object fits" if s["negative"] else f"→ the '{s['aff']}' part of the {s['cls']}"
    ax.text(0, 0.18, ans, fontsize=9, color="#b0392b", weight="bold", va="top", transform=ax.transAxes)
    for k in range(K):
        m = s["obj"] == k; P = s["xyz"][m] - s["offs"][k]; tgt = (k == s["target"]) and not s["negative"]; g = s["gt"][m] >= 0.5
        a3 = fig.add_subplot(G[r, k + 1], projection="3d"); a3.set_axis_off()
        a3.view_init(20, view_for(P, g.astype(float) if tgt else np.ones(len(P))))
        col = np.full((len(P), 4), [0.78, 0.79, 0.82, 1.0])
        if tgt: col[:] = [0.42, 0.44, 0.50, 1.0]; col[g] = [0.86, 0.20, 0.18, 1.0]
        o = np.argsort(g) if tgt else slice(None)
        a3.scatter(P[o, 0], P[o, 2], P[o, 1], c=col[o], s=2.2 if tgt else 1.6, linewidths=0, depthshade=True)
        L = 1.0; a3.set_xlim(-L, L); a3.set_ylim(-L, L); a3.set_zlim(-L, L); a3.set_box_aspect((1, 1, 1))
        name = cls_of[s["sids"][k]]; comp = (s["aff"] in affs_of[name]) and not tgt
        a3.set_title(name + ("  ✓ target" if tgt else "") + (f"\nalso affords '{s['aff']}'" if comp else ""), fontsize=8.6,
                     color="#3f6c9c" if tgt else ("#7c4f93" if comp else "#555"), weight="bold" if tgt else "normal", pad=-4)
fig.text(0.5, 0.06, "Real test scenes (LASO-Multi intent v2), objects shown one per panel. Red = ground-truth part on the target object. "
         "Purple = a competitor that affords the same action, so the action alone cannot pick the object.\nThe sentence never names the object; "
         "20% of scenes are negatives where the right answer is to abstain.", ha="center", fontsize=8.2, color="#555")
o = "fig/F19_task_examples"; fig.savefig(o + ".png", dpi=200, bbox_inches="tight"); fig.savefig(o + ".pdf", bbox_inches="tight"); print(o)
