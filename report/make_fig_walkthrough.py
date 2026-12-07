"""F18: 실제 v1 모델(F_unseen_s0)로 칼 하나를 따라가기. 같은 후보 g_i에 라벨만 grasp / cut으로 바꿨을 때
후보 점수 s_i = σ(z_{i,a}) 상위 후보와 최종 점 지도(noisy-OR)가 어떻게 달라지는지. CPU, 학습 없음."""
import os, sys, json, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.environ.setdefault("DEV", "cpu"); torch.set_num_threads(8)
sys.path.insert(0, "/home/super/capstone/아포던스/src")
os.environ.setdefault("TREE_CACHE", "/home/super/capstone/아포던스/runs_multi/cache")
import hps as H, hps_aff as HA
from espresso.laso_multi import LasoMulti
CK = "/home/super/capstone/아포던스/runs_af_vm/F_unseen_s0/ckpt/best.pt"
m, a, dev = H.load_for_eval(CK); m.eval()
D = LasoMulti(H.ROOT, "test"); C = H.Cache("test")
an = [x for x in D.anno if x["class"] == "knife" and x["affordance"] == "grasp"][7]; sid = str(an["shape_id"])
gts = {x["affordance"]: np.asarray(x["mask"], np.float32) for x in D.anno if str(x["shape_id"]) == sid}
print("affordances annotated for this knife:", list(gts))
X = D.points(sid)
s = dict(xyz=X, gt=gts["grasp"], obj=np.zeros(len(X), int), sids=[sid], offs=np.zeros((1, 3), np.float32), q="", negative=False, target=0, aff="grasp")
b = H.collate([H.build_item(s, C, False)])
with torch.no_grad():
    z = m.part_logits(b, dev)[0].numpy()                     # (M, 18)
st, en, perm = b["st"][0].numpy(), b["en"][0].numpy(), b["perm"][0].numpy()
M = len(st); members = [perm[st[i]:en[i]] for i in range(M)]; size = en - st
print("candidates", M)
def nor(sv):                                                 # noisy-OR 점 지도 (단일 물체, π=1)
    l = np.zeros(len(X))
    for i in range(M): l[members[i]] += np.log1p(-min(sv[i], 1 - 1e-6))
    return 1 - np.exp(l)
P = X - X.mean(0); U = np.linalg.svd(P, full_matrices=False)[2]; Q = P @ U[:2].T
if Q[gts["grasp"] > .5, 0].mean() > 0: Q[:, 0] *= -1
GREY = "#d4d4d4"; out = {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
labs = ["grasp", "cut"] if "cut" in gts else ["grasp", "stab"]
fig, axs = plt.subplots(len(labs), 6, figsize=(15, 3.3), gridspec_kw=dict(wspace=0.04, hspace=0.05))
for r, lab in enumerate(labs):
    sv = 1 / (1 + np.exp(-z[:, HA.A2I[lab]])); top = np.argsort(-sv)[:4]; y = nor(sv); g = gts.get(lab)
    out[lab] = dict(top=[(int(i), int(size[i]), round(float(sv[i]), 3)) for i in top], mean_s=float(sv.mean()))
    def panel(ax, col, title):
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=8)
        if isinstance(col, str): ax.scatter(Q[:, 0], Q[:, 1], c=col, s=0.8, linewidths=0)
        else:
            o = np.argsort(col); ax.scatter(Q[o, 0], Q[o, 1], c=col[o], cmap="viridis", vmin=0, vmax=1, s=0.9, linewidths=0)
    for j, i in enumerate(top):
        ax = axs[r, j]; sel = np.zeros(len(X), bool); sel[members[i]] = True
        ax.set_aspect("equal"); ax.axis("off")
        ax.scatter(Q[~sel, 0], Q[~sel, 1], c=GREY, s=0.6, linewidths=0); ax.scatter(Q[sel, 0], Q[sel, 1], c="#2e8b57", s=0.9, linewidths=0)
        ax.set_title(f"top-{j+1} candidate\n{size[i]} pts, s = {sv[i]:.2f}", fontsize=8)
    panel(axs[r, 4], y, f"final map ŷ (noisy-OR)\nlabel = '{lab}'")
    if g is not None:
        gc = np.where(g > .5, "#d93a32", GREY); panel(axs[r, 5], "#000", ""); axs[r, 5].cla(); axs[r, 5].set_aspect("equal"); axs[r, 5].axis("off")
        axs[r, 5].scatter(Q[:, 0], Q[:, 1], c=gc, s=0.8, linewidths=0); axs[r, 5].set_title(f"GT '{lab}' (red)", fontsize=8)
        inter = ((y >= .5) & (g > .5)).sum(); uni = ((y >= .5) | (g > .5)).sum(); out[lab]["iou@0.5"] = round(float(inter / max(uni, 1)), 3)
    axs[r, 0].text(-0.08, 0.5, f"label\n'{lab}'", transform=axs[r, 0].transAxes, ha="right", va="center", fontsize=10, weight="bold", color="#e39c37")
fig.suptitle(f"Same {M} candidates and the same g_i — only the label changes which discriminator w_a scores them (Ours v1, F_unseen_s0, knife)", fontsize=10, y=1.04)
o = "fig/F18_walkthrough_knife"; fig.savefig(o + ".png", dpi=200, bbox_inches="tight"); fig.savefig(o + ".pdf", bbox_inches="tight")
json.dump(out, open(o + ".json", "w"), indent=1); print(json.dumps(out))
