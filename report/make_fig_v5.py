"""F19(과제 예시)·F18(칼 따라가기) 조립 — Mitsuba 렌더(_render_v5, render_pc 규약), F14와 같은 양식."""
import json, pickle, textwrap, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from render_pc import CSTOPS
RD = "_render_v5"; R = "/home/super/capstone/아포던스"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
BLUE, PURP, RED, MUT = "#2f6aa3", "#7c4f93", "#b0392b", "#5a6273"
def sq(path, pad=0.04):
    im = Image.open(path); S = int(max(im.size) * (1 + pad)); c = Image.new("RGB", (S, S), "white")
    c.paste(im, ((S - im.width) // 2, S - im.height - int(S * pad / 2))); return np.asarray(c)
def frame(ax, col=None, lw=1.4):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(col is not None); s.set_color(col or "w"); s.set_linewidth(lw)
cm = LinearSegmentedColormap.from_list("gt", [(0, CSTOPS[0]), (0.5, CSTOPS[1]), (1, CSTOPS[2])])

# ---------------- F19
S = pickle.load(open(f"{R}/runs_multi/test_scenes_intent_v2_s0.pkl", "rb"))
anno = pickle.load(open(f"{R}/data/LASO/LASO_dataset/anno_test.pkl", "rb")); cls_of = {str(a["shape_id"]): a["class"] for a in anno}
affs = {}
for a in anno: affs.setdefault(a["class"], set()).add(a["affordance"])
J = [2580, 2588, 2350]
TAG = ["(a) Positive · held-out pair", "(b) Negative · same sentence", "(c) Positive · new category"]
fig = plt.figure(figsize=(11, 7.6))
G = fig.add_gridspec(3, 5, width_ratios=[1.5, 1, 1, 1, 1], hspace=0.55, wspace=0.06, left=0.01, right=0.99, top=0.95, bottom=0.12)
for r, j in enumerate(J):
    s = S[j]; K = len(s["sids"])
    ax = fig.add_subplot(G[r, 0]); ax.axis("off")
    ax.text(0, 1.0, TAG[r], fontsize=9.5, weight="bold", va="top", transform=ax.transAxes)
    ax.text(0, 0.80, f"pair: {s['cls']} – {s['aff']}" if not s["negative"] else f"sentence of: {s['cls']} – {s['aff']}", fontsize=8, color=MUT, va="top", transform=ax.transAxes)
    ax.text(0, 0.62, "\n".join(textwrap.wrap(f"“{s['q']}”", 32)), fontsize=8.6, style="italic", va="top", transform=ax.transAxes, linespacing=1.3)
    ans = "answer: abstain (no object fits)" if s["negative"] else f"answer: {s['aff']} part of the {s['cls']}"
    ax.text(0, 0.06, ans, fontsize=8.6, color=RED, weight="bold", va="bottom", transform=ax.transAxes)
    for k in range(4):
        a2 = fig.add_subplot(G[r, k + 1]); frame(a2)
        if k >= K: a2.axis("off"); continue
        tgt = (k == s["target"]) and not s["negative"]; name = cls_of[s["sids"][k]]; comp = (s["aff"] in affs[name]) and not tgt
        a2.imshow(sq(f"{RD}/t{j}_o{k}.png")); frame(a2, BLUE if tgt else None, 1.6)
        a2.set_title(name + ("  (target)" if tgt else ""), fontsize=8.8, color=BLUE if tgt else (PURP if comp else "#333"), weight="bold" if tgt else "normal", pad=2)
        if comp: a2.text(0.5, -0.06, f"also affords '{s['aff']}'", transform=a2.transAxes, ha="center", va="top", fontsize=7.8, color=PURP)
cax = fig.add_axes([0.04, 0.05, 0.16, 0.012]); cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal")
cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=7); cax.set_title("ground-truth affordance score", fontsize=7.8, pad=2)
fig.text(0.26, 0.055, "Real test scenes of LASO-Multi (intent v2); each object normalized and shown in its own panel, target framed in blue.\n"
         "Purple: a competitor that affords the same action, so the action alone cannot pick the object. The sentence never names the object.",
         fontsize=7.8, color=MUT, va="center", linespacing=1.35)
fig.savefig("fig/F19_task_examples.png", dpi=220); fig.savefig("fig/F19_task_examples.pdf"); print("F19")

# ---------------- F18 (rows = top-1..4, final map, GT; columns = grasp | cut; wide panels for the thin knife)
info = json.load(open(f"{RD}/info.json"))
def wide(path):
    im = Image.open(path); W, Hh = im.size; c = Image.new("RGB", (W + 20, int((W + 20) / 5.2)), "white")
    c.paste(im, (10, (c.height - Hh) // 2)); return np.asarray(c)
rows = [f"top-{i+1}" for i in range(4)] + ["final", "gt"]
fig = plt.figure(figsize=(12, 7.4))
G = fig.add_gridspec(6, 3, width_ratios=[0.42, 1, 1], hspace=0.42, wspace=0.05, left=0.01, right=0.99, top=0.9, bottom=0.07)
for c, lab in enumerate(("grasp", "cut")):
    h = fig.add_subplot(G[0, c + 1]); h.axis("off")
    for r, rn in enumerate(rows):
        a2 = fig.add_subplot(G[r, c + 1]); frame(a2, "#2b7a4b" if rn == "final" else None, 1.6)
        if rn.startswith("top"):
            k, n, sv = info[lab]["top"][r]; a2.imshow(wide(f"{RD}/k_{lab}_top{r}.png")); t = f"{n} pts · s = {sv:.2f}"
        elif rn == "final": a2.imshow(wide(f"{RD}/k_{lab}_map.png")); t = "noisy-OR over all 209 candidates"
        else: a2.imshow(wide(f"{RD}/k_{lab}_gt.png")); t = "LASO annotation"
        a2.text(0.99, 0.04, t, transform=a2.transAxes, ha="right", va="bottom", fontsize=8, color=MUT)
    fig.text(0.42 / 2.42 + (c + 0.5) / 2.42 * 0.98 + 0.0, 0.935, f"label = '{lab}'", ha="center", fontsize=11, weight="bold", color="#b8761b")
names = ["top-1 candidate", "top-2 candidate", "top-3 candidate", "top-4 candidate", "final map ŷ", "ground truth"]
for r, n in enumerate(names):
    ax = fig.add_subplot(G[r, 0]); ax.axis("off"); ax.text(0.95, 0.5, n, ha="right", va="center", fontsize=9.5, transform=ax.transAxes,
                                                           weight="bold" if r >= 4 else "normal", color="#2b7a4b" if r == 4 else "#1c2230")
fig.suptitle(f"Same {info['n_cand']} candidates and the same g_i; only the label changes which discriminator w_a scores them  (Ours v1, F_unseen_s0)", fontsize=10, y=0.995)
fig.text(0.01, 0.015, "Orange in candidate rows = points of that candidate (s_i = σ(w_a·LN(g_i)+b_a)). Final map normalized to its maximum for display; colour scale as in Fig. F19.",
         fontsize=7.8, color=MUT)
fig.savefig("fig/F18_walkthrough_knife.png", dpi=220); fig.savefig("fig/F18_walkthrough_knife.pdf"); print("F18")
