"""F16: 문장 결합 위치 비교 — Espresso-3D(이른 결합: 디코더 층마다 cross-attention) vs Ours v1(늦은 결합: 문장은 LLM 라벨로 마지막 점수에만)."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "mathtext.fontset": "dejavusans"})
GEO, TXT, BAD, OK, INK, MUT = "#4c78a8", "#e39c37", "#c0392b", "#2e8b57", "#222", "#666"
fig, axs = plt.subplots(2, 1, figsize=(11, 6.6), gridspec_kw=dict(hspace=0.18, height_ratios=[0.8, 1]))
def box(ax, x, y, w, h, t, c, fc=None, fs=8.5, lw=1.4, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", ec=c, fc=fc or "white", lw=lw))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")
def arr(ax, x0, y0, x1, y1, c=INK, lw=1.3, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=c, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))
axs[0].set_xlim(0, 100); axs[0].set_ylim(1, 40); axs[0].axis("off"); axs[1].set_xlim(0, 100); axs[1].set_ylim(-1, 40); axs[1].axis("off")

# ---------------- (a) Espresso-3D
ax = axs[0]
ax.text(0, 39, "(a) Espresso-3D (Affogato) — early fusion: the sentence is mixed into the part features at every decoder layer",
        fontsize=10, weight="bold", va="top")
box(ax, 1, 18, 11, 7, "point cloud\nX", GEO)
box(ax, 15, 18, 12, 7, "PartField\nfeatures F\n(N × 448)", GEO, fs=8)
arr(ax, 12, 21.5, 15, 21.5)
xs = [31, 44, 57, 70]
for j, x in enumerate(xs):
    box(ax, x, 17, 10, 9, f"decoder layer {j+1}\nself-attn +\ncross-attn to q", GEO, fc="#fbeee0", fs=7.5)
    arr(ax, (xs[j - 1] + 10) if j else 27, 21.5, x, 21.5, c=GEO)
    arr(ax, x + 5, 9.5, x + 5, 17, c=TXT, lw=1.6)
box(ax, 31, 3.5, 49, 6, "text tokens T(q)  (Recap-CLIP, every token of the raw sentence)", TXT, fc="#fdf3e4", fs=8)
box(ax, 3, 3.5, 22, 6, "sentence q\n“to carry the hot coffee…”", TXT, fs=8)
arr(ax, 25, 6.5, 31, 6.5, c=TXT)
box(ax, 84, 18, 14, 7, "per-point\nprobability ŷ", GEO)
arr(ax, 80, 21.5, 84, 21.5, c=GEO)
ax.text(55.5, 30.5, r"$h^{(\ell+1)} = h^{(\ell)} + \mathrm{CrossAttn}(h^{(\ell)},\,T(q)) + \mathrm{FFN}$   →   part representation depends on $q$",
        ha="center", fontsize=9, color=BAD)
ax.text(55.5, 27.4, "unseen phrasing changes h itself (sentence-template binding)", ha="center", fontsize=8.5, color=BAD, style="italic")

# ---------------- (b) Ours v1
ax = axs[1]
ax.text(0, 39, "(b) Ours v1 — late fusion: part features never see the sentence; the sentence enters once, as an affordance label",
        fontsize=10, weight="bold", va="top")
box(ax, 1, 22, 11, 7, "point cloud\nX", GEO)
box(ax, 15, 22, 12, 7, "PartField\n(frozen)", GEO)
box(ax, 30, 22, 13, 7, "Ward tree\n~200 part\ncandidates", GEO, fs=8)
box(ax, 46, 22, 14, 7, "node encoder\nself-attn ×4\n(same object only)", GEO, fc="#e8f1fa", fs=7.8)
box(ax, 63, 22, 9, 7, r"$g_i$" + "\n(q-free)", GEO, fs=8.5, bold=True)
for a0, a1 in [(12, 15), (27, 30), (43, 46), (60, 63)]: arr(ax, a0, 25.5, a1, 25.5, c=GEO)
ax.add_patch(plt.Rectangle((13.5, 20.5), 60, 10.5, fill=False, ls="--", ec=OK, lw=1.2))
ax.text(43.5, 32.0, "no sentence anywhere in this block → identical for any q", ha="center", fontsize=8.5, color=OK)
box(ax, 3, 4, 20, 6, "sentence q\n“to carry the hot coffee…”", TXT, fs=8)
box(ax, 27, 4, 12, 6, "LLM (frozen)\nQwen3-8B", TXT, fc="#fdf3e4", fs=8)
box(ax, 43, 4, 10, 6, "label â\n“grasp”", TXT, fs=8.5, bold=True)
box(ax, 57, 4, 15, 6, "bank of 18 " + r"$w_a$" + "\n(shared across\ncategories)", TXT, fc="#fdf3e4", fs=7.6)
for a0, a1 in [(23, 27), (39, 43), (53, 57)]: arr(ax, a0, 7, a1, 7, c=TXT)
ax.add_patch(plt.Circle((78, 16), 2.6, fc="white", ec=INK, lw=1.4)); ax.text(78, 16, "·", ha="center", va="center", fontsize=18)
arr(ax, 72, 25.5, 76.4, 18.0, c=GEO); arr(ax, 72, 7, 76.4, 14.0, c=TXT)
ax.text(90.5, 22.2, "only meeting point of q", ha="center", fontsize=7.5, color=MUT)
box(ax, 83, 12.5, 15, 7, r"$s_i=\sigma(w_{\hat a}^{\top} g_i + b_{\hat a})$" + "\n→ noisy-OR\n→ per-point ŷ", GEO, fs=7.8)
arr(ax, 80.6, 16, 83, 16, c=INK)
ax.text(50, 0.2, r"$p(m\,|\,q,X)\;\approx\;\sum_a p(a\,|\,q)\;p(m\,|\,a,X)$" + "        (part term is conditionally independent of q given a)",
        ha="center", fontsize=9, color=OK)
out = "fig/F16_fusion_comparison"; fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight"); print(out)
