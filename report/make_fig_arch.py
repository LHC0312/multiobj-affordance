"""F24 Espresso-3D 구조도, F25 Ours v1 구조도. 같은 장면(2692, mug–grasp, 처음 보는 조합)을 따라간다. 렌더: _render_b3(F14), _render_v6/v7."""
import json, numpy as np
from figkit import *
B3, V6, V7 = "_render_b3", "_render_v6", "_render_v7"
NAMES = ["earphone", "microwave", "bed", "mug"]
Q = "“I'm picking up the brew from the stove;\nwhich part is cool enough to hold?”"
WORDS = ["I'm", "picking", "up", "the", "brew", "from", "the", "stove", "which", "part", "is", "cool", "enough", "to", "hold"]
TOKC = ["#f3d3a3", "#eebd7a", "#f6dfbd", "#e9ab55", "#f1c98f"]

def scene_grid(ax, x0, y0, paths, cell=0.62, labels=True, frame_k=None, fs=7.2):
    pos = [(0, 1), (1, 1), (0, 0), (1, 0)]
    for k, p in enumerate(paths):
        cx = x0 + pos[k][0] * (cell + 0.06) + cell / 2; cy = y0 + pos[k][1] * (cell + 0.2) + cell / 2
        img(ax, p, cx, cy, h=cell * 0.92)
        if labels: text(ax, cx, cy - cell / 2 - 0.07, NAMES[k], fs=fs, c=MUT)
        if frame_k == k: box(ax, cx - cell / 2 - 0.02, cy - cell / 2 - 0.02, cell + 0.04, cell + 0.04, GEO, fc="none", lw=1.4, r=0.05, z=4)
    return x0 + 2 * cell + 0.06, y0 + 2 * cell + 0.2

# ====================================================================== F24 Espresso-3D
fig, ax = canvas(14, 5.6)
text(ax, 7, 5.35, "Espresso-3D (Affogato)  —  early fusion: the sentence is mixed into the point features at every decoder layer", fs=11.5, w="bold")
# input
box(ax, 0.2, 0.25, 2.25, 4.7, MUT, fc="#fafbfc", lw=1, r=0.12)
text(ax, 1.32, 4.7, "Input", fs=10, w="bold")
scene_grid(ax, 0.32, 2.55, [f"{B3}/s2692_o{k}_GT.png" if k < 3 else f"{V7}/mug_grey.png" for k in range(4)], cell=0.95, fs=7.5)
text(ax, 1.32, 1.55, Q, fs=7.6, st="italic", c=INK, linespacing=1.3)
text(ax, 1.32, 0.75, "objects: point clouds (xyz)\nsentence: no object name", fs=7.4, c=MUT, linespacing=1.3)
# encoders
box(ax, 2.85, 3.55, 1.35, 0.95, GEO, fc=FRZ, ls="--"); text(ax, 3.52, 4.13, "PartField", fs=9, w="bold", c=GEO); text(ax, 3.52, 3.82, "point encoder  ❄", fs=7.6, c=MUT)
box(ax, 2.85, 1.0, 1.35, 0.95, TXT, fc=FRZ, ls="--"); text(ax, 3.52, 1.58, "Recap-CLIP", fs=9, w="bold", c=TXT); text(ax, 3.52, 1.27, "text encoder  ❄", fs=7.6, c=MUT)
arrow(ax, (2.45, 4.02), (2.85, 4.02), c=GEO); arrow(ax, (2.45, 1.47), (2.85, 1.47), c=TXT)
# point features
scene_grid(ax, 4.45, 2.75, [f"{V6}/pf_o{k}.png" for k in range(4)], cell=0.82, labels=False)
text(ax, 5.35, 2.45, "per-point features F\n(2,048 × 448 per object, PCA → RGB)", fs=7.4, c=MUT, linespacing=1.3)
arrow(ax, (4.2, 4.02), (4.45, 4.02), c=GEO)
# tokens
toks = tokens(ax, 4.4, 1.3, 15, 0.13, TOKC, gap=0.012)
for (tx, ty), w_ in zip(toks, WORDS):
    if w_ in ("brew", "stove", "cool", "hold"): text(ax, tx, ty + 0.12, w_, fs=6.2, c=TXT, rotation=55, ha="left", va="bottom")
text(ax, 5.38, 2.0, "token features T(q)  (77 tokens)", fs=7.4, c=MUT)
arrow(ax, (4.2, 1.37), (4.38, 1.37), c=TXT)
# decoder stack
box(ax, 6.45, 0.6, 3.15, 4.35, GEO, fc=GEO_S, lw=1, r=0.12, z=0)
text(ax, 8.02, 4.72, "Transformer decoder  × L  (trained)", fs=9.5, w="bold", c=GEO)
xs = [6.7, 7.45, 8.2, 8.95]
for i, x in enumerate(xs):
    box(ax, x, 2.2, 0.55, 2.2, GEO, fc="white", lw=1.2, r=0.06, z=2)
    for j, (lab, c) in enumerate([("FFN", GEO), ("self-attn", GEO), ("cross-attn", TXT)]):
        box(ax, x + 0.05, 2.28 + j * 0.7, 0.45, 0.6, c, fc=(TXT_S if c == TXT else "#f7f9fc"), lw=0.9, r=0.04, z=3)
        text(ax, x + 0.275, 2.58 + j * 0.7, lab, fs=6.4, c=c, rotation=90)
    text(ax, x + 0.275, 4.55, f"layer {i+1}", fs=7, c=MUT)
    arrow(ax, (x + 0.275, 1.15), (x + 0.275, 2.25), c=TXT, lw=1.6)
    if i < 3: arrow(ax, (x + 0.55, 3.3), (x + 0.75, 3.3), c=GEO, lw=1.2)
ax.plot([4.4, 9.25], [1.15, 1.15], color=TXT, lw=1.6, zorder=1); ax.plot([6.32, 6.32], [1.15, 1.37], color=TXT, lw=1.6, zorder=1)
arrow(ax, (6.26, 3.3), (6.7, 3.3), c=GEO, lw=1.3)
badge(ax, 9.45, 1.15, "1"); text(ax, 7.95, 0.82, "sentence enters every layer → features h depend on q", fs=7.6, c=BAD)
# output
arrow(ax, (9.5, 3.3), (9.95, 3.3), c=GEO, lw=1.3)
box(ax, 9.95, 2.1, 0.55, 2.4, GEO, fc="white", r=0.06); text(ax, 10.22, 3.3, "per-point head  σ(·)", fs=7, c=GEO, rotation=90)
arrow(ax, (10.5, 3.3), (10.75, 3.3), c=GEO, lw=1.3)
box(ax, 10.75, 0.25, 3.05, 4.7, MUT, fc="#fafbfc", lw=1, r=0.12)
text(ax, 12.27, 4.7, "Output: per-point probability ŷ", fs=10, w="bold")
scene_grid(ax, 11.05, 2.35, [f"{B3}/s2692_o{k}_O.png" for k in range(4)], cell=1.05, frame_k=3, fs=7.5)
badge(ax, 11.0, 1.95, "2"); text(ax, 11.18, 1.95, "points scored one by one;\nno part unit — mug body lit, handle missed", fs=7.3, c=BAD, ha="left", linespacing=1.25)
badge(ax, 11.0, 1.05, "3"); text(ax, 11.18, 1.05, "abstain if max ŷ < 0.5  →  confuses\n“unseen pair” with “no object”", fs=7.3, c=BAD, ha="left", linespacing=1.25)
text(ax, 12.27, 0.45, "this scene: aIoU 2.4 (target mug, wrong part)", fs=7.3, c=MUT)
text(ax, 0.2, 0.05, "❄ frozen.  Red numbers = failure points analysed in Sec. 4.  Renders: real test scene (mug–grasp, held-out pair), seed 0.", fs=7.4, c=MUT, ha="left", va="bottom")
fig.savefig("fig/F24_espresso_arch.png", dpi=220); fig.savefig("fig/F24_espresso_arch.pdf"); print("F24")

# ====================================================================== F25 Ours v1
SC = json.load(open(f"{V6}/scores.json")); INF = json.load(open(f"{V6}/info.json"))
fig, ax = canvas(15, 7.6)
text(ax, 7.5, 7.35, "Ours v1  —  part features never see the sentence; the sentence enters once, as an affordance label", fs=11.5, w="bold")
# input column
box(ax, 0.2, 0.3, 2.25, 6.75, MUT, fc="#fafbfc", lw=1, r=0.12); text(ax, 1.32, 6.8, "Input", fs=10, w="bold")
scene_grid(ax, 0.32, 4.6, [f"{B3}/s2692_o{k}_GT.png" if k < 3 else f"{V7}/mug_grey.png" for k in range(4)], cell=0.95, fs=7.5)
text(ax, 1.32, 3.35, Q, fs=7.6, st="italic", linespacing=1.3)
# lanes
for y0, h, c, fc, t in [(4.45, 2.6, GEO, GEO_S, "① part branch — per object, sentence-free"), (2.55, 1.75, TXT, TXT_S, "② label branch — the only path from q to part scores"),
                        (0.3, 2.1, SEL, SEL_S, "③ object selection & abstention (Stage A, reads q)")]:
    box(ax, 2.65, y0, 9.25, h, c, fc=fc, lw=0.8, r=0.1, z=0); text(ax, 2.78, y0 + h - 0.16, t, fs=8.6, c=c, w="bold", ha="left")
# ① part branch
box(ax, 2.85, 5.05, 1.15, 0.95, GEO, fc=FRZ, ls="--"); text(ax, 3.42, 5.65, "PartField", fs=8.8, w="bold", c=GEO); text(ax, 3.42, 5.32, "per object  ❄", fs=7.3, c=MUT)
arrow(ax, (2.45, 5.55), (2.85, 5.55), c=GEO)
img(ax, f"{V6}/pf_o3.png", 4.55, 5.55, h=0.95); text(ax, 4.55, 4.88, "features\n(PCA→RGB)", fs=6.8, c=MUT, linespacing=1.2)
arrow(ax, (4.0, 5.55), (4.2, 5.55), c=GEO); arrow(ax, (4.95, 5.55), (5.2, 5.55), c=GEO)
# mini Ward tree with real node renders
tx = {"root": 6.35, "body": 5.75, "handle": 6.95, "small1": 6.65, "small2": 7.4}
ty = {"root": 6.25, "body": 5.15, "handle": 5.15}
ax.plot([5.75, 6.95], [5.72, 5.72], color=GEO, lw=1.3, zorder=1); ax.plot([6.35, 6.35], [5.72, 5.95], color=GEO, lw=1.3, zorder=1)
for kk in ("body", "handle"): ax.plot([tx[kk], tx[kk]], [5.72, 5.5], color=GEO, lw=1.3, zorder=1)
for kk in ("root", "body", "handle"):
    img(ax, f"{V6}/mug_{kk}.png", tx[kk], ty[kk], h=0.62)
    text(ax, tx[kk] + 0.38, ty[kk] - 0.2, f"{INF[kk]['size']}", fs=6.6, c=MUT, ha="left")
text(ax, 6.35, 4.62, f"Ward tree → {INF['n_cand']} nodes ≥ 16 pts\n= part candidates (all scales)", fs=7, c=MUT, linespacing=1.2)
text(ax, 7.65, 5.15, "…", fs=14, c=GEO)
arrow(ax, (7.85, 5.55), (8.15, 5.55), c=GEO)
box(ax, 8.15, 4.95, 1.4, 1.2, GEO, fc="white"); text(ax, 8.85, 5.82, "node encoder", fs=8.5, w="bold", c=GEO)
text(ax, 8.85, 5.42, "4× self-attn + FFN\nwithin the object", fs=7, c=MUT, linespacing=1.2)
arrow(ax, (9.55, 5.55), (9.8, 5.55), c=GEO)
tokens(ax, 9.82, 6.3, 7, 0.14, ["#9ec1e3", "#6e9fcf", "#c5dbef", "#4f86c0", "#a9c8e6"], gap=0.03, vertical=True)
text(ax, 10.25, 5.9, r"$g_i\in\mathbb{R}^{256}$" + "\none per\ncandidate", fs=7.2, c=GEO, ha="left", linespacing=1.2)
badge(ax, 6.55, 6.89, "2", c=OK); text(ax, 6.73, 6.89, "part candidates instead of single points", fs=7.3, c=OK, ha="left")
# ② label branch
ax.plot([2.25, 2.85], [3.25, 3.25], color=TXT, lw=1.3); arrow(ax, (2.45, 3.25), (2.85, 3.25), c=TXT)
box(ax, 2.85, 2.8, 1.45, 0.9, TXT, fc=FRZ, ls="--"); text(ax, 3.57, 3.4, "LLM  ❄", fs=8.8, w="bold", c=TXT); text(ax, 3.57, 3.08, "Qwen3-8B few-shot", fs=7, c=MUT)
arrow(ax, (4.3, 3.25), (4.6, 3.25), c=TXT)
box(ax, 4.6, 3.03, 0.95, 0.44, TXT, fc="white", r=0.2); text(ax, 5.07, 3.25, f"“{SC['label']}”", fs=9, w="bold", c=TXT)
arrow(ax, (5.55, 3.25), (5.8, 3.25), c=TXT)
cols = ["#f3e3cc"] * 18; cols[3] = TXT
tokens(ax, 5.82, 3.18, 18, 0.12, cols, gap=0.015); text(ax, 6.95, 2.92, "one-hot over 18 affordances", fs=6.8, c=MUT)
arrow(ax, (8.1, 3.25), (8.35, 3.25), c=TXT)
bank = ["#cfdcea", "#e8cfc2", "#d7e6d0", "#e8dcb5", "#d4cde6", "#e4d0dd"]
for i in range(18):
    hi = i == 3; ax.add_patch(Rectangle((8.4 + i * 0.075, 2.95), 0.06, 0.62, fc=TXT if hi else bank[i % 6], ec=BAD if hi else "none", lw=1.2, zorder=4))
text(ax, 9.07, 2.75, "bank of 18 discriminators " + r"$w_a$" + ", shared by all categories", fs=6.8, c=MUT)
badge(ax, 7.35, 4.14, "1", c=OK); text(ax, 7.53, 4.14, "sentence → one label; no cross-attention into part features", fs=7.3, c=OK, ha="left")
# meet
ax.add_patch(Circle((10.85, 3.95), 0.2, fc="white", ec=INK, lw=1.4, zorder=6)); text(ax, 10.85, 3.95, "·", fs=18, z=7)
arrow(ax, (10.0, 5.2), (10.72, 4.1), c=GEO); arrow(ax, (9.72, 3.27), (10.66, 3.88), c=TXT)
text(ax, 10.85, 3.5, r"$s_i=\sigma(w_{grasp}^{\top}g_i+b)$", fs=8, c=INK)
# candidate scores (real)
for j, kk in enumerate(("handle", "body", "root")):
    cx = 12.35 + j * 0.85; img(ax, f"{V6}/mug_{kk}.png", cx, 5.15, h=0.7)
    text(ax, cx, 4.62, f"s = {SC[kk]['s']:.3f}", fs=7.2, c=OK if kk == "handle" else MUT, w="bold" if kk == "handle" else "normal")
text(ax, 13.2, 5.75, "candidate scores (real, this scene)", fs=7.6, c=INK)
arrow(ax, (11.05, 4.05), (11.95, 4.95), c=INK)
# ③ Stage A
for k in range(4): img(ax, f"{B3}/s2692_o{k}_GT.png" if k < 3 else f"{V7}/mug_grey.png", 3.05 + k * 0.58, 1.25, h=0.5)
ax.add_patch(Rectangle((5.35, 1.03), 0.42, 0.42, fc="white", ec=SEL, lw=1.2, zorder=4)); text(ax, 5.56, 1.24, "∅", fs=10, c=SEL)
text(ax, 4.2, 0.72, "object tokens + ∅  (+ candidate tokens)", fs=6.9, c=MUT)
arrow(ax, (5.85, 1.25), (6.15, 1.25), c=SEL)
box(ax, 6.15, 0.75, 1.9, 1.0, SEL, fc="white"); text(ax, 7.1, 1.43, "Stage A", fs=8.8, w="bold", c=SEL); text(ax, 7.1, 1.07, "4× cross-attn to q\n+ self-attn + FFN", fs=6.9, c=MUT, linespacing=1.2)
ax.plot([0.55, 0.55, 6.3, 6.3], [3.0, 2.48, 2.48, 1.75], color=TXT, lw=1.2, ls=(0, (3, 2)), zorder=1); text(ax, 2.0, 2.53, "raw sentence (Recap-CLIP tokens) → Stage A", fs=6.6, c=TXT, ha="left")
arrow(ax, (8.05, 1.25), (8.35, 1.25), c=SEL)
labs = list(SC["pi"].keys()); vals = list(SC["pi"].values())
for i, (l, v) in enumerate(zip(labs, vals)):
    x = 8.5 + i * 0.6; ax.add_patch(Rectangle((x, 0.7), 0.36, 1.0 * v + 0.01, fc=SEL if l == "mug" else "#cdb9da", zorder=4))
    text(ax, x + 0.18, 0.58, l if l != "microwave" else "micro.", fs=6.4, c=MUT); text(ax, x + 0.18, 0.72 + v + 0.1, f"{v:.3f}" if v > 0.01 else "", fs=6.4, c=SEL)
text(ax, 9.7, 1.95, "π over {∅, objects}", fs=7.4, c=SEL)
badge(ax, 7.2, 2.24, "3", c=OK); text(ax, 7.38, 2.24, "abstain only through object-level π (∅)", fs=7.3, c=OK, ha="left")
# output column
box(ax, 12.0, 0.3, 2.8, 3.85, MUT, fc="#fafbfc", lw=1, r=0.12); text(ax, 13.4, 3.92, "Output ŷ", fs=10, w="bold")
arrow(ax, (11.9, 1.25), (12.15, 1.6), c=SEL); arrow(ax, (13.2, 4.45), (13.2, 4.15), c=INK)
scene_grid(ax, 12.15, 1.45, [f"{B3}/s2692_o{k}_F.png" for k in range(4)], cell=0.98, frame_k=3, fs=7)
text(ax, 13.4, 0.6, r"$\hat y(x)=\pi_{k(x)}\,[1-\prod_{i\ni x}(1-s_i)]$", fs=8, c=INK)
text(ax, 13.4, 0.38, "this scene: aIoU 14.7 (handle found)", fs=7, c=OK)
text(ax, 0.2, 0.05, "❄ frozen; everything else trained.  Green numbers = fixes for failure points 1–3 of Espresso-3D.  All renders and numbers are from the real model (F_unseen_s0, open-LLM label) on the same scene.",
     fs=7.3, c=MUT, ha="left", va="bottom")
fig.savefig("fig/F25_ours_arch.png", dpi=220); fig.savefig("fig/F25_ours_arch.pdf"); print("F25")
