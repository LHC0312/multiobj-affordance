"""F15: Ward 계층 부위 후보 — 실제 Ward 병합 거리(로그 축) 위의 덴드로그램 + Mitsuba 렌더 썸네일(render_pc 규약, _render_v4/)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
RD = "_render_v4"; J = json.load(open(f"{RD}/ward_nodes.json")); nodes = J["nodes"]; H = {d["k"]: d["h"] for d in nodes}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
leaves = [d["k"] for d in nodes if d["depth"] == 3]; X = {k: 3.9 * i for i, k in enumerate(leaves)}
for dep in (2, 1, 0):
    for d in nodes:
        if d["depth"] == dep: X[d["k"]] = float(np.mean([X[c] for c in d["kids"]]))
best = max(nodes, key=lambda d: d["iou"])["k"]
fig, ax = plt.subplots(figsize=(17, 8.4)); ax.set_yscale("log")
BLUE = "#3f6c9c"
for d in nodes:
    if d["depth"] < 3:
        xs = [X[c] for c in d["kids"]]; yp = H[d["k"]]
        ax.plot([min(xs), max(xs)], [yp, yp], color=BLUE, lw=1.8, zorder=1, solid_capstyle="butt")
        for c in d["kids"]: ax.plot([X[c], X[c]], [yp, H[c]], color=BLUE, lw=1.8, zorder=1)
        ax.plot([X[d["k"]]], [yp], "o", color=BLUE, ms=4, zorder=2)
for d in nodes:
    k = d["k"]; im = np.asarray(Image.open(f"{RD}/w_n{k}.png")); y = H[k]
    ab = AnnotationBbox(OffsetImage(im, zoom=0.22), (X[k], y), xybox=(0, -2), xycoords="data", boxcoords="offset points",
                        box_alignment=(0.5, 1.0), frameon=(k == best), pad=0.12,
                        bboxprops=dict(edgecolor="#b0392b", lw=2, boxstyle="round,pad=0.2"), zorder=3)
    ax.add_artist(ab)
    ax.annotate(f"{d['size']} pts" + ("  ·  IoU 0.93 with GT" if k == best else ""), (X[k], y), xytext=(0, -27), textcoords="offset points",
                ha="center", va="top", fontsize=8, color="#b0392b" if k == best else "#5a6273", weight="bold" if k == best else "normal", zorder=5, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
hs = sorted(H.values(), reverse=True)
for kc in (2, 4, 8):
    hc = np.sqrt(hs[kc - 2] * hs[kc - 1])
    ax.axhline(hc, color="#9aa1ad", ls=(0, (2, 3)), lw=1, zorder=0)
    ax.text(X[leaves[-1]] + 3.0, hc, f"cut here → {kc} clusters", va="center", ha="left", fontsize=8.5, color="#5a6273")
ax.set_xlim(-2.4, X[leaves[-1]] + 6.8); ax.set_ylim(min(H.values()) * 0.42, max(H.values()) * 1.6)
ax.set_yticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"]); ax.set_ylabel("Ward merge distance Δ  (log scale)")
ax.set_xticks([]); [ax.spines[s].set_visible(False) for s in ("top", "right", "bottom")]
gt = np.asarray(Image.open(f"{RD}/w_gt.png"))
ax.add_artist(AnnotationBbox(OffsetImage(gt, zoom=0.22), (X[leaves[0]] - 0.2, max(H.values()) * 1.05), frameon=True, pad=0.2,
                             bboxprops=dict(edgecolor="#cfd4dc", lw=1, boxstyle="round,pad=0.2"), zorder=3))
ax.annotate("ground truth 'grasp'", (X[leaves[0]] - 0.2, max(H.values()) * 1.05), xytext=(0, 22), textcoords="offset points", ha="center", fontsize=8.5, color="#b0392b")
fig.text(0.07, 0.015,
         "Ward linkage, bottom-up on L2-normalised PartField features of the 2,048 points: repeatedly merge the two clusters A, B with the smallest "
         "Δ(A,B) = √(2|A||B|/(|A|+|B|)) · ‖μ_A − μ_B‖,\ni.e. the merge that adds the least within-cluster variance. Node height = Δ of its merge. "
         f"Every node with ≥ 16 points is a part candidate ({J['n_cand']} for this knife; top 4 levels drawn). Orange = points of that candidate. "
         "A child is always inside its parent,\nso candidates are disjoint or nested, never partially overlapping. The sentence is not used here.",
         fontsize=8.4, color="#1c2230", linespacing=1.5, va="bottom")
o = "fig/F15_part_hierarchy"; fig.savefig(o + ".png", dpi=200, bbox_inches="tight"); fig.savefig(o + ".pdf", bbox_inches="tight"); print(o)
