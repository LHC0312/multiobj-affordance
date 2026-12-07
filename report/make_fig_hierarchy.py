"""F15: 부위 후보가 만들어지는 과정 — Ward 계층 트리를 물체 그림으로 펼친 것. 캐시된 PartField 특징만 사용(GPU 없음).
각 칸 = 후보 하나(초록 한 색). 위 4단계(깊이 0–3)를 전부 펼친다. 자식은 항상 부모 안에 있다(후보끼리는 서로소이거나 포함).
usage: python make_fig_hierarchy.py [class aff idx]   기본: knife grasp 7"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.cluster.hierarchy import linkage
sys.path.insert(0, "/home/super/capstone/아포던스/src")
from espresso.laso_multi import LasoMulti
ROOT = "/home/super/capstone/아포던스/data/LASO/LASO_dataset"; C = "/home/super/capstone/아포던스/runs_multi/cache"
cls, aff, k_ = (sys.argv[1], sys.argv[2], int(sys.argv[3])) if len(sys.argv) > 3 else ("knife", "grasp", 7)
DEPTH = 3; MIN = 16
D = LasoMulti(ROOT, "test"); sids = json.load(open(f"{C}/sids_test.json")); F = np.load(f"{C}/feats_test.npy", mmap_mode="r")
an = [a for a in D.anno if a["class"] == cls and a["affordance"] == aff][k_]
sid = str(an["shape_id"]); X = D.points(sid); gt = np.asarray(an["mask"], np.float32) > 0.5; n = len(X)
f = np.asarray(F[sids.index(sid)], np.float64); f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
Z = linkage(f, "ward"); root = 2 * n - 2
size = np.r_[np.ones(n, int), Z[:, 3].astype(int)]
def kids(k): return [int(x) for x in Z[k - n, :2]] if k >= n else []
mem = {}
def pts(k):
    if k < n: return np.array([k])
    if k not in mem: mem[k] = np.r_[pts(kids(k)[0]), pts(kids(k)[1])]
    return mem[k]
def iou(k):
    s = np.zeros(n, bool); s[pts(k)] = True; return (s & gt).sum() / max((s | gt).sum(), 1)
n_cand = int((size >= MIN).sum())
best = max((k for k in range(n, 2 * n - 1) if size[k] >= MIN), key=iou)

# 트리 배치: 깊이 DEPTH까지 전부 펼침. 잎 칸 x = 순서, 부모 x = 자식 평균
levels = [[root]]
for d in range(DEPTH):
    levels.append([c for k in levels[-1] for c in (kids(k) if size[k] >= 2 * MIN else [])])
pos = {}
for i, k in enumerate(levels[-1]): pos[k] = i
for d in range(DEPTH - 1, -1, -1):
    for k in levels[d]:
        ch = [c for c in kids(k) if c in pos]; pos[k] = np.mean([pos[c] for c in ch]) if ch else (max(pos.values()) + 1)
W = len(levels[-1])

# 2D 옆모습: PCA 주축 가로, 둘째 축 세로; 정답 부위를 왼쪽에
P = X - X.mean(0); U = np.linalg.svd(P, full_matrices=False)[2]; Q = P @ U[:2].T
if Q[gt, 0].mean() > 0: Q[:, 0] *= -1
xr = (Q[:, 0].min(), Q[:, 0].max()); yr = (Q[:, 1].min(), Q[:, 1].max()); asp = (yr[1] - yr[0]) / (xr[1] - xr[0])
GREY, GREEN, RED = "#d4d4d4", "#2e8b57", "#d93a32"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
cw, ch_ = 1.7, 1.0                                    # 칸 너비·높이(인치)
fig = plt.figure(figsize=(cw * W + 0.6, ch_ * (DEPTH + 1) + 2.2))
FW, FH = fig.get_size_inches()
def cell_box(k, d):                                      # figure 좌표의 칸 상자
    x0 = (0.3 + pos[k] * cw) / FW; y0 = 1 - (0.75 + (d + 1) * ch_) / FH
    return [x0, y0, (cw - 0.1) / FW, (ch_ - 0.42) / FH]
def draw(k, d):
    ax = fig.add_axes(cell_box(k, d)); ax.set_aspect("equal"); ax.axis("off")
    pad = 0.04 * (xr[1] - xr[0]); ax.set_xlim(xr[0] - pad, xr[1] + pad); ax.set_ylim(yr[0] - pad, yr[1] + pad)
    s = np.zeros(n, bool); s[pts(k)] = True
    ax.scatter(Q[~s, 0], Q[~s, 1], c=GREY, s=0.6, linewidths=0); ax.scatter(Q[s, 0], Q[s, 1], c=GREEN, s=0.8, linewidths=0)
    hl = k == best
    ax.set_title(f"{size[k]} pts" + (f"\nbest match, IoU {iou(k):.2f}" if hl else ""), fontsize=7.5, color=RED if hl else "#333", pad=1,
                 weight="bold" if hl else "normal")
    if hl:
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=ax.transAxes, boxstyle="round,pad=0.04", fill=False, ec=RED, lw=1.6, clip_on=False))
# 연결선: ㄱ자(부모 아래 중앙 → 중간 높이 가로선 → 자식 위 중앙)
for d in range(DEPTH):
    for k in levels[d]:
        bx = cell_box(k, d); ch = [c for c in kids(k) if c in levels[d + 1]]
        if not ch: continue
        px, py = bx[0] + bx[2] / 2, bx[1] - 0.006
        cbs = [cell_box(c, d + 1) for c in ch]; cy = cbs[0][1] + cbs[0][3] + 0.32 / FH
        my = (py + cy) / 2
        fig.add_artist(plt.Line2D([px, px], [py, my], color="#888", lw=0.9))
        xs = [cb[0] + cb[2] / 2 for cb in cbs]
        fig.add_artist(plt.Line2D([min(xs), max(xs)], [my, my], color="#888", lw=0.9))
        for x in xs: fig.add_artist(plt.Line2D([x, x], [my, cy], color="#888", lw=0.9))
for d, lv in enumerate(levels):
    for k in lv: draw(k, d)
    fig.text(0.004, 1 - (0.75 + (d + 0.62) * ch_) / FH, f"depth {d}", fontsize=8, color="#666", rotation=90, va="center")
# 정답 참고 칸
ax = fig.add_axes([0.3 / FW, 1 - (0.75 + ch_) / FH, (cw * 1.3) / FW, (ch_ - 0.42) / FH]); ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(*xr); ax.set_ylim(*yr)
ax.scatter(Q[~gt, 0], Q[~gt, 1], c=GREY, s=0.6, linewidths=0); ax.scatter(Q[gt, 0], Q[gt, 1], c=RED, s=0.8, linewidths=0)
ax.set_title(f"reference: GT '{aff}' (red)", fontsize=7.5, color=RED, pad=1)
fig.suptitle(f"How part candidates are built: PartField features → Ward hierarchy, shown on the {cls} (top 4 levels)", fontsize=10, y=1 - 0.18 / FH)
fig.text(0.5, 0.35 / FH, f"Each box is one candidate (green). Every node with ≥{MIN} points is a candidate: {n_cand} for this {cls}; only the top 4 levels are drawn.\n"
         "A child is always inside its parent, so two candidates are either disjoint or nested — never partially overlapping.\n"
         "The sentence is not used here; the model later scores every candidate with the affordance discriminator w_a.",
         ha="center", fontsize=8, color="#444")
out = "fig/F15_part_hierarchy"; fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
print(out, "candidates", n_cand, "best", size[best], round(iou(best), 3), "levels", [len(l) for l in levels])
