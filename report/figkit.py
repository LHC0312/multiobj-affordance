"""구조도 공용 도구: 데이터 좌표(가로 0–W, 세로 0–H, 1단위 = 1인치) 위에 렌더 이미지·상자·토큰·화살표를 놓는다."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from PIL import Image
INK, MUT, GEO, TXT, SEL, OK, BAD = "#1c2230", "#5a6273", "#3f6c9c", "#c47f1f", "#7c4f93", "#2b7a4b", "#b0392b"
GEO_S, TXT_S, SEL_S, OK_S, BAD_S, FRZ = "#e9f0f8", "#fbf0de", "#f2ecf6", "#e5f2ea", "#f9e6e3", "#eef0f3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "mathtext.fontset": "dejavusans"})
def canvas(W, H):
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); return fig, ax
def img(ax, path, cx, cy, h=None, w=None, z=3):
    im = Image.open(path).convert("RGB"); a = im.width / im.height
    if h is None: h = w / a
    if w is None: w = h * a
    ax.imshow(np.asarray(im), extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), zorder=z, interpolation="lanczos"); return w, h
def box(ax, x, y, w, h, ec, fc="white", lw=1.3, ls="-", r=0.08, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw, ls=ls, zorder=z))
def arrow(ax, p, q, c=INK, lw=1.3, rad=0.0, z=2, ms=11, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=z, linestyle=ls))
def text(ax, x, y, s, fs=9, c=INK, ha="center", va="center", w="normal", st="normal", z=5, **k):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, weight=w, style=st, zorder=z, **k)
def tokens(ax, x, y, n, size, cols, gap=0.03, vertical=False, ec="white", z=4, hi=None):
    out = []
    for i in range(n):
        xx, yy = (x, y - i * (size + gap)) if vertical else (x + i * (size + gap), y)
        ax.add_patch(Rectangle((xx, yy), size, size, fc=cols[i % len(cols)], ec=(BAD if hi == i else ec), lw=(1.6 if hi == i else 0.6), zorder=z)); out.append((xx + size / 2, yy + size / 2))
    return out
def badge(ax, x, y, s, c=BAD, r=0.13, fs=8.5):
    ax.add_patch(Circle((x, y), r, fc=c, ec="white", lw=1, zorder=8)); text(ax, x, y, s, fs=fs, c="white", w="bold", z=9)
def snow(ax, x, y, c=GEO): text(ax, x, y, "❄", fs=10, c=c)
def fire(ax, x, y): text(ax, x, y, "🔥" if False else "▲", fs=7, c="#d9822b")
