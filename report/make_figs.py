"""공용 그림 양식(paper style block, 색, save, pairname). make_figs_b3.py(F14)가 import한다.
Each figure -> fig/<name>.pdf, fig/<name>.svg and fig/<name>.png (200 dpi)."""
import os, sys, json, pickle, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = f"{HERE}/fig"; os.makedirs(FIG, exist_ok=True)

# ---------------- paper style (one block) ----------------
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0, "patch.linewidth": 0.6,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "svg.fonttype": "none",
    "pdf.fonttype": 42, "mathtext.fontset": "dejavusans", "axes.axisbelow": True})
# Okabe-Ito
V31 = "#D55E00"; PROBE = "#0072B2"; FREE = "#009E73"; SKY = "#56B4E9"; ORANGE = "#E69F00"; GREY = "#9E9E9E"; LGREY = "#D9D9D9"; K = "#222222"
V31L = "#F2BFA0"   # light vermillion (old metric / secondary v3.1 quantity)
W1, W2 = 3.4, 7.0
UNSEEN_CAT = {"display", "keyboard", "microwave", "scissors"}


def save(fig, name):
    for ext in ("pdf", "svg", "png"): fig.savefig(f"{FIG}/{name}.{ext}")
    plt.close(fig); print("saved", name)


def plabel(ax, s, x=-0.02, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def pairname(k):  # "cls|aff" -> "cls–aff"
    c, a = k.split("|"); return c if c == a else f"{c}–{a}"
