"""F20–F23: 보고서용 수치 그래프 (paper style = make_figs.py, F11과 같은 양식: 제목 없음, 패널 (a)(b), 막대 = 3시드 평균, 오차 막대 = SD, 점 = 시드).
실행:  .venv/bin/python make_fig_charts.py [f20 f21 f22 f23]   → fig/F2x_*.{pdf,png}
F20·F23의 수치는 평가 CSV(장면별 행)에서 다시 계산한다. F21·F22는 이 저장소에 없는 사전 실패 분석의 평균값을 옮겨 적었다(출처는 함수 주석)."""
import os, sys, json
import numpy as np, pandas as pd
import make_figs as MF
plt = MF.plt
from matplotlib.patches import Patch

A = "/home/super/capstone/3DV/analysis"
CSV = {"O": f"{A}/eval_fix/eval/O_unseen_s{{}}.csv", "B": f"{A}/eval_fix/eval/B_unseen_s{{}}.csv", "F": f"{A}/ours/v1/eval/V1openfs_unseen_s{{}}.csv"}
NAME = {"O": "Affogato", "B": "v3.1", "F": "Ours v1"}
COL = {"O": "#8C8C8C", "B": MF.V31, "F": MF.FREE}
COLL = {"O": "#D0D0D0", "B": MF.V31L, "F": "#9ED9C4"}       # light tints (trained pairs)
H238 = set(json.load(open(f"{A}/eval_fix/new_subset_qids.json"))["qids"])
NOTE = dict(ha="right", fontsize=6, color="#555555")


def seedbar(ax, xx, vals, col, width=0.34, ann=None, fmt="{:.1f}", fs=6.3):
    vals = np.asarray(vals, float); m, sd = vals.mean(), vals.std()
    ax.bar(xx, m, width=width, color=col, lw=0)
    if sd > 0: ax.errorbar(xx, m, yerr=sd, color=MF.K, lw=0.6, capsize=1.5, capthick=0.6)
    if len(vals) > 1: ax.scatter(xx + np.linspace(-0.25, 0.25, len(vals)) * width, vals, s=7, facecolor="white", edgecolor=MF.K, lw=0.4, zorder=3)
    if ann is not None: ax.text(xx, max(m + sd, vals.max()) + ann, fmt.format(m), ha="center", va="bottom", fontsize=fs)
    return m, sd


def per_seed(t):
    """Per seed: scene aIoU (pair macro: qid mean -> pair mean) and false abstention (% of positive scenes with max score < 0.5),
    for held-out pairs with new sentences (H238) and for trained (seen) pairs. Same numbers as judge_v1 / RESULT.md §6."""
    mac = lambda d: d.groupby(["pair", "qid"]).aiou.mean().groupby(level=0).mean().mean() * 100
    out = {k: [] for k in ("aiou_h", "aiou_s", "fa_h", "fa_s")}
    for s in range(3):
        d = pd.read_csv(CSV[t].format(s)); p = d[~d.neg]; h = p[p.heldout & p.qid.isin(H238)]; sp = p[~p.heldout]
        out["aiou_h"].append(mac(h)); out["aiou_s"].append(mac(sp)); out["fa_h"].append((h.pmax < .5).mean() * 100); out["fa_s"].append((sp.pmax < .5).mean() * 100)
    out = {k: np.array(v) for k, v in out.items()}
    print(t, {k: (v.round(2).tolist(), round(v.mean(), 2)) for k, v in out.items()})
    return out


def f20():
    R = {t: per_seed(t) for t in "OB"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(MF.W2, 2.3), gridspec_kw=dict(wspace=0.32))
    w = 0.36
    for ax, (ks, kh), ylab, ylim, ann in ((a1, ("aiou_s", "aiou_h"), "Scene aIoU (%)", 14, 0.3), (a2, ("fa_s", "fa_h"), "False abstention on positives (%)", 90, 1.5)):
        for i, t in enumerate("OB"):
            seedbar(ax, i - w / 2, R[t][ks], COLL[t], width=w, ann=ann); seedbar(ax, i + w / 2, R[t][kh], COL[t], width=w, ann=ann)
        ax.set_xticks([0, 1]); ax.set_xticklabels([NAME[t] for t in "OB"]); ax.set_ylabel(ylab); ax.set_ylim(0, ylim); ax.set_xlim(-0.6, 1.6)
    a1.legend(handles=[Patch(fc="#D0D0D0", label="trained pairs (light)"), Patch(fc="#8C8C8C", label="held-out pairs, new sentences (dark)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.4)
    MF.plabel(a1, "(a)", x=-0.1, y=1.08); MF.plabel(a2, "(b)", x=-0.1, y=1.08)
    fig.text(0.99, -0.06, "Unseen setting, seeds 0-2 (dots); bars mean, error bars SD. Held-out = 15 held-out (category, affordance) pairs, 238 new sentences; "
             "trained = seen pairs.\n(a) pair-level macro. (b) share of positive scenes (target present) where max score < 0.5.", **NOTE)
    MF.save(fig, "F20_affogato_failure")


def f21():
    # Oracle ladder: survey_AD/ladder/RESULT.md table 1 (held-out pairs, H238 scene aIoU, 3-seed mean; base model v3.1). Not in this repository.
    rows = [("v3.1 as is", 1.56, MF.GREY), ("① oracle object choice", 2.77, MF.SKY), ("② no false abstention", 3.37, MF.SKY),
            ("③ oracle sentence→affordance*", 1.90, MF.ORANGE), ("④ best part candidate", 10.11, MF.PROBE), ("①–④ all oracle", 43.38, MF.K)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(MF.W2 * 0.78, 2.1), sharey=True, gridspec_kw=dict(width_ratios=[4.2, 1], wspace=0.06))
    y = np.arange(len(rows))[::-1]
    for ax in (a1, a2):
        for yi, (n, v, c) in zip(y, rows): ax.barh(yi, v, color=c, height=0.62, lw=0)
        ax.axvline(1.56, color=MF.GREY, lw=0.5, ls=":")
    a1.set_xlim(0, 12); a2.set_xlim(41, 45); a2.set_xticks([42, 44])
    for yi, (n, v, c) in zip(y, rows):
        (a1 if v < 12 else a2).text(v + (0.15 if v < 12 else -0.2), yi, f"{v:.2f}", va="center", ha="left" if v < 12 else "right",
                                    fontsize=6.4, color="white" if v > 12 else MF.K)
    a1.set_yticks(y); a1.set_yticklabels([r[0] for r in rows]); a2.tick_params(axis="y", length=0)
    a2.spines["left"].set_visible(False)
    d = dict(transform=a1.transAxes, color=MF.K, clip_on=False, lw=0.6)          # axis-break marks
    a1.plot([1 - 0.008, 1 + 0.008], [-0.03, 0.03], **d); d["transform"] = a2.transAxes; a2.plot([-0.035, 0.035], [-0.03, 0.03], **d)
    a1.set_xlabel("Scene aIoU on held-out pairs (%), one stage replaced by its oracle", labelpad=3); a1.xaxis.set_label_coords(0.62, -0.13)
    fig.text(0.99, -0.12, "Base model v3.1, 238 new sentences, 3-seed mean. * row ③ on the sentence-substitution subset (its own baseline 1.53).", **NOTE)
    MF.save(fig, "F21_oracle_ladder")


def f22():
    # Test-time intervention on the early-fusion decoder (v3.1): teardown/T-bind.md analysis 2, forced (oracle-object) part aIoU change, 3-seed mean.
    names = ["cross-attention\noff", "swap in a training\nsentence of the pair", "swap in a sentence of\nanother affordance"]
    tr = [-8.0, 3.2, -8.6]; ho = [-2.1, 0.1, -4.0]; x = np.arange(3); w = 0.34
    fig, ax = plt.subplots(figsize=(MF.W2 * 0.62, 2.1))
    ax.bar(x - w / 2, tr, w, color=MF.V31L, lw=0, label="trained pairs"); ax.bar(x + w / 2, ho, w, color=MF.V31, lw=0, label="held-out pairs (seen categories)")
    for i in range(3):
        for xx, v in ((x[i] - w / 2, tr[i]), (x[i] + w / 2, ho[i])):
            ax.text(xx, v + (0.3 if v >= 0 else -0.3), f"{v:+.1f}".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top", fontsize=6.3)
    ax.axhline(0, color=MF.K, lw=0.6); ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Δ part aIoU (%)"); ax.set_ylim(-10.5, 5.5); ax.legend(loc="lower center", fontsize=6.4, ncol=2, bbox_to_anchor=(0.5, 0.98))
    fig.text(0.99, -0.13, "v3.1, oracle object, test-time only (no retraining); 3-seed mean.", **NOTE)
    MF.save(fig, "F22_intervention")


def f23():
    R = {t: per_seed(t) for t in "OBF"}
    J = {(j["cmp"], j["key"], j["part"], j["sub"]): j for j in json.load(open(f"{A}/ours/v1/out/judge_v1_openfs.json"))["judge"]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(MF.W2, 2.3), gridspec_kw=dict(wspace=0.32))
    for ax, k, ylab, ylim, ann, fmt in ((a1, "aiou_h", "Scene aIoU (%)", 4.2, 0.08, "{:.2f}"), (a2, "fa_h", "False abstention on positives (%)", 100, 1.5, "{:.1f}")):
        for i, t in enumerate("OBF"): seedbar(ax, i, R[t][k], COL[t], width=0.55, ann=ann, fmt=fmt)
        ax.set_xticks(range(3)); ax.set_xticklabels([NAME[t] for t in "OBF"]); ax.set_ylabel(ylab); ax.set_ylim(0, ylim)
    for i, (cmp_, b) in enumerate((("v1-openfs vs O", "Affogato"), ("v1-openfs vs B", "v3.1"))):
        j = J[(cmp_, "aiou", "heldout", "new")]
        a1.text(-0.2, 4.15 - 0.3 * i, f"Ours − {b}: +{j['mean']:.2f} [{j['ci'][0]:.2f}, {j['ci'][1]:.2f}]", fontsize=6.2, color=MF.FREE, ha="left", va="top")
    a2.text(2, 3, "not fixed", ha="center", va="bottom", fontsize=6.3, color="white", fontweight="bold")
    MF.plabel(a1, "(a)", x=-0.1); MF.plabel(a2, "(b)", x=-0.1)
    fig.text(0.99, -0.06, "Held-out pairs, 238 new sentences, unseen setting; seeds 0-2 (dots), bars mean, error bars SD. (a) pair-level macro; "
             "Δ with sentence-cluster bootstrap 95% CI.\n(b) share of positive scenes where max score < 0.5. Ours uses v3.1's Stage A unchanged.", **NOTE)
    MF.save(fig, "F23_main_result")


if __name__ == "__main__":
    for f in (sys.argv[1:] or ["f20", "f21", "f22", "f23"]): globals()[f]()
