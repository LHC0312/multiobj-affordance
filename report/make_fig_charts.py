"""F20–F23: 보고서용 수치 그래프. 숫자 출처는 각 함수 주석에 적었다."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10})
GEO, TXT, SEL, OK, BAD, GRY, INK = "#3f6c9c", "#c47f1f", "#7c4f93", "#2b7a4b", "#b0392b", "#9aa1ad", "#1c2230"
def save(fig, n): fig.savefig(f"fig/{n}.png", dpi=200, bbox_inches="tight"); fig.savefig(f"fig/{n}.pdf", bbox_inches="tight"); print(n)

# F20: Affogato drop — eval_fix O_unseen_s{0,1,2}: H238 1.97/1.51/1.48, trained pairs 10.86/11.33/11.08 (judge_v1 seen_pairs base values);
#      false abstention on positives: Affogato 61% held-out vs 25% trained; v3.1 72% vs 36% (사전 실패 분석, 문제 D; 분석 문서는 저장소에 없음)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(wspace=0.35))
v = [np.mean([10.86, 11.33, 11.08]), np.mean([1.97, 1.51, 1.48])]; e = [np.std([10.86, 11.33, 11.08], ddof=1), np.std([1.97, 1.51, 1.48], ddof=1)]
b = ax[0].bar(["trained pairs", "held-out 15 pairs\n(new sentences)"], v, yerr=e, color=[GRY, BAD], width=0.55, capsize=4)
for r, x in zip(b, v): ax[0].text(r.get_x() + r.get_width() / 2, x + 0.6, f"{x:.2f}", ha="center", fontsize=10, weight="bold")
ax[0].set_ylabel("scene aIoU (×100)"); ax[0].set_title("(a) Affogato scene aIoU drops ~6.7×"); ax[0].set_ylim(0, 13.5)
lab = ["Affogato", "v3.1"]; tr = [25, 36]; ho = [61, 72]; x = np.arange(2); w = 0.36
ax[1].bar(x - w / 2, tr, w, color=GRY, label="trained pairs"); ax[1].bar(x + w / 2, ho, w, color=BAD, label="held-out pairs")
for i in range(2): ax[1].text(x[i] - w / 2, tr[i] + 1.5, f"{tr[i]}%", ha="center"); ax[1].text(x[i] + w / 2, ho[i] + 1.5, f"{ho[i]}%", ha="center", weight="bold")
ax[1].set_xticks(x, lab); ax[1].set_ylabel("false abstention on positives (%)"); ax[1].set_ylim(0, 85); ax[1].legend(frameon=False, fontsize=8, loc="upper left")
ax[1].set_title("(b) it says “nothing here” when the object IS there")
save(fig, "F20_affogato_failure")

# F21: oracle ladder — 사전 실패 분석(오라클 사다리) 표 1 (H238 scene aIoU, 3 seeds mean; 분석 문서는 저장소에 없음)
rows = [("baseline (v3.1 as is)", 1.56, GRY), ("① perfect object choice", 2.77, SEL), ("② no false abstention", 3.37, SEL),
        ("③ perfect sentence→action (LLM)*", 1.90, TXT), ("④ best possible part candidate", 10.11, GEO), ("all four perfect", 43.38, INK)]
fig, ax = plt.subplots(figsize=(9.5, 3.6))
y = np.arange(len(rows))[::-1]
for yi, (n, val, c) in zip(y, rows):
    ax.barh(yi, min(val, 12.5), color=c, height=0.6); ax.text(min(val, 12.5) + 0.15, yi, f"{val:.2f}" + ("  (axis cut)" if val > 12.5 else ""), va="center", fontsize=9, weight="bold")
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 14); ax.set_xlabel("scene aIoU on held-out pairs (×100), fixing one stage at a time")
ax.axvline(1.56, color=GRY, ls=":", lw=1)
ax.set_title("Where is the loss? Fix one stage perfectly and see how much comes back")
ax.text(13.9, 3.6, "remaining loss after LLM reading:\npart 40–63% · abstention 22–31%\nobject 15–28% · sentence <1%", ha="right", va="center", fontsize=8, color="#555")
fig.text(0.01, -0.04, "* row ③ is measured on the sentence-substitution subset (its own baseline 1.53). Source: oracle-ladder failure analysis, 3 seeds.", fontsize=7.5, color="#555")
save(fig, "F21_oracle_ladder")

# F22: intervention on early-fusion decoder — 사전 실패 분석(개입 실험) (forced aIoU Δ, 3 seeds; 분석 문서는 저장소에 없음)
names = ["turn off all\ncross-attention", "swap in a TRAINING\nsentence of the pair", "swap in a sentence of\nanother action (same object)"]
ho = [-2.1, 0.1, -4.0]; tr = [-8.0, 3.2, -8.6]; x = np.arange(3); w = 0.36
fig, ax = plt.subplots(figsize=(9.5, 3.6))
ax.bar(x - w / 2, tr, w, color=GRY, label="trained pairs"); ax.bar(x + w / 2, ho, w, color=BAD, label="held-out pairs (known categories)")
for i in range(3):
    ax.text(x[i] - w / 2, tr[i] + (0.4 if tr[i] > 0 else -0.9), f"{tr[i]:+.1f}", ha="center", fontsize=9)
    ax.text(x[i] + w / 2, ho[i] + (0.4 if ho[i] > 0 else -0.9), f"{ho[i]:+.1f}", ha="center", fontsize=9, weight="bold")
ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(x, names); ax.set_ylabel("Δ part aIoU (×100)"); ax.set_ylim(-10.5, 5)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("Early-fusion decoder: the sentence helps only when it looks like a training sentence")
save(fig, "F22_intervention")

# F23: main result — analysis/ours/v1/RESULT.md §2, out/judge_v1_openfs.json (H238 scene aIoU, seeds)
M = [("Affogato\n(Espresso-3D)", [1.97, 1.51, 1.48], GRY), ("v3.1\n(our previous)", [1.87, 1.22, 1.74], GRY),
     ("Ours v1\nQwen3-8B few-shot labels", [2.69, 2.59, 2.97], OK)]
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, (n, s, c) in enumerate(M):
    ax.bar(i, np.mean(s), color=c, width=0.6); ax.scatter([i - 0.12, i, i + 0.12], s, color=INK, s=12, zorder=3)
    ax.text(i, max(s) + 0.18, f"{np.mean(s):.2f}", ha="center", fontsize=10, weight="bold")
ax.set_xticks(range(len(M)), [m[0] for m in M]); ax.set_ylabel("scene aIoU (×100), held-out pairs"); ax.set_ylim(0, 3.9)
ax.annotate("+1.10 vs Affogato  [0.70, 1.46]\n+1.14 vs v3.1  [0.83, 1.43]\nformal verdict: gain", xy=(2, 2.75), xytext=(0.4, 3.2), fontsize=8.5, color=OK,
            arrowprops=dict(arrowstyle="->", color=OK))
ax.set_title("Main result: multi-object scenes, held-out (category, action) pairs, 238 new sentences, 3 seeds (dots)")
save(fig, "F23_main_result")
