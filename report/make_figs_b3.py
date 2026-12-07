"""F14 (qualitative comparison: GT, v3.1, Affogato, Ours v1 with Qwen3-8B few-shot labels) and F13v2 (Ours vs Affogato, method figure). Read-only on all data sources;
style block, colours and save() are imported from make_figs.py. Outputs fig/F14_*.{pdf,svg,png}.

Steps (venvs):
  P=/home/super/capstone/아포던스/.venv/bin/python      (plots + torch)
  M=<scratch venv with mitsuba 3, numpy, pillow>
  $P make_figs_b3.py select                 -> _render_b3/sel.json      (scene-selection rule, fixed in code; F14 caption text)
  DEV=cuda $P make_figs_b3.py infer B; DEV=cuda $P make_figs_b3.py infer F; DEV=cpu $P make_figs_b3.py infer O
                                            (Affogato reproduces the CSV bit-exactly only on CPU; on cuda |d aIoU| < 3e-4)
                                            -> _render_b3/pred_<tag>.npz (per-point predictions of the selected scenes only,
                                               reproduction check against the eval CSV scene aIoU)
  $P make_figs_b3.py prep                   -> _render_b3/items.npz/.json (object-local points + colours per panel)
  OMP_NUM_THREADS=3 $M make_figs_b3.py render   -> _render_b3/<name>.png  (Mitsuba, render_pc.py scene/convention)
  $P make_figs_b3.py f14 f13v2       (f13v2 -> fig/F13v2_method_vs_affogato.*; numbers re-read in f13v2_numbers(); ladder_shares() reads the
                                     pre-study failure analysis survey_AD/ladder/RESULT.md, which is not in this repository)
"""
import os, sys, json, pickle, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RD = os.environ.get("RD_B3", f"{HERE}/_render_b3"); os.makedirs(RD, exist_ok=True)
A = "/home/super/capstone/3DV/analysis"; R = "/home/super/capstone/아포던스"
SCENES = f"{R}/runs_multi/test_scenes_intent_v2_s0.pkl"
CSV = {"B": f"{A}/eval_fix/eval/B_unseen_s0.csv", "O": f"{A}/eval_fix/eval/O_unseen_s0.csv", "F": f"{A}/ours/v1/eval/V1openfs_unseen_s0.csv"}
CKPT = {"B": f"{R}/runs_pg_vm/B_unseen_s0/ckpt/best.pt", "O": f"{R}/runs_multi/O_unseen_s0/ckpt/best.pt", "F": f"{R}/runs_af_vm/F_unseen_s0/ckpt/best.pt"}
LLM_MAP = f"{A}/ours/v1/open_llm_fs_map.json"           # Qwen3-8B few-shot 라벨 (F14 네 장면의 라벨은 pour·open·grasp·pour)
NAME = {"B": "v3.1", "O": "Affogato", "F": "Ours (F + LLM)"}
B_SCENE = 4471       # (b) 장면: 처음 렌더할 때 뽑힌 장면으로 고정(그 문장의 라벨·예측은 현재 맵과 같음)
FAIL = 0.05          # "failure" = scene aIoU < 5 (x100)
SEL_SEED = 0

SEL_RULE = ("Scenes: positive scenes of the held-out (category, affordance) pairs, new v2 sentences (H238), scene set seed 0, "
            "model seed 0. (a) Among scenes where v3.1 and Affogato both have scene aIoU < 5, the scene with the highest Ours scene aIoU "
            "in each of 3 different pairs (mug-grasp forced in when it is a candidate, the other 2 pairs by their best Ours aIoU). "
            "(b) One scene where all three have scene aIoU < 5 (scene 4471, originally drawn uniformly with numpy default_rng(0)).")


# ------------------------------------------------------------------------------------------ select
def select():
    import pandas as pd
    SUB = set(json.load(open(f"{A}/eval_fix/new_subset_qids.json"))["qids"])
    D = {t: pd.read_csv(p) for t, p in CSV.items()}
    d = D["F"][["i", "qid", "pair", "heldout", "neg"]].copy()
    for t in D: assert (D[t].qid.values == d.qid.values).all(); d[f"a{t}"] = D[t].aiou.values
    d = d[d.heldout & ~d.neg & d.qid.isin(SUB)]
    assert d.qid.nunique() == 238, d.qid.nunique()
    cand = d[(d.aB < FAIL) & (d.aO < FAIL)].sort_values(["aF", "i"], ascending=[False, True])
    best = cand.groupby("pair", sort=False).head(1)                          # best scene per pair, pairs ordered by best aF
    pairs = list(best.pair)
    chosen = (["mug|grasp"] if "mug|grasp" in pairs else []) + [p for p in pairs if p != "mug|grasp"]
    chosen = chosen[:3]
    a = best[best.pair.isin(chosen)].sort_values("aF", ascending=False)
    allfail = d[(d.aF < FAIL) & (d.aB < FAIL) & (d.aO < FAIL)].sort_values("i")
    b = allfail[allfail.i == B_SCENE]; assert len(b) == 1
    rows = [dict(i=int(r.i), pair=r.pair, qid=r.qid, group=g, aiou={t: float(r[f"a{t}"]) for t in "BOF"}) for g, X in (("a", a), ("b", b)) for _, r in X.iterrows()]
    S = pickle.load(open(SCENES, "rb"))
    for r in rows: r["q"] = S[r["i"]]["q"]
    info = dict(rule=SEL_RULE, n_candidates_a=len(cand), n_pairs_a=len(pairs), pairs_a_ranked=pairs, n_allfail=len(allfail), rows=rows)
    json.dump(info, open(f"{RD}/sel.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(info, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------ infer (one model per process)
def infer(tag):
    if tag == "F": os.environ.update(AFF_ORACLE="llm", AFF_LLM_MAP=LLM_MAP)
    sys.path.insert(0, f"{R}/src"); os.chdir(f"{R}/src")
    import torch, pandas as pd, eval_multi_v2 as E, hps as H
    sel = json.load(open(f"{RD}/sel.json"))["rows"]; S = pickle.load(open(SCENES, "rb")); ref = pd.read_csv(CSV[tag]).set_index("i")
    m, fam, dev = E.load(CKPT[tag]); C = H.Cache("test"); out = {}
    with torch.no_grad():
        for r in sel:
            j = r["i"]; s = S[j]; n = len(s["gt"]); t = s["obj"] == s["target"]; pnull = np.nan
            if fam == "pp":                                                    # same lines as eval_multi_v2.run
                b = H.collate([H.build_item(s, C, True)]); y = m(b, dev)[0].sigmoid()[:n].float().cpu().numpy()
                pick = int(s["obj"][y.argmax()])                               # point-wise model: object holding the max-score point
            else:
                b = H.collate([H.build_item(s, C, False)]); lo, ln = m(b, dev); y = H.HPS3.point_map3(lo, ln, b, dev)[0, :n].float().cpu().numpy()
                pick = int(lo[0, 1:].argmax()); pnull = float(lo[0, 0].exp())
            a = E.aiou(y, s["gt"]); rr = ref.loc[j]
            assert rr.qid == s["qid"]
            print(f"{tag} scene {j} {s['qid']}: aIoU {a:.6f} (csv {rr.aiou:.6f}, diff {abs(a - rr.aiou):.2e}) pmax {y.max():.4f} (csv {rr.pmax:.4f}) pick {pick} target {s['target']} pnull {pnull:.3f}")
            out[f"y{j}"] = y; out[f"m{j}"] = np.array([a, rr.aiou, y.max(), rr.pmax, pick, s["target"], pnull])
    np.savez_compressed(f"{RD}/pred_{tag}.npz", **out)


# ------------------------------------------------------------------------------------------ prep / render
def best_view(P, w):
    """render_pc.best_view: view 0 = camera (3,3,3), view 1 = object rotated 180 deg about z; pick the side the weight w faces."""
    sys.path.insert(0, HERE); from render_pc import std
    Q = std(P); d = np.array([1., 1., 1.]) / np.sqrt(3); w = w / max(w.sum(), 1e-6)
    return 0 if (Q @ d * w).sum() >= (Q * np.array([-1, -1, 1]) @ d * w).sum() else 1


def prep():
    S = pickle.load(open(SCENES, "rb")); sel = json.load(open(f"{RD}/sel.json"))["rows"]
    anno = pickle.load(open(f"{R}/data/LASO/LASO_dataset/anno_test.pkl", "rb")); cls_of = {str(a["shape_id"]): a["class"] for a in anno}
    PR = {t: np.load(f"{RD}/pred_{t}.npz") for t in "BOF"}; items, meta = {}, []
    for r in sel:
        j = r["i"]; s = S[j]
        for k, sid in enumerate(s["sids"]):
            mk = s["obj"] == k; P = s["xyz"][mk] - s["offs"][k]
            vals = {"GT": s["gt"][mk], **{t: PR[t][f"y{j}"][mk] for t in "BOF"}}
            w = vals["GT"] if k == s["target"] else sum(vals[t] for t in "BOF") + 1e-3
            v = best_view(P, w)
            for col, val in vals.items():
                nm = f"s{j}_o{k}_{col}"; items[f"P_{nm}"] = P.astype(np.float32); items[f"G_{nm}"] = np.clip(val, 0, 1).astype(np.float32)
                meta.append(dict(name=nm, scene=j, obj=k, col=col, cls=cls_of[sid], target=bool(k == s["target"]), view=v))
    np.savez_compressed(f"{RD}/items.npz", **items); json.dump(dict(meta=meta), open(f"{RD}/items.json", "w"), indent=1); print(len(meta), "panels")


def render():
    # identical scene to render_pc.render (reads _render_b3/items.npz instead of _render/items.npz)
    import render_pc as RP
    RP.RD = RD; sys.argv = sys.argv[:1] + ["render"] + sys.argv[2:]; RP.render()


# ------------------------------------------------------------------------------------------ figures
def _style():
    sys.path.insert(0, HERE); import make_figs as MF; return MF


def f14():
    MF = _style(); plt = MF.plt; from PIL import Image
    from matplotlib.colors import LinearSegmentedColormap
    from render_pc import CSTOPS
    sel = json.load(open(f"{RD}/sel.json")); rows = sel["rows"]; M = json.load(open(f"{RD}/items.json"))["meta"]
    PR = {t: np.load(f"{RD}/pred_{t}.npz") for t in "BOF"}; L = json.load(open(LLM_MAP))
    S = pickle.load(open(SCENES, "rb"))
    anno = pickle.load(open(f"{R}/data/LASO/LASO_dataset/anno_test.pkl", "rb")); cls_of = {str(a["shape_id"]): a["class"] for a in anno}
    cm = LinearSegmentedColormap.from_list("gt", [(0, CSTOPS[0]), (0.5, CSTOPS[1]), (1, CSTOPS[2])])
    cols = ["GT", "B", "O", "F"]; nr = len(rows)
    fig = plt.figure(figsize=(MF.W2, 1.62 * nr + 0.45))
    gs = fig.add_gridspec(nr, 5, width_ratios=[1.05, 1, 1, 1, 1], hspace=0.62, wspace=0.07, left=0.005, right=0.995, top=1 - 0.2 / (1.62 * nr + 0.45), bottom=0.105)
    import textwrap
    for ri, r in enumerate(rows):
        j = r["i"]; s = S[j]; K = len(s["sids"]); tgt = s["target"]
        ax = fig.add_subplot(gs[ri, 0]); ax.set_axis_off()
        tag = "(a)" if r["group"] == "a" else "(b) all fail"
        ax.text(0.0, 1.0, f"{tag}  {MF.pairname(r['pair'])}", transform=ax.transAxes, fontsize=7.2, fontweight="bold", va="top")
        ax.text(0.0, 0.80, "\n".join(textwrap.wrap(f"\"{s['q']}\"", 30)[:4]), transform=ax.transAxes, fontsize=6.3, va="top", style="italic", color="#333333", linespacing=1.3)
        ob = "objects: " + ", ".join(("[" + cls_of[x] + "]") if k == tgt else cls_of[x] for k, x in enumerate(s["sids"]))
        ax.text(0.0, 0.0, "\n".join(textwrap.wrap(ob, 34)), transform=ax.transAxes, fontsize=5.9, va="bottom", color="#555555", linespacing=1.25)
        for ci, col in enumerate(cols):
            nrow = 1 if K <= 2 else 2; cell = gs[ri, ci + 1].subgridspec(nrow, 2, wspace=0.02, hspace=0.02)
            for k in range(2 * nrow):
                a2 = fig.add_subplot(cell[k // 2, k % 2]); a2.set_xticks([]); a2.set_yticks([])
                for sp_ in a2.spines.values(): sp_.set_visible(False)
                if k >= K: continue
                im = Image.open(f"{RD}/s{j}_o{k}_{col}.png"); S_ = max(im.size); sq = Image.new("RGB", (S_, S_), "white"); sq.paste(im, ((S_ - im.width) // 2, S_ - im.height))
                a2.imshow(np.asarray(sq))
                if k == tgt:
                    for sp_ in a2.spines.values(): sp_.set_visible(True); sp_.set_color(MF.PROBE); sp_.set_linewidth(1.1)
            if ri == 0:
                fig.text(0, 0, ""); hd = "GT" if col == "GT" else NAME[col]
                axh = fig.add_subplot(gs[ri, ci + 1], frameon=False); axh.set_xticks([]); axh.set_yticks([])
                axh.set_title(hd, fontsize=7.6, fontweight="bold", pad=3, color=MF.FREE if col == "F" else MF.K)
            # caption under the cell
            axc = fig.add_subplot(gs[ri, ci + 1], frameon=False); axc.set_xticks([]); axc.set_yticks([])
            if col == "GT":
                lab = f"target: {s['cls']} (blue frame)\naffordance: {s['aff']}"; c_ = "#444444"
            else:
                a, a_csv, pmax, _, pick, _, pnull = PR[col][f"m{j}"]; pick = int(pick)
                ab = pmax < 0.5; ok = pick == tgt
                l1 = f"aIoU {a * 100:.1f}" + (" · abstained" if ab else "")
                l2 = f"picked {cls_of[s['sids'][pick]]} ({'correct' if ok else 'wrong'})"
                if col == "B":                                         # where v3.1 was pulled: wrong object, ∅, or weak part score
                    if not ok: l2 += f"\npulled to: {cls_of[s['sids'][pick]]} (other object)"
                    elif pnull >= 0.5: l2 += f"\npulled to: ∅ (π∅ {pnull:.2f})"
                    else: l2 += f"\nπ∅ {pnull:.2f}: weak part score on target"
                if col == "F": l1 += f" (π∅ {pnull:.2f})" if ab else ""; l2 += f"\nLLM affordance: {L[s['q']]}"
                lab = l1 + "\n" + l2; c_ = MF.FREE if col == "F" else "#333333"
            axc.text(0.5, -0.03, lab, transform=axc.transAxes, ha="center", va="top", fontsize=5.9, color=c_, linespacing=1.25)
    cax = fig.add_axes([0.24, 0.016, 0.16, 0.009])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2); cax.set_title("GT score / predicted probability", fontsize=6.3, pad=2)
    fig.text(0.46, 0.022, "Objects of each scene shown individually (normalized), target framed in blue.\n"
             "aIoU ×100 for the whole scene; abstained = max score < 0.5; picked = Stage A argmax object\n(Affogato: object holding the max-score point). Model seed 0.",
             fontsize=5.9, va="center", ha="left", color="#555555", linespacing=1.3)
    MF.save(fig, "F14_qualitative_comparison")


# ------------------------------------------------------------------------------------------ F13v2: method vs Affogato


def ladder_shares():
    """L ladder (③ = LLM) shares within ①②④, from survey_AD/ladder/RESULT.md §3 table (one-step %, last-removed %)."""
    import re
    T = open(f"{A}/survey_AD/ladder/RESULT.md").read().split("### L 사다리")[1].split("\n\n")[1]
    out = {}
    for key, pat in (("obj", "① 물체 선택"), ("abs", "② 기권"), ("part", "④ 부위 점수")):
        line = [l for l in T.splitlines() if l.startswith(f"| {pat}")][0]; c = [x.strip() for x in line.strip("|").split("|")]
        a, b = float(c[2].rstrip("%")), float(c[4].rstrip("%")); lo, hi = sorted((a, b)); out[key] = f"{lo:.0f}–{hi:.0f}%"
    return out




def f13v2_numbers():
    """All numbers of F13v2 from files (read-only).
    Held-out (unseen) pairs, new v2 sentences (H238 = eval_fix/new_subset_qids.json), 3 seeds, pair-macro (pair -> qid mean):
      scene aIoU / forced aIoU from eval_fix O_unseen_s*.csv (Affogato) and aff_factor/eval_v2_diag F_unseen_s*_llm.csv (Ours).
    Affogato abstention: positive scenes with max score < 0.5 (held-out pairs vs seen pairs, all v2 sentences), AUROC from O json.
    Scene examples from _render_b3/pred_*.npz (bit-exact reproduction of the eval CSVs, see infer())."""
    import pandas as pd
    SUB = set(json.load(open(f"{A}/eval_fix/new_subset_qids.json"))["qids"])
    mac = lambda d, c: d.groupby(["pair", "qid"])[c].mean().groupby(level=0).mean().mean() * 100
    P = {"O": f"{A}/eval_fix/eval/O_unseen_s{{}}.csv", "F": f"{A}/ours/v1/eval/V1openfs_unseen_s{{}}.csv"}   # 12/08: final model = Qwen3-8B few-shot labels
    N = {}
    for t, p in P.items():
        v = []
        for s in range(3):
            d = pd.read_csv(p.format(s)); h = d[d.heldout & ~d.neg & d.qid.isin(SUB)]; v.append((mac(h, "aiou"), mac(h, "forced")))
        v = np.array(v).mean(0); N[t] = dict(scene=v[0], forced=v[1])
    fa_h, fa_s, au = [], [], []
    for s in range(3):
        d = pd.read_csv(P["O"].format(s)); p = d[~d.neg]
        fa_h.append((p[p.heldout].pmax < .5).mean() * 100); fa_s.append((p[~p.heldout].pmax < .5).mean() * 100)
        au.append(json.load(open(f"{A}/eval_fix/eval/O_unseen_s{s}.json"))["heldout"]["abstain_auroc"] / 100)
    N["fa_h"], N["fa_s"], N["auroc"] = np.mean(fa_h), np.mean(fa_s), np.mean(au)
    fF = []
    for s in range(3):
        d = pd.read_csv(P["F"].format(s)); p = d[~d.neg]; fF.append((p[p.heldout].pmax < .5).mean() * 100)
    N["fa_hF"] = np.mean(fF)
    PR = {t: np.load(f"{RD}/pred_{t}.npz") for t in "OF"}
    N["ex_O"], N["ex_F"] = PR["O"]["m2692"][0] * 100, PR["F"]["m2692"][0] * 100
    M = json.load(open(f"{RD}/items.json"))["meta"]; cls = {m["obj"]: m["cls"] for m in M if m["scene"] == 4407 and m["col"] == "GT"}
    m = PR["O"]["m4407"]; N["w_pick"], N["w_tgt"] = cls[int(m[4])], cls[int(m[5])]; assert int(m[4]) != int(m[5])
    N["sh"] = ladder_shares()
    N["q"] = pickle.load(open(SCENES, "rb"))[2692]["q"]; N["llm"] = json.load(open(f"{A}/ours/v1/open_llm_fs_map.json"))[N["q"]]
    return N


AFF18 = ['contain', 'cut', 'display', 'grasp', 'lay', 'lift', 'listen', 'move', 'open', 'pour', 'press', 'pull', 'push', 'sit', 'stab',
         'support', 'wear', 'wrap_grasp']          # LASO affordance order (= hps_aff.AFFS)


def f13v2():
    MF = _style(); plt = MF.plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle, PathPatch
    from matplotlib.path import Path
    from PIL import Image
    import textwrap
    N = f13v2_numbers()
    print("F13v2 numbers: Affogato scene %.2f forced %.2f | Ours scene %.2f forced %.2f | FA held-out %.1f%% seen %.1f%% AUROC %.3f | "
          "scene 2692 aIoU O %.1f F %.1f | 4407 O picks %s (target %s) | shares %s | LLM(q)=%s"
          % (N["O"]["scene"], N["O"]["forced"], N["F"]["scene"], N["F"]["forced"], N["fa_h"], N["fa_s"], N["auroc"], N["ex_O"], N["ex_F"],
             N["w_pick"], N["w_tgt"], N["sh"], N["llm"]))
    W, H = MF.W2, 4.6
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 70); ax.set_ylim(0, H * 10); ax.axis("off")
    RED, GRN, BLU, GRY, INK = MF.V31, MF.FREE, MF.PROBE, "#8C8C8C", "#333333"
    TR, TG = "#FBEDE4", "#E3F3EC"                                   # light tints of the changed columns (a) / (b)
    FS = 6.0

    def T(x, y, s, fs=FS, **k):
        k.setdefault("ha", "center"); k.setdefault("va", "center"); k.setdefault("color", INK); k.setdefault("linespacing", 1.2)
        return ax.text(x, y, s, fontsize=fs, **k)

    def arr(p, q, c="#555555", ls="-", cs=None, lw=0.8, ms=6.5):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, linestyle=ls,
                                     connectionstyle=cs or "arc3", zorder=3))

    def line(xs, ys, c="#555555", ls="-", lw=0.8): ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=2, solid_capstyle="round")

    # ---- icons ----
    def snow(x, y, r=0.55, c=BLU):
        for a in (0, 60, 120):
            t = np.deg2rad(a); dx, dy = r * np.cos(t), r * np.sin(t); line([x - dx, x + dx], [y - dy, y + dy], c=c, lw=0.7)
            for sg in (1, -1):
                ex, ey = x + sg * dx * .62, y + sg * dy * .62
                for b in (35, -35):
                    tb = t + np.deg2rad(b) + (0 if sg > 0 else np.pi); line([ex, ex + .28 * r * np.cos(tb)], [ey, ey + .28 * r * np.sin(tb)], c=c, lw=0.6)

    def flame(x, y, s=1.1, c=MF.ORANGE):
        def drop(sc, fc):
            v = np.array([(0, -.5), (.52, -.5), (.42, .12), (0, .62), (-.42, .12), (-.52, -.5), (0, -.5)]) * sc
            pth = Path(v * s / 1.1 + [x, y], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4])
            ax.add_patch(PathPatch(pth, fc=fc, ec="none", zorder=6))
        drop(1.0, c); drop(0.5, "#FFE08A")

    def chip(x, y, s=3.0, label="LLM"):
        h = s / 2; ax.add_patch(FancyBboxPatch((x - h, y - h), s, s, boxstyle="round,pad=0,rounding_size=0.35", fc="#4D4D4D", ec="none", zorder=4))
        for k in np.linspace(-h * .62, h * .62, 4):
            for (a, b, c_, d) in ((x + k, y + h, x + k, y + h + .45), (x + k, y - h, x + k, y - h - .45), (x - h, y + k, x - h - .45, y + k), (x + h, y + k, x + h + .45, y + k)):
                line([a, c_], [b, d], c="#4D4D4D", lw=0.9)
        T(x, y, label, fs=6.3, color="white", fontweight="bold", zorder=5)

    def trap(x0, x1, y, h0, h1, fc, ec, txt=None, fs=FS, tc=INK):
        ax.add_patch(Polygon([(x0, y - h0 / 2), (x1, y - h1 / 2), (x1, y + h1 / 2), (x0, y + h0 / 2)], closed=True, fc=fc, ec=ec, lw=0.7, zorder=3))
        if txt: T((x0 + x1) / 2, y, txt, fs=fs, color=tc, fontweight="bold", zorder=4)

    def slab(x, y, w, h, n=4, d=0.45, fc="#CFE6F5", ec=BLU):
        """stacked feature slab (tensor), front face lower-left at (x, y)."""
        for i in range(n - 1, -1, -1):
            ax.add_patch(Rectangle((x + i * d, y + i * d), w, h, fc=fc, ec=ec, lw=0.6, zorder=3 + (n - i) * .01))
        for gx in np.linspace(x, x + w, 5)[1:-1]: line([gx, gx], [y, y + h], c=ec, lw=0.3)

    def vec(x, y, n, cw, ch, cols, ec=INK, horiz=False):
        for i in range(n):
            xy = (x + i * cw, y) if horiz else (x, y + i * ch)
            ax.add_patch(Rectangle(xy, cw, ch, fc=cols[i % len(cols)], ec=ec, lw=0.4, zorder=4))

    def badge(x, y, n, c, r=0.62):
        ax.add_patch(Circle((x, y), r, fc=c, ec="white", lw=0.6, zorder=8)); T(x, y - 0.02, str(n), fs=6.0, color="white", fontweight="bold", zorder=9)

    def tint(x0, x1, y0, y1, c, ls="-", ec="none"):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8", fc=c, ec=ec, lw=0.7, ls=ls, zorder=0))

    def thumb(path, cx, cy, wmax, hmax, desat=False, frame=None):
        im = Image.open(path).convert("RGB"); a = np.asarray(im).astype(float) / 255
        m = (a.min(-1) < 0.97); ys, xs = np.where(m); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # auto-crop white
        if desat:                                                    # input view: remove the GT colouring (grey points = equal RGB)
            sat = a.max(-1) - a.min(-1); g = a.max(-1) * 0.86; a = np.where((sat > 0.06)[..., None], g[..., None].repeat(3, -1), a)
        hh, ww = a.shape[:2]; s = min(wmax / ww, hmax / hh); w, h = ww * s, hh * s
        ax.imshow(a, extent=[cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2], zorder=2, interpolation="lanczos")
        if frame: ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec=frame, lw=0.9, zorder=3))
        return cx - w / 2, cy - h / 2, w, h

    # ---- layout (1 unit = 0.1 in) ----
    C = dict(inp=(0.3, 9.4), enc=(10.0, 19.4), txt=(20.0, 29.6), fus=(30.2, 47.4), sel=(48.0, 56.4), out=(57.0, 69.8))
    cx = {k: (a + b) / 2 for k, (a, b) in C.items()}
    hdr = dict(inp="Input", enc="3D encoder", txt="Sentence path", fus="Fusion / part decision", sel="Object selection\n& abstention", out="Output (scene 2692)")
    YH = 44.6
    for k, s in hdr.items(): T(cx[k], YH, s, fs=6.6, color="#555555", fontweight="bold", va="center")
    line([0.3, 69.8], [43.5, 43.5], c=MF.LGREY, lw=0.6)
    rows = dict(a=dict(top=43.0, p=37.2, t=28.8, bot=24.6), b=dict(top=22.6, p=16.6, t=8.2, bot=3.6))
    line([0.3, 69.8], [23.6, 23.6], c=MF.LGREY, lw=0.6)
    for r, c_ in (("a", TR), ("b", TG)):
        R_ = rows[r]; tint(C["txt"][0], C["sel"][1], R_["bot"], R_["top"] - 1.5, c_)
    T(0.3, rows["a"]["top"] - 0.3, "(a) Baseline: Affogato (Espresso-3D)", fs=7.6, ha="left", va="top", fontweight="bold", color=MF.K)
    T(0.3, rows["b"]["top"] - 0.3, "(b) Ours: changes to Affogato", fs=7.6, ha="left", va="top", fontweight="bold", color=MF.K)
    q = N["q"]; ql = "\n".join(textwrap.wrap(f"“{q}”", 21))

    for r in "ab":
        R_ = rows[r]; yp, yt = R_["p"], R_["t"]; same = r == "b"
        # input: 4 objects of scene 2692 (desaturated GT renders) + quoted sentence
        x0, x1 = C["inp"]; cw = (x1 - x0) / 2
        for k in range(4):
            thumb(f"{RD}/s2692_o{k}_GT.png", x0 + cw * (k % 2 + .5), yp + 1.9 - 3.6 * (k // 2), cw * .82, 3.2, desat=True)
        bub = FancyBboxPatch((x0, yt - 3.0), x1 - x0, 5.6, boxstyle="round,pad=0,rounding_size=0.7", fc="white", ec="#7A7A7A", lw=0.6, zorder=3)
        ax.add_patch(bub); ax.add_patch(Polygon([(x0 + 2.2, yt + 2.58), (x0 + 3.6, yt + 2.58), (x0 + 2.0, yt + 3.6)], fc="white", ec="none", zorder=4))
        line([x0 + 2.2, x0 + 2.0, x0 + 3.6], [yt + 2.6, yt + 3.6, yt + 2.6], c="#7A7A7A", lw=0.6)
        T((x0 + x1) / 2, yt - 0.2, ql, fs=5.3, style="italic", zorder=5)
        # 3D encoder: PartField trapezoid + point-feature slab
        e0, e1 = C["enc"]
        trap(e0 + 0.2, e0 + 4.6, yp, 6.0, 3.4, "#EDEDED", "#7A7A7A", "Part\nField", fs=5.6)
        snow(e0 + 2.4, yp - 3.6)
        slab(e0 + 5.4, yp - 2.1, 2.2, 4.2, n=4, d=0.42)
        T(e0 + 7.1, yp - 3.6, "$N\\times448$", fs=5.6, color=BLU)
        arr((x1 - 0.1, yp), (e0 + 0.2, yp)); arr((e0 + 4.6, yp), (e0 + 5.4, yp))
        if same:
            T(cx["enc"], yp - 5.0, "same as Affogato", fs=5.8, color=GRY, style="italic")
        xs_end = e0 + 5.4 + 2.2 + 3 * 0.42                         # right edge of slab
        if r == "a":
            # --- sentence path: tokens -> Recap-CLIP -> embedding q
            t0 = C["txt"][0]
            vec(t0 + 0.3, yt - 0.35, 5, 0.6, 0.7, ["#F6D3BF"], horiz=True)
            T(t0 + 1.8, yt - 1.4, "tokens", fs=5.4, color="#555555")
            trap(t0 + 3.9, t0 + 7.3, yt, 4.6, 2.6, "#F6D3BF", RED, "Recap-\nCLIP", fs=5.4)
            flame(t0 + 5.6, yt - 3.2, s=1.0)
            vec(t0 + 8.1, yt - 2.1, 6, 0.75, 0.7, [RED, "#E9A27A", "#F3C3A6"])
            T(t0 + 8.5, yt + 2.6, "$q$", fs=6.4, color=RED)
            arr((C["inp"][1] + 0.1, yt), (t0 + 0.3, yt)); arr((t0 + 3.3, yt), (t0 + 3.9, yt)); arr((t0 + 7.3, yt), (t0 + 8.1, yt))
            # --- fusion: Q/K/V cross-attention (x3) -> conditioned q' -> similarity with point features -> sigmoid
            f0, f1 = C["fus"]
            qx, kx = f0 + 1.6, f0 + 1.6
            for (yy, s) in ((yt, "Q"), (yp + 1.2, "K"), (yp - 1.2, "V")):
                ax.add_patch(Circle((qx, yy), 0.75, fc="white" if s != "Q" else "#F6D3BF", ec=RED if s == "Q" else BLU, lw=0.8, zorder=5))
                T(qx, yy, s, fs=5.8, fontweight="bold", color=RED if s == "Q" else BLU, zorder=6)
            arr((t0 + 8.85, yt), (qx - 0.75, yt), c=RED)
            line([xs_end, f0 + 0.3], [yp, yp], c=BLU); line([f0 + 0.3, f0 + 0.3], [yp - 1.2, yp + 1.2], c=BLU)
            arr((f0 + 0.3, yp + 1.2), (kx - 0.75, yp + 1.2), c=BLU, ms=5); arr((f0 + 0.3, yp - 1.2), (kx - 0.75, yp - 1.2), c=BLU, ms=5)
            # attention matrix (schematic)
            g0x, g0y, gw, gh = f0 + 3.6, yt + 2.2, 4.8, 3.6; rng = np.random.default_rng(3); Aw = rng.random((4, 8)) ** 2
            for i in range(4):
                for j in range(8):
                    ax.add_patch(Rectangle((g0x + j * gw / 8, g0y + i * gh / 4), gw / 8, gh / 4, fc=plt.cm.Oranges(0.15 + 0.7 * Aw[i, j]), ec="white", lw=0.3, zorder=4))
            T(g0x + gw / 2, g0y - 1.0, "cross-attn $\\times3$", fs=5.4, color="#555555")
            arr((qx + 0.75, yt), (g0x, g0y + 0.8), c=RED, cs="angle3,angleA=0,angleB=90")
            arr((kx + 0.75, yp + 1.2), (g0x, g0y + gh - 0.6), c=BLU, ms=5)
            line([kx + 0.75, g0x + gw / 2], [yp - 1.2, yp - 1.2], c=BLU); arr((g0x + gw / 2, yp - 1.2), (g0x + gw / 2, g0y + gh), c=BLU, ms=5)
            # conditioned query q' (mixed colours = sentence + point information)
            vx = g0x + gw + 1.0
            vec(vx, yt + 1.4, 6, 0.75, 0.7, [RED, BLU, "#E9A27A", "#7FB8DD", RED, "#B9A0C9"])
            T(vx + 0.4, yt + 0.55, "$q'$", fs=6.2, color="#6A3D8A")
            arr((g0x + gw, g0y + gh / 2), (vx, g0y + gh / 2), c="#6A3D8A")
            # similarity with point features -> sigmoid heatmap over ALL scene points
            ox, oy = f1 - 2.2, yt + 3.3
            ax.add_patch(Circle((ox, oy), 0.75, fc="white", ec=INK, lw=0.8, zorder=5)); T(ox, oy + 0.05, "$\\cdot$", fs=11, zorder=6)
            arr((vx + 0.75, oy), (ox - 0.75, oy), c="#6A3D8A")
            line([f0 + 0.3, ox], [yp + 2.4, yp + 2.4], c=BLU, ls=(0, (2, 1.5))); line([f0 + 0.3, f0 + 0.3], [yp + 1.2, yp + 2.4], c=BLU, ls=(0, (2, 1.5)))
            arr((ox, yp + 2.4), (ox, oy + 0.75), c=BLU, ls=(0, (2, 1.5)), ms=5)
            T(ox + 0.1, oy - 1.4, "$\\sigma$", fs=6.8, color=INK)
            # (1) annotation
            badge(f0 + 0.9, R_["top"] - 2.2, 1, RED)
            T(f0 + 1.8, R_["top"] - 2.2, "Sentence query is mixed into point features: part cue\nweakens on unseen sentences (sentence-template binding)",
              fs=5.5, ha="left", color=RED)
            # --- selection / abstention: none, only a max rule
            s0, s1 = C["sel"]
            line([ox + 0.75, (s0 + s1) / 2], [oy, oy], c=INK)
            T(s0 + 0.9, oy + 1.6, "$\\hat y(x)$ over all\nscene points", fs=5.2, ha="left", color="#555555")
            dx, dy = (s0 + s1) / 2, yt + 0.2
            ax.add_patch(Polygon([(dx - 3.0, dy), (dx, dy + 1.6), (dx + 3.0, dy), (dx, dy - 1.6)], closed=True, fc="white", ec=RED, lw=0.8, zorder=4))
            T(dx, dy, "max$\\,\\hat y$<0.5\n$\\rightarrow\\varnothing$", fs=5.0, zorder=5)
            arr((dx, oy), (dx, dy + 1.6), c=INK, ms=5)
            badge(s0 + 0.6, R_["top"] - 5.4, 2, RED)
            T(s0 + 1.3, R_["top"] - 5.4, "No object step: other\nobjects get scores (4407:\n%s, not %s)" % (N["w_pick"], N["w_tgt"]),
              fs=5.0, ha="left", va="center", color=RED)
            badge(s0 + 0.6, R_["bot"] + 1.2, 3, RED)
            T(s0 + 1.3, R_["bot"] + 1.2, "max rule only: false abst.\n%.0f%% (seen %.0f%%), AUROC %.2f" % (N["fa_h"], N["fa_s"], N["auroc"]),
              fs=5.0, ha="left", color=RED)
            # --- output
            o0, o1 = C["out"]
            tx, ty, tw, th = thumb(f"{RD}/s2692_o3_O.png", o0 + 3.2, yp - 2.0, 5.2, 8.0)
            T(o0 + 3.2, yp - 6.6, "Affogato\naIoU %.1f" % N["ex_O"], fs=5.6, color=RED, fontweight="bold")
            arr((dx + 3.0, dy), (tx - 0.2, dy), c=INK, ms=5)
        else:
            # --- sentence path: LLM (zero-shot) -> one-hot over 18 affordances
            t0 = C["txt"][0]
            chip(t0 + 1.9, yt + 0.4, s=2.6)
            T(t0 + 1.9, yt - 2.6, "Qwen3-8B", fs=5.4, color="#555555")
            snow(t0 + 3.6, yt + 2.5, r=0.45)
            arr((C["inp"][1] + 0.1, yt + 0.4), (t0 + 0.4, yt + 0.4), c=GRN)
            hx0, bw = t0 + 4.8, 0.27; ia = AFF18.index(N["llm"])
            for i in range(18):
                hgt = 3.6 if i == ia else 0.22
                ax.add_patch(Rectangle((hx0 + i * bw, yt - 1.6), bw * 0.8, hgt, fc=GRN if i == ia else "#BDBDBD", ec="none", zorder=4))
            line([hx0 - 0.1, hx0 + 18 * bw], [yt - 1.6, yt - 1.6], c="#777777", lw=0.5)
            T(hx0 + (ia + .4) * bw, yt + 2.6, N["llm"], fs=5.8, color=GRN, fontweight="bold")
            T(hx0 + 9 * bw, yt - 2.6, "18 affordances", fs=5.4, color="#555555")
            arr((t0 + 3.65, yt + 0.4), (hx0 - 0.15, yt + 0.4), c=GRN)
            # --- fusion: part candidates -> sentence-free node encoder -> g_i ; bank {w_a} ; s_a = w_a . g_i
            f0, f1 = C["fus"]
            # dendrogram (Ward tree) with coloured leaves = part candidates
            lx = np.linspace(f0 + 0.8, f0 + 3.9, 8); ly = yp - 1.6; lc = [MF.SKY] * 3 + [MF.ORANGE] * 2 + ["#CC79A7"] * 3
            def merge(a, b, h): line([a[0], a[0], b[0], b[0]], [a[1], h, h, b[1]], c="#666666", lw=0.6); return ((a[0] + b[0]) / 2, h)
            n = [(x, ly) for x in lx]
            m1 = [merge(n[0], n[1], ly + .7), merge(n[3], n[4], ly + .7), merge(n[5], n[6], ly + .7)]
            m2 = [merge(m1[0], n[2], ly + 1.4), merge(m1[2], n[7], ly + 1.3)]
            m3 = merge(m1[1], m2[1], ly + 2.2); m4 = merge(m2[0], m3, ly + 3.1)
            for (x, y_), c_ in zip(n, lc): ax.add_patch(Circle((x, y_), 0.28, fc=c_, ec="white", lw=0.3, zorder=5))
            for (x, y_) in m1 + m2 + [m3, m4]: ax.add_patch(Circle((x, y_), 0.17, fc="#666666", ec="none", zorder=5))
            T((lx[0] + lx[-1]) / 2, yp - 3.5, "part\ncandidates\n(~200/obj)", fs=5.2, color="#555555")
            line([xs_end, f0 + 0.2], [yp, yp], c=BLU); arr((f0 + 0.2, yp), (f0 + 0.55, yp), c=BLU, ms=5)
            # node encoder: 4 stacked self-attention layers
            nx0 = f0 + 6.4
            for i in range(4):
                ax.add_patch(FancyBboxPatch((nx0 + i * 0.75, yp - 2.0), 0.55, 4.0, boxstyle="round,pad=0,rounding_size=0.25", fc="#CDEBDD", ec=GRN, lw=0.6, zorder=4))
            T(nx0 + 1.1, yp - 3.2, "node encoder\nself-attn $\\times$4", fs=5.2, color="#555555")
            flame(nx0 + 1.1, yp - 5.0, s=0.9)
            arr((lx[-1] + 0.5, yp), (nx0, yp), c=GRN, ms=5)
            # node features g_i
            gx = nx0 + 4.2
            for i, c_ in enumerate([MF.SKY, MF.SKY, MF.ORANGE, "#CC79A7", "#CC79A7"]):
                ax.add_patch(Circle((gx, yp - 1.8 + i * 0.9), 0.36, fc=c_, ec="white", lw=0.4, zorder=5))
            T(gx + 1.1, yp + 1.6, "$g_i$", fs=6.2, color=INK)
            arr((nx0 + 3.0, yp), (gx - 0.45, yp), c=GRN, ms=5)
            # discriminator bank {w_a}
            bx0 = f0 + 1.0; pal = ["#9ECAE1", "#FDD0A2", "#D4B9DA", "#C7E9C0", "#FCBBA1", "#DADAEB", "#BCBDDC"]
            for i, c_ in enumerate(pal):
                hi = i == 3; yy = yt - 2.2 + (0.5 if hi else 0)
                for j in range(5):
                    ax.add_patch(Rectangle((bx0 + i * 1.05, yy + j * 0.62), 0.7, 0.62, fc=GRN if hi else c_, ec=MF.K if hi else "white", lw=0.6 if hi else 0.3, zorder=5 if hi else 4))
            T(bx0 + 3 * 1.05 + 0.35, yt + 1.75, "$w_a$", fs=6.2, color=GRN, va="bottom")
            T(bx0 + 3.6, yt - 3.4, "bank $\\{w_a\\}$, shared across categories", fs=5.2, color="#555555")
            arr((hx0 + (ia + .4) * bw + 1.4, yt + 2.6), (bx0 + 3 * 1.05 - 0.3, yt + 2.35), c=GRN, ms=5, cs="arc3,rad=-0.2")
            T(bx0 - 0.8, yt + 1.5, "select", fs=5.0, color=GRN)
            # dot product -> node score s_a
            ox, oy = gx + 2.4, (yp + yt) / 2 + 0.4
            ax.add_patch(Circle((ox, oy), 0.75, fc="white", ec=INK, lw=0.8, zorder=5)); T(ox, oy + 0.05, "$\\cdot$", fs=11, zorder=6)
            arr((gx + 0.4, yp - 1.8), (ox - 0.4, oy + 0.65), c=GRN, ms=5)
            arr((bx0 + 3 * 1.05 + 0.75, yt + 0.6), (ox - 0.7, oy - 0.3), c=GRN, ms=5)
            sx = ox + 1.4
            for i, L in enumerate([0.4, 0.5, 1.9, 0.6, 0.3]):
                ax.add_patch(Rectangle((sx, oy - 1.9 + i * 0.8), L, 0.6, fc=GRN, ec="none", alpha=0.35 + 0.65 * (L > 1), zorder=4))
            T(sx + 1.0, oy + 2.4, "$s_a$", fs=6.2, color=GRN)
            arr((ox + 0.75, oy), (sx - 0.05, oy), c=GRN, ms=5)
            badge(f0 + 0.9, R_["top"] - 2.2, 1, GRN)
            T(f0 + 1.8, R_["top"] - 2.2, "Sentence enters only as an affordance\nlabel; PartField part cue kept",
              fs=5.5, ha="left", color=GRN)
            # --- selection / abstention (temporary module, dashed)
            s0, s1 = C["sel"]
            tint(s0 + 0.2, s1 - 0.2, R_["bot"] + 2.4, yp + 3.3, "white", ls=(0, (3, 2)), ec=GRY)
            px = s0 + 1.4
            for i, (L, v) in enumerate(zip(["$\\varnothing$", "o1", "o2", "o3", "o4"], [0.25, 0.3, 0.2, 0.25, 2.8])):
                ax.add_patch(Rectangle((px + i * 1.15, yp - 0.6), 0.8, v, fc="#BDBDBD" if i < 4 else GRY, ec="none", zorder=4))
                T(px + i * 1.15 + 0.4, yp - 1.25, L, fs=4.9, color="#555555")
            T((s0 + s1) / 2, yp - 2.5, "$\\pi$ over $\\{\\varnothing,\\mathrm{obj}_{1..K}\\}$", fs=5.4, color=INK)
            badge(s0 + 0.7, yp + 4.4, 2, GRN); badge(s0 + 2.1, yp + 4.4, 3, GRN)
            T(s0 + 2.9, yp + 4.4, "object +\nabstention step", fs=5.2, ha="left", color=GRN)
            mx = (s0 + s1) / 2
            ax.add_patch(Circle((mx, oy), 0.75, fc="white", ec=INK, lw=0.8, zorder=5)); T(mx, oy, "$\\times$", fs=7, zorder=6)
            arr((mx, yp - 3.2), (mx, oy + 0.75), c=GRY, ls=(0, (2, 1.5)), ms=5)
            arr((sx + 2.1, oy), (mx - 0.75, oy), c=GRN, ms=5)
            T(mx, oy - 3.7, "current: temporary\nmodule (reads $q$);\nremaining residual\nloss: object %s,\nabstention %s" % (N["sh"]["obj"], N["sh"]["abs"]),
              fs=5.0, color="#555555", style="italic")
            # product -> output
            o0, o1 = C["out"]
            T((o0 + o1) / 2, yp + 3.6, "$\\hat y(x)=\\pi_{k(x)}\\cdot s_a(x)$", fs=6.0, color=INK)
            tx, ty, tw, th = thumb(f"{RD}/s2692_o3_F.png", o0 + 3.2, yp - 2.0, 5.2, 8.0)
            thumb(f"{RD}/s2692_o3_GT.png", o1 - 3.2, yp - 2.0, 5.2, 8.0)
            T(o0 + 3.2, yp - 6.6, "Ours\naIoU %.1f" % N["ex_F"], fs=5.6, color=GRN, fontweight="bold")
            T(o1 - 3.2, yp - 6.6, "GT\n(target: mug)", fs=5.6, color=INK)
            arr((mx + 0.75, oy), (tx - 0.2, oy), c=GRN, ms=5)
    # results vs Affogato (from files)
    o0, o1 = C["out"]
    T((o0 + o1) / 2, 8.6, "Affogato $\\rightarrow$ Ours, unseen pairs\nscene aIoU  %.2f $\\rightarrow$ %.2f\nfalse abst.  %.0f%% $\\rightarrow$ %.0f%% (not fixed)\n(238 new sentences, 3 seeds)"
      % (N["O"]["scene"], N["F"]["scene"], N["fa_h"], N["fa_hF"]), fs=5.3, color=INK, va="top", linespacing=1.3)
    # legend
    ly_ = 1.3; lx_ = 0.5
    snow(lx_ + 0.5, ly_); T(lx_ + 1.3, ly_, "frozen", fs=5.8, ha="left"); lx_ += 6.0
    flame(lx_ + 0.5, ly_, s=1.0); T(lx_ + 1.3, ly_, "trained", fs=5.8, ha="left"); lx_ += 6.5
    chip(lx_ + 0.6, ly_, s=1.4, label=""); T(lx_ + 2.4, ly_, "external LLM (frozen, few-shot)", fs=5.8, ha="left"); lx_ += 17.5
    badge(lx_ + 0.5, ly_, 1, RED, r=0.5); T(lx_ + 1.3, ly_, "breaks in multi-object / unseen-pair setting", fs=5.8, ha="left"); lx_ += 20.5
    badge(lx_ + 0.5, ly_, 1, GRN, r=0.5); T(lx_ + 1.3, ly_, "our change", fs=5.8, ha="left"); lx_ += 7.0
    ax.add_patch(FancyBboxPatch((lx_, ly_ - 0.5), 1.4, 1.0, boxstyle="round,pad=0,rounding_size=0.2", fc="white", ec=GRY, ls=(0, (3, 2)), lw=0.7))
    T(lx_ + 1.9, ly_, "temporary", fs=5.8, ha="left")
    MF.save(fig, "F13v2_method_vs_affogato")




if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select": select()
    elif cmd == "infer":
        for t in (sys.argv[2:] or ["B", "O", "F"]):
            if len(sys.argv[2:]) == 1: infer(t)
            else: subprocess.run([sys.executable, os.path.abspath(__file__), "infer", t], check=True)
    elif cmd == "prep": prep()
    elif cmd == "render": render()
    else:
        for f in sys.argv[1:]: globals()[f]()
