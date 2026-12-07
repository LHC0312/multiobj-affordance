"""F14 (qualitative comparison: GT, v3.1, Affogato, Ours v1 with Qwen3-8B few-shot labels). Read-only on all data sources;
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
  $P make_figs_b3.py f14
"""
import os, sys, json, pickle, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RD = f"{HERE}/_render_b3"; os.makedirs(RD, exist_ok=True)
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
