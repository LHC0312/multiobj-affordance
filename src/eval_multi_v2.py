"""LASO-Multi 의도판 평가 v2. eval_multi.py·part_gap/eval_part.py는 그대로 두고 새로 만든 파일.

 v2 시험 장면: 문장마다 양성 8 + 음성 2장면(LasoMultiIntent.sample 경로 그대로, 문장만 고정).
 한 번 순전파로 장면마다 (1) 장면 aIoU (2) 정답 물체 강제 aIoU (3) 물체 선택 정답 여부 (4) 최대 점수.
 집계: 조합 macro(주) / 문장 가중 / 장면 평균, 신뢰구간 = 문장 군집 부트스트랩(조합 안에서 문장 재표집).

 usage:
   eval_multi_v2.py build QUERIES_V2.json OUT.pkl [--seed 0 --pos 8 --neg 2]
   eval_multi_v2.py eval  CKPT OUT.csv [--scenes PKL]          (DEV=cpu|cuda, Qwen 런은 TEXT_CACHE)
   eval_multi_v2.py summ  OUT.csv
"""
import os, sys, json, pickle, argparse, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = "/home/super/capstone/아포던스"
os.environ.setdefault("TREE_CACHE", f"{R}/runs_multi/cache")
INTENT_FINAL = "/home/super/capstone/3DV/analysis/multiobj/intent_queries_final.json"
SCENES_V2 = f"{R}/runs_multi/test_scenes_intent_v2_s0.pkl"
THRES = np.linspace(0, 1, 20)    # espresso/metrics.py _THRES와 같음(아래 assert)


def aiou(pred, gt):
    """espresso.metrics.sample_metrics의 aIoU와 같은 정의(AUC·SIM 계산만 뺌)."""
    t = gt >= 0.5
    if not t.any(): return np.nan
    m = pred[None] >= THRES[:, None]
    return float(((m & t).sum(1) / (m | t).sum(1)).mean())


# ------------------------------------------------------------------------------------------ build
def build(qfile, out, seed=0, npos=8, nneg=2):
    from espresso.laso_multi import LasoMultiIntent
    V = json.load(open(qfile)); D = LasoMultiIntent(f"{R}/data/LASO/LASO_dataset", "test", qfile=INTENT_FINAL)
    rng = np.random.default_rng(seed); by = {}
    for i, a in enumerate(D.anno): by.setdefault((a["class"], a["affordance"]), []).append(i)
    S = []
    for key in sorted(V):
        c, a = key.split("|"); idx = list(by[(c, a)]); rng.shuffle(idx); ptr = 0
        for e in V[key]:
            D.iq[(c, a)] = [(e["q"], set(e["sat"]))]                  # 이 조합의 후보 문장을 이 문장 하나로
            for neg, n in ((False, npos), (True, nneg)):
                for _ in range(n):
                    i = idx[ptr % len(idx)] if not neg else idx[int(rng.integers(len(idx)))]; ptr += not neg
                    s = D.sample(i, rng, negative=neg); assert s is not None
                    s.update(anno=i, qid=e["qid"], pair=key, qsrc=e.get("src", "")); S.append(s)
    pickle.dump(S, open(out, "wb")); return S


# ------------------------------------------------------------------------------------------ models
def load(ck):
    import torch, hps as H
    a = argparse.Namespace(**json.load(open(os.path.join(os.path.dirname(os.path.dirname(ck)), "args.json"))))
    dev = torch.device(os.environ.get("DEV", "cpu"))
    if "p_aff" in vars(a):                                                     # U1 2슬롯(hps_u1.load_r와 같되 장치만 선택)
        import hps_u1 as U
        H.CLIP_EMB = None; cwd = os.getcwd(); os.chdir(os.path.dirname(os.path.abspath(__file__)))   # clip 경로가 src 기준 상대경로
        H.set_clip(getattr(a, "clip", "")); os.chdir(cwd)
        cd = next(iter(H.CLIP_EMB.values())).shape[-1] if H.CLIP_EMB else 0
        m = U.HPS3R(L=a.layers, clip_dim=cd).to(dev)
        m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=False); m.eval(); return m, "u1", dev
    if a.arch == "aff": import hps_aff  # noqa: F401  (H.build_item·make_model 덮어씀)
    H.CLIP_EMB = None; m, a, dev = H.load_for_eval(ck); return m, a.arch, dev


def run(ck, S):
    import torch, hps as H
    m, fam, dev = load(ck); C = H.Cache("test"); rows = []
    if fam == "u1": from hps_u1 import HPS3R, item_of, collate_r
    with torch.no_grad():
        for j, s in enumerate(S):
            n = len(s["gt"]); t = s["obj"] == s["target"]; yf = None; pick = -1
            if fam == "pp":
                b = H.collate([H.build_item(s, C, True)]); y = m(b, dev)[0].sigmoid()[:n].float().cpu().numpy()
            elif fam == "u1":
                b = collate_r([item_of(s, C)]); lo, ln = m(b, dev); y = HPS3R.maps(lo, ln, b, dev)[1][0, :n].float().cpu().numpy()
                pick = int(lo[0].exp()[1:].max(1).values.argmax())
                if not s["negative"]:
                    r = int(lo[0, s["target"] + 1].argmax()); lo2 = torch.full_like(lo, -1e4); lo2[0, s["target"] + 1, r] = 0; lo2[0, 0, 1 - r] = 0
                    yf = HPS3R.maps(lo2, ln, b, dev)[1][0, :n].float().cpu().numpy()
            else:                                                              # hps3, aff
                b = H.collate([H.build_item(s, C, False)]); lo, ln = m(b, dev); y = H.HPS3.point_map3(lo, ln, b, dev)[0, :n].float().cpu().numpy()
                pick = int(lo[0, 1:].argmax())
                if not s["negative"]:
                    lo2 = torch.full_like(lo, -1e4); lo2[0, s["target"] + 1] = 0
                    yf = H.HPS3.point_map3(lo2, ln, b, dev)[0, :n].float().cpu().numpy()
            r = dict(i=j, qid=s["qid"], pair=s["pair"], heldout=s["heldout"], neg=s["negative"], k=int(s["obj"].max()) + 1,
                     pmax=float(y.max()), pmean=float(y.mean()))
            if not s["negative"]:
                r.update(aiou=aiou(y, s["gt"]), aiou_t=aiou(y[t], s["gt"][t]),
                         forced=aiou(yf[t], s["gt"][t]) if yf is not None else aiou(y[t], s["gt"][t]),   # 점별 PP: 물체 선택 없음 → 대상 물체 점 aIoU
                         objok=float(pick == s["target"]) if pick >= 0 else np.nan, leak=float(y[~t].sum() / max(y.sum(), 1e-9)))
            rows.append(r)
            if j % 500 == 0: print(j, len(S), flush=True)
    return rows


# ------------------------------------------------------------------------------------------ summary
PARTS = dict(heldout=lambda d: d[d.heldout], seen_pairs=lambda d: d[~d.heldout], all=lambda d: d)


def agg(d, key, how):
    d = d[~d[key].isna()]
    if how == "scene": return d[key].mean() * 100
    s = d.groupby(["pair", "qid"])[key].mean()
    return (s.mean() if how == "sent" else s.groupby(level=0).mean().mean()) * 100


def cluster_boot(d, key, B=2000, seed=0):
    """조합 macro의 문장 군집 부트스트랩. d: 양성 행(이미 부분 선택)."""
    rng = np.random.default_rng(seed); s = d[~d[key].isna()].groupby(["pair", "qid"])[key].mean()
    G = [g.values for _, g in s.groupby(level=0)]
    out = np.array([np.mean([g[rng.integers(len(g), size=len(g))].mean() for g in G]) for _ in range(B)]) * 100
    return np.percentile(out, [2.5, 97.5])


def summ(csv):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    D = pd.read_csv(csv); P, N = D[~D.neg], D[D.neg]; res = {}
    for part, f in PARTS.items():
        p = f(P); r = {}
        for key in ("aiou", "forced", "objok", "leak"):
            r[key] = {h: float(agg(p, key, h)) for h in ("macro", "sent", "scene")}
        r["aiou"]["ci_macro"] = list(cluster_boot(p, "aiou")); r["forced"]["ci_macro"] = list(cluster_boot(p, "forced"))
        n = f(N); r["nacc"] = float((n.pmax < .5).mean() * 100)
        r["abstain_auroc"] = float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p.pmax, n.pmax]) * 100)
        r["n_pos"], r["n_neg"], r["n_sent"], r["n_pair"] = len(p), len(n), int(p.groupby(["pair", "qid"]).ngroups), int(p.pair.nunique())
        res[part] = r
    return res


if __name__ == "__main__":
    from espresso.metrics import _THRES
    assert np.allclose(_THRES, THRES), "aIoU 문턱이 espresso.metrics와 다름"
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("args", nargs="*")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pos", type=int, default=8); ap.add_argument("--neg", type=int, default=2)
    ap.add_argument("--scenes", default=SCENES_V2); ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "build":
        S = build(a.args[0], a.args[1], a.seed, a.pos, a.neg); print(len(S), sum(not s["negative"] for s in S))
    elif a.cmd == "eval":
        import torch, pandas as pd
        torch.set_num_threads(int(os.environ.get("THREADS", 6)))
        S = pickle.load(open(a.scenes, "rb")); S = S[:a.n] if a.n else S; t0 = time.time()
        rows = run(a.args[0], S); os.makedirs(os.path.dirname(os.path.abspath(a.args[1])), exist_ok=True)
        pd.DataFrame(rows).to_csv(a.args[1], index=False)
        r = summ(a.args[1]); r.update(ckpt=a.args[0], scenes=a.scenes, sec=time.time() - t0)
        json.dump(r, open(a.args[1].replace(".csv", ".json"), "w"), indent=1)
        print(json.dumps({p: dict(aiou=r[p]["aiou"], forced=r[p]["forced"]) for p in ("heldout", "all")}))
    elif a.cmd == "summ":
        print(json.dumps(summ(a.args[0]), indent=1))
