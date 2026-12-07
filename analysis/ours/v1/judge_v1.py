"""Ours v1 판정. eval_fix/judge_v2.py의 judge()와 같은 계산(같은 agg·cluster_boot·PARTS import), 팔 CSV 경로만 다르다.
 규칙: 이득 = Δ > max(2×기준 시드 SD, 1.0) ∧ 시드 짝 3개 양수 ∧ 문장 군집 95% 하한 > 0 (손해는 대칭).
 O가 낀 비교는 forced 대신 aiou_t (judge_v2 주석 규칙). 팔 = v1-openfs(Qwen3-8B few-shot 라벨). 출력: stdout 표 + out/judge_v1_openfs.json"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/super/capstone/아포던스/src")
from eval_multi_v2 import agg, cluster_boot, PARTS

H = "/home/super/capstone/3DV/analysis"; V1 = f"{H}/ours/v1"
NEW = set(json.load(open(f"{H}/eval_fix/new_subset_qids.json"))["qids"])
SEEDS = (0, 1, 2)
PATH = {
    ("v1-openfs", "unseen"): f"{V1}/eval/V1openfs_unseen_s{{s}}.csv",
    ("B", "unseen"): f"{H}/eval_fix/eval/B_unseen_s{{s}}.csv", ("O", "unseen"): f"{H}/eval_fix/eval/O_unseen_s{{s}}.csv",
}


def load(arm, st):
    return [pd.read_csv(PATH[(arm, st)].format(s=s)) for s in SEEDS]


def judge(arm, base, st, key, part, sub, B=2000):
    """judge_v2.judge와 같은 계산."""
    A_, B_ = load(arm, st), load(base, st)
    sel0 = PARTS[part]; sel = sel0 if sub == "all" else (lambda d: (lambda x: x[x.qid.isin(NEW)])(sel0(d)))
    va, vb, diffs = [], [], []
    for a, b in zip(A_, B_):
        a, b = sel(a[~a.neg]), sel(b[~b.neg]); assert (a.i.values == b.i.values).all()
        va.append(agg(a, key, "macro")); vb.append(agg(b, key, "macro"))
        diffs.append(a[key].values - b[key].values)
    d = np.array(va) - np.array(vb); thr = max(2 * np.std(vb, ddof=1), 1.0)
    D = sel(A_[0][~A_[0].neg])[["pair", "qid"]].copy(); D["diff"] = np.nanmean(diffs, 0)
    ci = cluster_boot(D, "diff", B)
    ver = "이득" if d.mean() > thr and (d > 0).all() and ci[0] > 0 else ("손해" if d.mean() < -thr and (d < 0).all() and ci[1] < 0 else "차이 없음")
    return dict(cmp=f"{arm} vs {base}", setting=st, key=key, part=part, sub=sub, arm=np.round(va, 2).tolist(), base=np.round(vb, 2).tolist(),
                d=np.round(d, 2).tolist(), mean=round(float(d.mean()), 2), thr=round(float(thr), 2), ci=np.round(ci, 2).tolist(), verdict=ver)


def nacc(arm, st, part, sub="all"):
    """음성 장면 pmax<0.5 비율(eval_multi_v2.summ와 같은 정의), 시드별. sub="new"면 새 문장(H238) 음성 장면만."""
    out = []
    for d in load(arm, st):
        n = PARTS[part](d[d.neg])
        if sub == "new": n = n[n.qid.isin(NEW)]
        out.append(round(float((n.pmax < .5).mean() * 100), 1))
    return out


if __name__ == "__main__":
    # usage: judge_v1.py [OUT.json]  (기본 out/judge_v1_openfs.json). v1-openfs는 unseen 설정만 평가했다.
    arm, res = "v1-openfs", []
    for base in ("B", "O"):
        k2 = "forced" if base == "B" else "aiou_t"
        plan = [("unseen", "aiou", "heldout", "new"), ("unseen", "aiou", "heldout", "all"),
                ("unseen", k2, "heldout", "new"), ("unseen", k2, "heldout", "all"), ("unseen", "aiou", "seen_pairs", "all")]
        for st, key, part, sub in plan:
            r = judge(arm, base, st, key, part, sub); res.append(r)
            print(f"{r['cmp']:18s} {st:6s} {part:10s} {sub:3s} {key:6s} 팔 {r['arm']} 기준 {r['base']} 짝 {r['d']} Δ {r['mean']:+.2f} "
                  f"문턱 {r['thr']:.2f} 군집95% {r['ci']} → {r['verdict']}", flush=True)
    N = {a: nacc(a, "unseen", "heldout", "new") for a in (arm, "B", "O")}
    for k, v in N.items(): print("N-acc H238", k, v, round(float(np.mean(v)), 1))
    json.dump(dict(judge=res, nacc=N), open(sys.argv[1] if len(sys.argv) > 1 else f"{V1}/out/judge_v1_openfs.json", "w"), indent=1, ensure_ascii=False)
