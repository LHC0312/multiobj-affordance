"""v2 판정: Δ = 팔 − 기준(3시드, 조합 macro). 이득 = Δ > max(2×기준 시드 SD, 1.0) ∧ 시드 짝 3개 모두 양수 ∧ 문장 군집 부트스트랩 95% 하한 > 0.
 비교용으로 같은 데이터의 기존식 장면 부트스트랩(장면 평균 차이, 장면 재표집) 구간도 낸다.
 부분집합(--sub): all = v2 시험 문장 전체, new = 옛 val/시험 문장과 겹치지 않는 새 문장(new_subset_qids.json, 238/300),
   both(기본) = 두 판정을 함께. 새 문장 부분집합은 처음 보는 조합(part=heldout) 비교에만 적용(학습 조합 문장은 늘리지 않아 새 문장이 없음).
   배경: laso_multi.py LasoMultiIntent가 val 장면에도 test 문장을 써서 과거 best.pt 선택이 옛 시험 문장을 봤다(12/06 T-critic).
 usage: judge_v2.py [--sub all|new|both] [--only ARM,ARM] [EVAL_DIR]   → stdout 표 + EVAL_DIR/judge_v2.json"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/super/capstone/아포던스/src")
from eval_multi_v2 import agg, cluster_boot, PARTS
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("--sub", default="both", choices=["all", "new", "both"]); _ap.add_argument("--only", default="")
_ap.add_argument("E", nargs="?", default="/home/super/capstone/3DV/analysis/eval_fix/eval"); ARGS = _ap.parse_args(); E = ARGS.E
NEW = set(json.load(open("/home/super/capstone/3DV/analysis/eval_fix/new_subset_qids.json"))["qids"])
SEEDS = (0, 1, 2)

# (팔, 기준, 설정, 지표, 부분, 과거 판정 출처·결과)
CMP = [
    ("H3n", "O", "seen", "aiou", "all", "15절 seen: 이득 (+1.72)"),
    ("H3n", "O", "unseen", "aiou", "heldout", "15절 unseen: 차이 없음 (+0.76)"),
    ("H3", "O", "seen", "aiou", "all", "15절 seen CLIP: 이득 (+2.02)"),
    ("H3", "O", "unseen", "aiou", "heldout", "15절 unseen CLIP: 차이 없음 (−0.42)"),
    ("I", "A", "unseen", "aiou", "heldout", "16.8 U1 주: 차이 없음 (−1.07)"),
    ("I", "S", "unseen", "aiou", "heldout", "16.8 보조: 차이 없음 (−1.32)"),
    ("A", "S", "unseen", "aiou", "heldout", "16.8 보조(기록 없음)"),
    ("I", "A", "seen", "aiou", "all", "16.8 seen 전체: 차이 없음 (+0.10)"),
    ("I", "S", "seen", "aiou", "all", "16.8 seen 전체: 차이 없음 (−0.84)"),
    ("A", "S", "seen", "aiou", "all", "16.8 seen 전체: 차이 없음 (−0.94)"),
    ("N", "S", "unseen", "objok", "heldout", "17.1 주(물체 정확도): (a) 근거 있음 (+6.0, 문턱 5.2)"),
    ("N", "S", "unseen", "aiou", "heldout", "17.1: 차이 없음 (+0.11)"),
    ("N", "S", "unseen", "aiou", "all", "17.1 전체: 이득 (+1.38)"),
    ("Q", "B", "unseen", "forced", "heldout", "part-gap 주"),
    ("Q", "B", "seen", "forced", "all", "part-gap 보조"),
    ("Q", "B", "seen", "aiou", "all", "part-gap 보조"),
    ("Q", "B", "unseen", "aiou", "heldout", "part-gap 보조"),
    ("F", "B", "unseen", "forced", "heldout", "aff-factor 주"),
    ("F", "B", "seen", "forced", "all", "aff-factor 보조"),
    ("F", "B", "unseen", "aiou", "heldout", "aff-factor 보조"),
    ("F", "B", "seen", "aiou", "all", "aff-factor 보조"),
    # 모든 비교에서 장면 aIoU ↔ 강제 aIoU 양쪽을 함께 본다
    # O(점별 PP)는 물체 선택 인자가 없어 정답 물체 오라클(π=1)을 같은 정의로 만들 수 없다 → O가 낀 비교는 강제 aIoU를 쓰지 않고
    # 오라클 없는 대상 물체 aIoU(aiou_t: 장면 지도 그대로, 대상 물체 점에서만 aIoU)끼리 비교한다. (12/06 T-critic 지적으로 수정)
    ("H3n", "O", "unseen", "aiou_t", "heldout", "(새로 봄) 대상 물체 aIoU, 오라클 없음"),
    ("H3", "O", "unseen", "aiou_t", "heldout", "(새로 봄) 대상 물체 aIoU, 오라클 없음"),
    ("I", "A", "unseen", "forced", "heldout", "(새로 봄)"),
    ("N", "S", "unseen", "forced", "heldout", "(새로 봄)"),
]


# 팔 계열별 지표 정의 (출력에 함께 적음)
FAM = {"H3n": "hps3", "H3": "hps3", "B": "hps3", "Q": "hps3", "F": "aff(hps3 경로)", "O": "pp", "S": "u1", "A": "u1", "I": "u1", "N": "u1"}
DEF = {("forced", "hps3"): "π=정답 물체 원-핫(오라클), 대상 물체 점 aIoU",
       ("forced", "aff(hps3 경로)"): "π=정답 물체 원-핫(오라클), 대상 물체 점 aIoU",
       ("forced", "u1"): "정답 물체 확률이 큰 슬롯=정답 물체, 다른 슬롯=∅(오라클), 대상 물체 점 aIoU",
       ("forced", "pp"): "사용 금지(오라클 없음, 다른 팔과 정의가 다름)",
       ("aiou_t", None): "오라클 없음: 장면 지도 그대로, 대상 물체 점에서만 aIoU",
       ("aiou", None): "장면 전체 점 aIoU", ("objok", None): "물체 선택 정확도"}


def defn(key, arm):
    return DEF.get((key, FAM[arm]), DEF.get((key, None), key))


def load(n):
    f = f"{E}/{n}.csv"
    return pd.read_csv(f) if os.path.exists(f) else None


def judge(arm, base, st, key, part, B=2000, sub="all"):
    A_ = [load(f"{arm}_{st}_s{s}") for s in SEEDS]; B_ = [load(f"{base}_{st}_s{s}") for s in SEEDS]
    if any(x is None for x in A_ + B_): return None
    assert not (key == "forced" and "pp" in (FAM[arm], FAM[base])), "O(pp)는 강제 aIoU 비교에 넣지 않는다"
    sel0 = PARTS[part]; sel = sel0 if sub == "all" else (lambda d: (lambda x: x[x.qid.isin(NEW)])(sel0(d)))
    va, vb, diffs = [], [], []
    for a, b in zip(A_, B_):
        a, b = sel(a[~a.neg]), sel(b[~b.neg]); assert (a.i.values == b.i.values).all()
        va.append(agg(a, key, "macro")); vb.append(agg(b, key, "macro"))
        diffs.append(a[key].values - b[key].values)
    d = np.array(va) - np.array(vb); thr = max(2 * np.std(vb, ddof=1), 1.0)
    D = sel(A_[0][~A_[0].neg])[["pair", "qid"]].copy(); D["diff"] = np.nanmean(diffs, 0)
    ci = cluster_boot(D, "diff", B)
    rng = np.random.default_rng(0); x = D["diff"].dropna().values
    ci_scene = np.percentile([rng.choice(x, len(x)).mean() * 100 for _ in range(B)], [2.5, 97.5])
    ver = "이득" if d.mean() > thr and (d > 0).all() and ci[0] > 0 else ("손해" if d.mean() < -thr and (d < 0).all() and ci[1] < 0 else "차이 없음")
    return dict(arm=np.round(va, 2).tolist(), base=np.round(vb, 2).tolist(), d=np.round(d, 2).tolist(), mean=round(float(d.mean()), 2), thr=round(float(thr), 2),
                ci=np.round(ci, 2).tolist(), ci_scene_old_style=np.round(ci_scene, 2).tolist(), verdict=ver,
                sent_w=round(float(np.mean([agg(sel(a[~a.neg]), key, "sent") - agg(sel(b[~b.neg]), key, "sent") for a, b in zip(A_, B_)])), 2),
                scene_mean=round(float(np.mean([agg(sel(a[~a.neg]), key, "scene") - agg(sel(b[~b.neg]), key, "scene") for a, b in zip(A_, B_)])), 2))


if __name__ == "__main__":
    res = []; only = set(filter(None, ARGS.only.split(",")))
    for arm, base, st, key, part, old in CMP:
      if only and arm not in only and base not in only: continue
      for sub in (["all", "new"] if ARGS.sub == "both" else [ARGS.sub]):
        if sub == "new" and part != "heldout": continue
        r = judge(arm, base, st, key, part, sub=sub)
        if r is None: print(f"{arm} vs {base} {st} {key}.{part}: 런 없음"); break
        r.update(cmp=f"{arm} vs {base}", setting=st, key=key, part=part, sub=sub, old=old, def_arm=defn(key, arm), def_base=defn(key, base)); res.append(r)
        print(f"[{'v2전체' if sub == 'all' else '새문장'}] {arm:3s} vs {base:2s} {st:6s} {key}.{part:8s} 팔 {r['arm']} 기준 {r['base']} 짝 {r['d']} Δ {r['mean']:+.2f} 문턱 {r['thr']:.2f} "
              f"군집95% {r['ci']} (장면식 {r['ci_scene_old_style']}) 문장가중 {r['sent_w']:+.2f} 장면평균 {r['scene_mean']:+.2f} → {r['verdict']} | 과거 {old}\n      정의: {arm}={r['def_arm']} / {base}={r['def_base']}")
    json.dump(res, open(f"{E}/judge_v2.json" if not only else f"{E}/judge_v2_{'_'.join(sorted(only))}.json", "w"), indent=1, ensure_ascii=False)
