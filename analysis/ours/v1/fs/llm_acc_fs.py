"""usage: llm_acc_fs.py MAP.json OUT.json
 LLM 라벨 맵({문장: affordance})의 affordance 정확도(조합 macro).
 시험 v2 문장: eval_fix/test_queries_v2.json(492문장, qid·cat·aff, 처음 보는 조합 여부 = espresso.data.laso_is_heldout).
 val(옛 시험) 문장: fs/emb.pt(fs/embed.py 출력) role=test_old."""
import sys, json, numpy as np, torch
H = "/home/super/capstone/3DV/analysis"; V1 = f"{H}/ours/v1"
sys.path.insert(0, "/home/super/capstone/아포던스/src")
from espresso.data import laso_is_heldout
V = json.load(open(f"{H}/eval_fix/test_queries_v2.json"))
T = {e["qid"]: dict(q=e["q"], cat=k.split("|")[0], aff=k.split("|")[1], held=laso_is_heldout(*k.split("|"))) for k, lst in V.items() for e in lst}
OPEN = json.load(open(sys.argv[1]))
NEW = {"display", "keyboard", "microwave", "scissors"}
sub = set(json.load(open(f"{H}/eval_fix/new_subset_qids.json"))["qids"])
rows = {k: dict(cat=v["cat"], aff=v["aff"], held=v["held"], open=OPEN[v["q"]]) for k, v in T.items()}
E = torch.load(f"{V1}/fs/emb.pt", weights_only=False)["rows"]
val = {f"val{i}": dict(cat=r["cat"], aff=r["aff"], held=r["heldout"], open=OPEN[r["q"]]) for i, r in enumerate(E) if r["role"] == "test_old"}
cells = (("held15_sub", lambda k, v: v["held"] and k in sub), ("known8_sub", lambda k, v: v["held"] and v["cat"] not in NEW and k in sub),
         ("new7_sub", lambda k, v: v["held"] and v["cat"] in NEW and k in sub), ("held15_all", lambda k, v: v["held"]),
         ("known8_all", lambda k, v: v["held"] and v["cat"] not in NEW), ("new7_all", lambda k, v: v["held"] and v["cat"] in NEW),
         ("seen_pairs", lambda k, v: not v["held"]))
acc = {}
for nm, f in cells:
    d = {k: v for k, v in rows.items() if f(k, v)}; pairs = sorted({v["cat"] + "|" + v["aff"] for v in d.values()})
    def mac(m): return round(100 * np.mean([np.mean([v[m] == v["aff"] for v in d.values() if v["cat"] + "|" + v["aff"] == p]) for p in pairs]), 1)
    acc[nm] = dict(n=len(d), pairs=len(pairs), open=mac("open"))
pairs = sorted({v["cat"] + "|" + v["aff"] for v in val.values()})
acc["val_old_test"] = dict(n=len(val), pairs=len(pairs), open=round(100 * np.mean([np.mean([v["open"] == v["aff"] for v in val.values() if v["cat"] + "|" + v["aff"] == p]) for p in pairs]), 1))
per = {}
for v in rows.values():
    if v["held"]:
        p = v["cat"] + "|" + v["aff"]; d = per.setdefault(p, dict(n=0, open=0, open_err={}))
        d["n"] += 1; d["open"] += v["open"] == v["aff"]
        if v["open"] != v["aff"]: d["open_err"][str(v["open"])] = d["open_err"].get(str(v["open"]), 0) + 1
json.dump(dict(acc_pair_macro=acc, per_heldout_pair_all=per), open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
for k, v in acc.items(): print(k, v)
for p, d in sorted(per.items()): print(p, d)
