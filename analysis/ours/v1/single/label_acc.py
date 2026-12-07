"""라벨 정확도: 58 (class, affordance) 조합 macro(=문장 단위) 와 질의 가중(2,416). 정답 = LASO affordance."""
import json
rows = json.load(open("laso_q0_test.json")); out = {}
for a in ("open",):
    M = json.load(open(f"map_{a}.json")); ok = [M[r["q"]] == r["aff"] for r in rows]
    out[a] = dict(sent_acc=round(100 * sum(ok) / len(ok), 1), query_weighted=round(100 * sum(o * r["n"] for o, r in zip(ok, rows)) / sum(r["n"] for r in rows), 1),
                  heldout_sent_acc=round(100 * sum(o for o, r in zip(ok, rows) if r["heldout"]) / sum(r["heldout"] for r in rows), 1),
                  wrong=[f'{r["cls"]}|{r["aff"]}→{M[r["q"]]} (n={r["n"]})' for o, r in zip(ok, rows) if not o])
print(json.dumps(out, ensure_ascii=False, indent=1)); json.dump(out, open("label_acc.json", "w"), ensure_ascii=False, indent=1)
