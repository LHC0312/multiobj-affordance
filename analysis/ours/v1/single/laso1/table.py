"""laso1/eval/*.json → FAIR_PLAN §6 표(마크다운). usage: table.py"""
import json, glob, os
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval")
print("| run | 라벨 | n | IoU(공식) | AUC | SIM | MAE | aIoU(ours) | 보류 15조합 IoU | 학습 조합 IoU |"); print("|---|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(E + "/*.json")):
    r = json.load(open(f)); arm, run = os.path.basename(f)[:-5].split("_", 1); a = r["all"]; h = r.get("heldout") or {}; s = r["seen_pairs"]
    print(f"| {run} | {arm} | {int(a['n'])} | {a['IoU_official']:.2f} | {a['AUC_official']:.2f} | {a['SIM_official']:.3f} | {a['MAE_official']:.3f} | "
          f"{a['aIoU_ours']:.2f} | {h.get('IoU_official', float('nan')):.2f} | {s['IoU_official']:.2f} |")
