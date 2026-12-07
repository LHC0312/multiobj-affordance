"""LASO 공식 단일 물체 시험(test 2,416, Question0) — LasoMulti test 단일 물체 장면 + 공식 지표.
 지표 두 벌을 같은 예측에서 계산한다.
  (1) ours  : espresso/metrics.py sample_metrics(aIoU·AUC·SIM·MAE), nanmean — ft_laso_seen 19.50과 같은 계산.
  (2) official: PointRefer/LASO 공식 eval_lyc.py의 calculate_batch_iou_auc / calculate_batch_sim / calculate_batch_mae 함수 본문을
      그 파일에서 ast로 그대로 읽어 실행, 전체 = 합/개수(eval_lyc.evaluate의 overall_metrics). LASO 논문 표의 IoU(=후속 논문의 aIoU)·AUC·SIM·MAE.
 라벨(p(a|q) 자리): 환경변수 AFF_ORACLE=llm + AFF_LLM_MAP(Qwen3-8B few-shot 맵 map_open.json), AFF_ORACLE=1(정답, 진단), 없으면 모델 자신의 p(a|q).
 usage: (hps_aff 래퍼로) eval_laso1.py OUT.csv CKPT [LIMIT]"""
import os, sys, ast, json, numpy as np, torch, pandas as pd
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
sys.path.insert(0, "/home/super/capstone/아포던스/src")
os.environ.setdefault("TREE_CACHE", "/home/super/capstone/아포던스/runs_multi/cache")
import hps as H
from espresso.laso_multi import LasoMulti
from espresso.metrics import sample_metrics
from espresso.data import laso_is_heldout
from sklearn.metrics import roc_auc_score

LYC = "/home/super/capstone/아포던스/baselines/pointrefer/code/eval_lyc.py"     # LASO 공식 평가 코드(PointRefer 저장소)
_t = ast.parse(open(LYC).read()); OFF = {"np": np, "roc_auc_score": roc_auc_score}
exec(compile(ast.Module([n for n in _t.body if isinstance(n, ast.FunctionDef) and n.name in
                         ("calculate_batch_iou_auc", "calculate_batch_sim", "calculate_batch_mae")], []), LYC, "exec"), OFF)

m, a, dev = H.load_for_eval(sys.argv[2]); C = H.Cache("test"); D = LasoMulti(H.ROOT, "test"); rows = []
lim = int(sys.argv[3]) if len(sys.argv) > 3 else len(D.anno)
with torch.no_grad():
    for i, an in enumerate(D.anno[:lim]):
        sid = str(an["shape_id"]); X = D.points(sid)
        s = dict(xyz=X, gt=np.asarray(an["mask"], np.float32), obj=np.zeros(len(X), int), sids=[sid], offs=np.zeros((1, 3), np.float32),
                 q=D.questions[(an["class"], an["affordance"])]["Question0"], negative=False, target=0, aff=an["affordance"])
        b = H.collate([H.build_item(s, C, False)]); y = H.HPS3.point_map3(*m(b, dev), b, dev)[0].float().cpu().numpy()
        aiou, auc, sim, mae = sample_metrics(y, s["gt"])
        oi, oa = OFF["calculate_batch_iou_auc"](y[None], s["gt"][None]); osim = OFF["calculate_batch_sim"](y[None], s["gt"][None]); omae = OFF["calculate_batch_mae"](y[None], s["gt"][None])
        rows.append(dict(i=i, cls=an["class"], aff=an["affordance"], heldout=laso_is_heldout(an["class"], an["affordance"]),
                         aiou=aiou, auc=auc, sim=sim, mae=mae, o_iou=oi[0], o_auc=oa[0], o_sim=osim[0], o_mae=omae[0]))
P = pd.DataFrame(rows); P.to_csv(sys.argv[1], index=False)


def summ(Q):
    return {k: float(v) for k, v in dict(n=len(Q), aIoU_ours=Q.aiou.mean() * 100, AUC_ours=Q.auc.mean() * 100, SIM_ours=Q.sim.mean(), MAE_ours=Q.mae.mean(),
                IoU_official=Q.o_iou.sum() / len(Q) * 100, AUC_official=Q.o_auc.sum() / len(Q) * 100, SIM_official=Q.o_sim.sum() / len(Q),
                MAE_official=Q.o_mae.sum() / len(Q)).items()}


r = dict(ckpt=sys.argv[2], label=os.environ.get("AFF_ORACLE", "model") + ":" + os.path.basename(os.environ.get("AFF_LLM_MAP", "")),
         setting=getattr(a, "setting", "?"), all=summ(P), heldout=summ(P[P.heldout]) if P.heldout.any() else None,
         seen_pairs=summ(P[~P.heldout]))
print(json.dumps(r)); json.dump(r, open(sys.argv[1].replace(".csv", ".json"), "w"), indent=1)
