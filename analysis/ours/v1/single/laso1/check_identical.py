"""플래그 끔 동일성 확인: hps_aff.py(원본 또는 수정본)를 __main__으로 돌리되 H.train 대신 args·첫 배치·초기 모델 해시를 덤프.
 usage: check_identical.py HPS_AFF_PATH OUT.json  -- <hps_aff 학습 인자...>"""
import sys, os, json, hashlib, runpy, numpy as np, torch
sys.path.insert(0, "/home/super/capstone/아포던스/src")
import hps as H
src, out = sys.argv[1], sys.argv[2]; argv = sys.argv[sys.argv.index("--") + 1:]
def h(x):
    if isinstance(x, torch.Tensor): return hashlib.md5(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return hashlib.md5(json.dumps(x).encode()).hexdigest()
def fake_train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    m = H.make_model(a); sd = m.state_dict()
    ds = H.SceneStream(os.environ.get("TRAIN_SPLIT", "train"), a.setting, a.seed, a.arch == "pp", a.neg_frac, a.k1)
    it = H.bucket_iter(iter(ds), a.bs // a.accum, a.arch == "pp"); b1 = next(it); b2 = next(it)
    VS = H.val_scenes()
    r = dict(args=vars(a), stream=type(ds).__name__, batch1={k: h(v) for k, v in b1.items()}, batch2={k: h(v) for k, v in b2.items()},
             q1=b1["q"][:3], nval=len(VS), val_q0=VS[0]["q"], val_h=h([float(s["gt"].sum()) for s in VS]),
             model={k: h(v) for k, v in sorted(sd.items()) if not k.startswith("text.")})
    json.dump(r, open(out, "w"), indent=1, ensure_ascii=False); print("dumped", out, r["stream"], r["nval"], r["q1"])
H.train = fake_train
sys.argv = [src] + argv
runpy.run_path(src, run_name="__main__")
