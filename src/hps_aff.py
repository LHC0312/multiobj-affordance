"""Ours v1 (F 구조): v3.1(HPS3)의 부위 헤드만 분해 구조로 바꾼다.
  s_i = Σ_a p(a|q) σ(z_{i,a}),  p(a|q) = softmax(MLP(Recap-CLIP pooled)),  z_{i,a} = w_a·LN(g_i) + b_a,
  g_i = 문장 없는 노드 부호기(self-attn+FFN 4층, 같은 물체 노드끼리만; 입력 = PartField 노드 평균 + 물체 좌표 PE + 크기·깊이).
  물체 선택 π(Stage A)는 HPS3 그대로(같은 디코더·같은 출력). 손실 = v3.1 손실 + CE(p(a|q), 질의 affordance).
  F-Q(선택): 환경변수 AFF_TEXT_CACHE=Qwen 캐시 경로들 → p(a|q)의 입력만 Qwen pooled. 물체 선택·노드 부호기는 F와 같다(Stage A는 Recap-CLIP).
  forward는 (물체 로그확률, 노드 로짓 = logit(s_i))를 돌려주므로 hps의 점 지도·평가 코드를 그대로 쓴다.
  이 파일은 hps 모듈의 make_model/step_loss/build_item/collate/predict_items를 덮어쓴다(hps3 동작은 바꾸지 않음).
 usage: hps_aff.py train --arch aff --setting seen|unseen --out DIR --seed S   (평가: import hps_aff 뒤 eval 스크립트 실행)"""
import json
import os, sys, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hps as H

AFFS = ['contain', 'cut', 'display', 'grasp', 'lay', 'lift', 'listen', 'move', 'open', 'pour', 'press', 'pull', 'push', 'sit', 'stab',
        'support', 'wear', 'wrap_grasp']                                   # LASO affordance 18종(정렬)
A2I = {a: i for i, a in enumerate(AFFS)}


class SLayer(nn.Module):
    """H.Layer에서 문장 cross-attention을 뺀 층(self-attn -> FFN)."""
    def __init__(self, d, h=8):
        super().__init__()
        self.n2, self.self_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, h, batch_first=True)
        self.n3, self.ffn = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, xpad):
        h = self.n2(x); x = x + self.self_attn(h, h, h, key_padding_mask=xpad, need_weights=False)[0]
        return x + self.ffn(self.n3(x))


class HPSAff(H.HPS3):
    def __init__(self, d=256, L=4, clip_dim=0, n_aff=18):
        super().__init__(d=d, L=L, clip_dim=clip_dim)
        self.aff_tc = None                                                       # F-Q: p(a|q) 입력만 고정 Qwen3-Embedding-8B pooled(AFF_TEXT_CACHE)
        if os.environ.get("AFF_TEXT_CACHE"):
            from text_cache import CachedText; self.aff_tc = CachedText(os.environ["AFF_TEXT_CACHE"]).d
        ed = next(iter(self.aff_tc.values()))[0].shape[-1] if self.aff_tc is not None else self.text.embed_dim
        self.aff_head = nn.Sequential(nn.LayerNorm(ed), nn.Linear(ed, d), nn.GELU(), nn.Linear(d, n_aff))
        self.p_in = nn.Sequential(nn.LayerNorm(448), nn.Linear(448, d), nn.GELU(), nn.Linear(d, d))
        self.p_pe, self.p_geo = H.FourierPE(d), nn.Linear(2, d)
        self.p_layers = nn.ModuleList(SLayer(d) for _ in range(L))
        self.p_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_aff))
        self.aff_logp = None

    def part_logits(self, b, dev):
        """z (B, M, n_aff): 같은 물체 노드끼리만 attention. 노드는 물체 순서로 이어져 있다(build_item)."""
        g = self.p_in(b["tok"].to(dev)) + self.p_pe(b["cobj"].to(dev)) + self.p_geo(b["geo"].to(dev))
        B, M, d = g.shape; nobj = b["nobj"].to(dev); valid = ~b["npad"].to(dev); Kx = b["oroot"].shape[1]
        cnt = F.one_hot(nobj, Kx).mul(valid[..., None]).sum(1)                    # (B, Kx)
        start = cnt.cumsum(1) - cnt; pos = torch.arange(M, device=dev)[None] - start.gather(1, nobj)
        Mo = int(cnt.max()); row = torch.arange(B, device=dev)[:, None] * Kx + nobj
        rb, pb = row[valid], pos[valid]
        rows = torch.nonzero(cnt.flatten() > 0).squeeze(1); remap = torch.full((B * Kx,), -1, dtype=torch.long, device=dev)
        remap[rows] = torch.arange(len(rows), device=dev); rr = remap[rb]
        X = g.new_zeros(len(rows), Mo, d); X[rr, pb] = g[valid]
        pad = torch.arange(Mo, device=dev)[None] >= cnt.flatten()[rows][:, None]
        for l in self.p_layers: X = l(X, pad)
        z = self.p_out(X).float(); out = z.new_zeros(B, M, z.shape[-1]); out[valid] = z[rr, pb]
        return out

    def forward(self, b, dev):
        lo, _ = super().forward(b, dev)                                          # Stage A: v3.1 그대로(노드 출력은 버림)
        if self.aff_tc is not None: P = torch.stack([self.aff_tc[q][0] for q in b["q"]]).float().to(dev)   # 없는 문장은 KeyError
        else: P, _, _ = self.text_feats(b["q"], dev)
        la = self.aff_head(P).float().log_softmax(-1); self.aff_logp = la          # (B, n_aff)
        if os.environ.get("AFF_ORACLE") in ("1", "llm"):                         # 진단(평가 전용): p(a|q) 대신 정답(1) 또는 LLM 예측(llm) affordance 원-핫
            if os.environ["AFF_ORACLE"] == "llm":                                # 12/07 03:0x 추가: AFF_LLM_MAP = {문장: affordance}
                global _LLM_MAP
                if _LLM_MAP is None: _LLM_MAP = json.load(open(os.environ["AFF_LLM_MAP"]))
                y = torch.tensor([A2I.get(_LLM_MAP.get(q), -1) for q in b["q"]], device=dev)
            else: y = b["aff"].to(dev)
            oh = F.one_hot(y.clamp(min=0), la.shape[-1]).float()
            la = torch.where((y >= 0)[:, None], oh.clamp(min=1e-12).log(), la)
        z = self.part_logits(b, dev)
        ls = torch.logsumexp(la[:, None] + F.logsigmoid(z), -1); l1s = torch.logsumexp(la[:, None] + F.logsigmoid(-z), -1)
        return lo, ls - l1s                                                      # logit(s_i)


_LLM_MAP = None
# ------------------------------------------------------------------ hps 모듈 덮어쓰기
_build, _collate, _make, _step, _pred = H.build_item, H.collate, H.make_model, H.step_loss, H.predict_items


def build_item(s, C, need_points):
    it = _build(s, C, need_points); it["aff"] = A2I.get(s.get("aff"), -1); return it


def collate(items):
    out = _collate(items); out["aff"] = torch.tensor([i.get("aff", -1) for i in items]); return out


def make_model(a):
    if a.arch == "aff":
        H.set_clip(getattr(a, "clip", "")); cd = next(iter(H.CLIP_EMB.values())).shape[-1] if H.CLIP_EMB else 0
        return HPSAff(L=a.layers, clip_dim=cd)
    return _make(a)


def step_loss(model, b, dev, a):
    if a.arch != "aff": return _step(model, b, dev, a)
    a3 = argparse.Namespace(**{**vars(a), "arch": "hps3"})
    loss, info = _step(model, b, dev, a3)                                        # v3.1 손실(노드 로짓 = 혼합 logit)
    y = b["aff"].to(dev); laff = F.nll_loss(model.aff_logp, y, ignore_index=-1)
    info["aff"] = laff.item(); info["aff_acc"] = (model.aff_logp.argmax(-1) == y).float().mean().item()
    return loss + a.lam_aff * laff, info


def predict_items(model, items, dev, arch):
    return _pred(model, items, dev, "hps3" if arch == "aff" else arch)


H.build_item, H.collate, H.make_model, H.step_loss, H.predict_items = build_item, collate, make_model, step_loss, predict_items


# ------------------------------------------------------------------ LASO 공식 단일 물체 학습판(analysis/ours/v1/single/FAIR_PLAN.md)
# --single 1: 장면 = 물체 1개, 음성 없음(LASO 공식과 같음). --qset laso: 학습 질의 = LASO Question1~14 무작위(공식 AffordQ),
# 검증 = LASO val 전체 1,215개 Question0(공식 train.py와 같은 best 선택). 플래그가 없으면 아래 함수는 쓰이지 않는다(hps 그대로).
from espresso.laso_multi import LasoMulti


class SingleStream(H.SceneStream):
    def __iter__(self):
        split, setting, seed, need_points, _, _ = self.a
        w = torch.utils.data.get_worker_info(); wid = w.id if w else 0
        D = LasoMulti(H.ROOT, split, setting); C = H.Cache(split); rng = np.random.default_rng(seed * 1000 + wid)
        while True:
            s = D.sample(int(rng.integers(len(D.anno))), rng, negative=False, single=True)
            yield H.build_item(s, C, need_points)


def val_scenes_single(split="val", n=0, seed=0):
    D = LasoMulti(H.ROOT, split); rng = np.random.default_rng(seed)
    return [D.sample(i, rng, single=True) for i in range(len(D.anno))]       # 질문 = Question0(split != train)


def quick_metrics_single(S, preds):
    a = [H.sample_metrics(p, s["gt"])[0] for s, p in zip(S, preds)]
    return float(np.nanmean(a) * 100), -1.0                                    # 음성 없음: nacc 자리 -1


def use_laso1():
    H.SceneStream, H.val_scenes, H.quick_metrics = SingleStream, val_scenes_single, quick_metrics_single

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    ap.add_argument("--arch", default="aff"); ap.add_argument("--enc", default="obj"); ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--accum", type=int, default=1); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--text_lr", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--lam_map", type=float, default=1.0); ap.add_argument("--neg_frac", type=float, default=0.2); ap.add_argument("--k1", type=float, default=0.2)
    ap.add_argument("--lam_aff", type=float, default=1.0)
    ap.add_argument("--clip", default=""); ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--single", type=int, default=0); ap.add_argument("--qset", default="")   # LASO 공식 단일 물체판: --single 1 --qset laso
    a = ap.parse_args()
    if a.single or a.qset:
        assert a.single == 1 and a.qset == "laso", "LASO 단일 물체판은 --single 1 --qset laso 함께"
        use_laso1()
    else: del a.single, a.qset                                                  # 플래그 없으면 args.json이 v1과 같게
    if a.cmd == "train": H.train(a)
