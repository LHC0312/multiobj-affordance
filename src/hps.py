"""다물체 affordance: 부위 나무 노드 고르기(v1) 와 같은 조건의 점별 기준선. 학습·예측 한 파일.

 --arch hps : 후보 = 물체별(혼자 인코딩) PartField Ward 나무의 노드(크기>=16점). 노드 토큰 = 노드 평균 특징
              (MaskFormer/OpenMask3D식 평균 풀링) + 장면·물체 위치 Fourier PE + 크기·깊이.
              Mask2Former식 층(문장 토큰 cross-attn -> 장면 전체 노드 self-attn -> FFN), DETR식 ∅ 토큰.
              π = 장면 전체 노드+∅ softmax(InstanceRefer식 후보 전체 경쟁), 점 지도 ŷ(x)=Σ_{i∋x} π_i (MaskFormer 의미 추론).
              손실 = CE(q, π), q ∝ IoU(노드, 정답)^γ (CompassAD TG-Softmax 표적 형태), 음성은 q=δ_∅ + 점 지도 BCE+Dice(LASO).
 --arch pp  : Espresso-3D 점별 디코더(사전학습 초기화). --enc obj 면 같은 캐시 특징(물체별), --enc scene 이면 장면 통째 인코딩.
 usage: hps.py train --arch hps|pp --enc obj|scene --setting seen|unseen --out DIR --seed S [--steps N]
"""
import os, sys, json, math, time, argparse, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from espresso.model import Espresso3D, RecapCLIPText, FourierPE, PartFieldEncoder
from espresso.laso_multi import LasoMulti, LasoMultiIntent
from espresso.metrics import sample_metrics

ROOT = os.environ.get("LASO_ROOT", "/home/super/capstone/아포던스/data/LASO/LASO_dataset")
PF = os.environ.get("PF_CKPT", "/home/super/capstone/아포던스/pretrained/partfield_objaverse.ckpt")
CACHE = os.environ.get("TREE_CACHE", "/home/super/capstone/아포던스/runs_multi/cache")
INTENT = os.environ.get("INTENT_Q", "")   # 의도 질의판 문장 파일(비면 명시판)
CLIP_EMB = None   # {shape_id: CLIP 영상 임베딩} — set_clip()로 채움
def set_clip(path):
    global CLIP_EMB
    if path and not os.path.exists(path):          # VM에서 학습한 런을 로컬에서 평가: 같은 이름의 로컬 캐시로
        path = os.path.join(CACHE, os.path.basename(path))
    if path: z = np.load(path); CLIP_EMB = {k: z[k] for k in z.files}
INIT = os.environ.get("AFF_INIT", "/home/super/capstone/아포던스/runs/pretrain_affogato/ckpt/final.pt")


# ----------------------------------------------------------------------------------------- cache
class Cache:
    def __init__(self, split):
        self.F = np.load(os.path.join(CACHE, f"feats_{split}.npy"), mmap_mode="r")
        self.perm = np.load(os.path.join(CACHE, f"perm_{split}.npy")).astype(np.int64)
        z = np.load(os.path.join(CACHE, f"nodes_{split}.npz")); self.nodes, self.off = z["nodes"].astype(np.int64), z["off"]
        self.idx = {s: i for i, s in enumerate(json.load(open(os.path.join(CACHE, f"sids_{split}.json"))))}

    def obj(self, sid, xyz_local):
        """한 물체: 순열, 노드 구간, 노드 평균 특징, 노드 중심(물체 좌표)."""
        i = self.idx[sid]; p = self.perm[i]; nd = self.nodes[self.off[i]:self.off[i + 1]]
        f = np.asarray(self.F[i], np.float32)[p]; x = xyz_local[p]
        cf = np.concatenate([np.zeros((1, f.shape[1]), np.float32), np.cumsum(f, 0)])
        cx = np.concatenate([np.zeros((1, 3), np.float32), np.cumsum(x, 0)])
        n = (nd[:, 1] - nd[:, 0])[:, None].astype(np.float32)
        return p, nd, (cf[nd[:, 1]] - cf[nd[:, 0]]) / n, (cx[nd[:, 1]] - cx[nd[:, 0]]) / n, np.asarray(self.F[i], np.float32)


def scene_norm(xyz):
    c = (xyz.max(0) + xyz.min(0)) / 2; return c, 1.0 / max(np.abs(xyz - c).max(), 1e-6)


def build_item(s, C, need_points):
    """장면 s(LasoMulti.sample 결과) -> 노드 토큰과 순열된 점 정보."""
    c, k = scene_norm(s["xyz"]); K = int(s["obj"].max()) + 1
    toks, cens, cobj, geo, st, en, perm_all, pf = [], [], [], [], [], [], [], []
    nobj, pobj, oroot, oclip = [], [], [], []
    base = 0
    for o in range(K):
        ix = np.where(s["obj"] == o)[0]; loc = s["xyz"][ix] - s["offs"][o]
        p, nd, mf, mx, raw = C.obj(s["sids"][o], loc)
        toks.append(mf); cobj.append(mx); cens.append((mx + s["offs"][o] - c) * k)
        geo.append(np.stack([np.log((nd[:, 1] - nd[:, 0]) / len(ix)), nd[:, 2] / 20.0], 1))
        st.append(nd[:, 0] + base); en.append(nd[:, 1] + base); perm_all.append(ix[p]); base += len(ix)
        nobj.append(np.full(len(nd), o)); pobj.append(np.full(len(ix), o)); oroot.append(raw.mean(0))
        oclip.append(CLIP_EMB.get(s["sids"][o], np.zeros_like(next(iter(CLIP_EMB.values())))) if CLIP_EMB is not None else np.zeros(1, np.float32))
        if need_points: pf.append(raw)
    it = dict(tok=np.concatenate(toks), cen=np.concatenate(cens), cobj=np.concatenate(cobj), geo=np.concatenate(geo).astype(np.float32),
              st=np.concatenate(st), en=np.concatenate(en), perm=np.concatenate(perm_all), gt=s["gt"], neg=s["negative"], q=s["q"],
              nobj=np.concatenate(nobj), pobj=np.concatenate(pobj), oroot=np.stack(oroot).astype(np.float32), oclip=np.stack(oclip).astype(np.float32),
              target=int(s["target"]))
    if need_points:
        it["pfeat"] = np.zeros((len(s["xyz"]), pf[0].shape[1]), np.float32)
        for o in range(K): it["pfeat"][s["obj"] == o] = pf[o]
        it["xyz"] = s["xyz"]
    return it


def collate(items):
    B = len(items); M = max(len(i["tok"]) for i in items); N = max(len(i["gt"]) for i in items)
    out = dict(tok=torch.zeros(B, M, items[0]["tok"].shape[1]), cen=torch.zeros(B, M, 3), cobj=torch.zeros(B, M, 3), geo=torch.zeros(B, M, 2),
               st=torch.full((B, M), N, dtype=torch.long), en=torch.full((B, M), N, dtype=torch.long), npad=torch.ones(B, M, dtype=torch.bool),
               perm=torch.zeros(B, N, dtype=torch.long), gt=torch.zeros(B, N), pmask=torch.zeros(B, N), neg=torch.tensor([i["neg"] for i in items]),
               q=[i["q"] for i in items])
    for b, i in enumerate(items):
        m, n = len(i["tok"]), len(i["gt"])
        out["tok"][b, :m] = torch.from_numpy(i["tok"]); out["cen"][b, :m] = torch.from_numpy(i["cen"]); out["cobj"][b, :m] = torch.from_numpy(i["cobj"])
        out["geo"][b, :m] = torch.from_numpy(i["geo"]); out["st"][b, :m] = torch.from_numpy(i["st"]); out["en"][b, :m] = torch.from_numpy(i["en"])
        out["npad"][b, :m] = False; out["perm"][b, :n] = torch.from_numpy(i["perm"]); out["gt"][b, :n] = torch.from_numpy(i["gt"]); out["pmask"][b, :n] = 1
    Kx = max(len(i["oroot"]) for i in items)
    out.update(nobj=torch.zeros(B, M, dtype=torch.long), pobj=torch.zeros(B, N, dtype=torch.long), oroot=torch.zeros(B, Kx, items[0]["oroot"].shape[1]),
               oclip=torch.zeros(B, Kx, items[0]["oclip"].shape[1]), opad=torch.ones(B, Kx, dtype=torch.bool), target=torch.tensor([i["target"] for i in items]))
    for b, i in enumerate(items):
        m, n, k = len(i["tok"]), len(i["gt"]), len(i["oroot"])
        out["nobj"][b, :m] = torch.from_numpy(i["nobj"]); out["pobj"][b, :n] = torch.from_numpy(i["pobj"])
        out["oroot"][b, :k] = torch.from_numpy(i["oroot"]); out["oclip"][b, :k] = torch.from_numpy(i["oclip"]); out["opad"][b, :k] = False
    if "pfeat" in items[0]:
        out["pfeat"] = torch.zeros(B, N, items[0]["pfeat"].shape[1]); out["xyz"] = torch.zeros(B, N, 3)
        for b, i in enumerate(items):
            n = len(i["gt"]); out["pfeat"][b, :n] = torch.from_numpy(i["pfeat"]); out["xyz"][b, :n] = torch.from_numpy(i["xyz"])
    return out


class SceneStream(torch.utils.data.IterableDataset):
    def __init__(self, split, setting, seed, need_points, neg_frac=0.2, k1=0.2):
        self.a = (split, setting, seed, need_points, neg_frac, k1)

    def __iter__(self):
        split, setting, seed, need_points, neg_frac, k1 = self.a
        w = torch.utils.data.get_worker_info(); wid = w.id if w else 0
        D = LasoMultiIntent(ROOT, split, setting, qfile=INTENT) if INTENT else LasoMulti(ROOT, split, setting)
        C = Cache(split); rng = np.random.default_rng(seed * 1000 + wid)
        while True:
            i = int(rng.integers(len(D.anno)))
            s = D.sample(i, rng, negative=bool(rng.random() < neg_frac), single=bool(rng.random() < k1))
            if s is not None: yield build_item(s, C, need_points)


# ----------------------------------------------------------------------------------------- model
class Layer(nn.Module):
    def __init__(self, d, h=8):
        super().__init__()
        self.n1, self.cross = nn.LayerNorm(d), nn.MultiheadAttention(d, h, batch_first=True)
        self.n2, self.self_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, h, batch_first=True)
        self.n3, self.ffn = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, xpad, t, tpad):
        x = x + self.cross(self.n1(x), t, t, key_padding_mask=tpad, need_weights=False)[0]
        h = self.n2(x); x = x + self.self_attn(h, h, h, key_padding_mask=xpad, need_weights=False)[0]
        return x + self.ffn(self.n3(x))


class HPS(nn.Module):
    def __init__(self, d=256, L=4, gamma=2.0):
        super().__init__()
        if os.environ.get("TEXT_CACHE"):                                  # 고정 문장 특징 캐시(part_gap: Qwen3-Embedding-8B)
            from text_cache import CachedText; self.text = CachedText(os.environ["TEXT_CACHE"])
        else:
            self.text = RecapCLIPText()
        for p in self.text.parameters(): p.requires_grad = False
        self.node_in = nn.Sequential(nn.LayerNorm(448), nn.Linear(448, d), nn.GELU(), nn.Linear(d, d))
        self.pe_s, self.pe_o, self.geo = FourierPE(d), FourierPE(d), nn.Linear(2, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d)); nn.init.normal_(self.null, std=0.02)
        self.tok_in, self.pool_in = nn.Linear(self.text.width, d), nn.Linear(self.text.embed_dim, d)
        self.layers = nn.ModuleList(Layer(d) for _ in range(L)); self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.gamma = gamma; self._tc = {}

    @torch.no_grad()
    def text_feats(self, qs, dev):
        miss = [q for q in set(qs) if q not in self._tc]
        if miss:
            pooled, tokens, pad = self.text(miss, dev)
            for j, q in enumerate(miss): self._tc[q] = (pooled[j].float(), tokens[j].float(), pad[j])
        P = torch.stack([self._tc[q][0] for q in qs])
        T = nn.utils.rnn.pad_sequence([self._tc[q][1] for q in qs], batch_first=True)                       # 길이 다른 캐시 문장(Qwen) 배치 내 패딩
        M = nn.utils.rnn.pad_sequence([self._tc[q][2] for q in qs], batch_first=True, padding_value=True)  # 패딩 위치는 가림(Recap-CLIP 77 고정이면 그대로)
        return P, T, M

    def forward(self, b, dev):
        P, T, M = self.text_feats(b["q"], dev)
        t = torch.cat([self.pool_in(P).unsqueeze(1), self.tok_in(T)], 1); tpad = torch.cat([M.new_zeros(len(M), 1), M], 1)
        x = self.node_in(b["tok"].to(dev)) + self.pe_s(b["cen"].to(dev)) + self.pe_o(b["cobj"].to(dev)) + self.geo(b["geo"].to(dev))
        B = x.shape[0]; x = torch.cat([self.null.expand(B, 1, -1), x], 1)
        xpad = torch.cat([b["npad"].new_zeros(B, 1), b["npad"]], 1).to(dev)
        for l in self.layers: x = l(x, xpad, t, tpad)
        logit = self.out(x).squeeze(-1).float().masked_fill(xpad, -1e4)
        return logit.log_softmax(-1)                                         # (B, 1+M): [∅, 노드...]

    @staticmethod
    def point_map(logp, b, dev):
        """ŷ(순열 순서) = Σ_{i∋x} π_i — 노드 구간에 차분 배열로 더한 뒤 누적합."""
        pi = logp[:, 1:].exp(); B, N = b["gt"].shape
        d = torch.zeros(B, N + 1, device=dev)
        d.scatter_add_(1, b["st"].to(dev), pi); d.scatter_add_(1, b["en"].to(dev), -pi)
        yp = d.cumsum(1)[:, :N].clamp(0, 1)
        y = torch.zeros(B, N, device=dev); y.scatter_(1, b["perm"].to(dev), yp)   # 장면 점 순서로
        return y


def node_target(b, dev, gamma):
    """q ∝ IoU(노드, 정답≥0.5)^γ, 음성은 ∅."""
    B, N = b["gt"].shape; g = (b["gt"] >= .5).float().to(dev)
    gp = torch.gather(g, 1, b["perm"].to(dev)) * b["pmask"].to(dev)
    cg = torch.cat([torch.zeros(B, 1, device=dev), gp.cumsum(1)], 1)
    st, en = b["st"].to(dev).clamp(max=N), b["en"].to(dev).clamp(max=N)
    gin = cg.gather(1, en) - cg.gather(1, st); n = (en - st).float(); G = gp.sum(1, keepdim=True)
    iou = (gin / (G + n - gin).clamp(min=1)).masked_fill(b["npad"].to(dev), 0)
    q = iou.pow(gamma); q = torch.cat([torch.zeros(B, 1, device=dev), q], 1)
    neg = (G[:, 0] == 0); q[neg] = 0; q[neg, 0] = 1
    return q / q.sum(1, keepdim=True).clamp(min=1e-9), iou


TAUS = torch.arange(0.2, 0.85, 0.05)


@torch.no_grad()
def union_target(ybar, on, b, dev, gp):
    """v3.1 노드 표적: 1[노드 안 정답 비율 >= τ*], τ*는 샘플마다 합집합 IoU(정답 >=0.5)를 최대로 하는 값(격자 0.2~0.8).
    학습 없는 점검(LASO test): 이 표적 그대로 aIoU 48.15, 최적 합집합 상한 52.40, 이전 표적(비율 noisy-OR) 18.83."""
    B, N = gp.shape; g = (gp >= .5).float(); best = torch.full((B,), -1.0, device=dev); tgt = torch.zeros_like(ybar)
    st, en = b["st"].to(dev), b["en"].to(dev)
    for tau in TAUS.tolist():
        sel = ((ybar >= tau) & on).float(); d = torch.zeros(B, N + 1, device=dev)
        d.scatter_add_(1, st.clamp(max=N), sel); d.scatter_add_(1, en.clamp(max=N), -sel)
        u = (d.cumsum(1)[:, :N] > 0.5).float() * b["pmask"].to(dev)
        iou = (u * g).sum(1) / ((u + g - u * g).sum(1)).clamp(min=1)
        upd = iou > best; best = torch.where(upd, iou, best); tgt[upd] = sel[upd]
    return tgt


def map_loss(y, gt, mask):
    eps = 1e-6; y = y.float().clamp(1e-4, 1 - 1e-4); gt = gt.float()
    bce = (-(gt * y.log() + (1 - gt) * (1 - y).log()) * mask).sum() / mask.sum()
    p, t = y * mask, gt * mask
    dp = ((p * t).sum(1) + eps) / ((p + t).sum(1) + eps); dn = (((mask - p) * (mask - t)).sum(1) + eps) / ((2 * mask - p - t).sum(1) + eps)
    return bce + (1.5 - dp - dn).mean()


class HPS3(HPS):
    """v3: 물체 선택(물체 K개 + ∅ softmax) × 물체 안 부위 합성(노드 포함 확률의 noisy-OR).
    ŷ(x) = π_{k(x)} · [1 − Π_{i∋x}(1 − s_i)].  물체 토큰 = PartField 물체 평균 + (선택) CLIP 다시점 렌더 임베딩."""
    def __init__(self, d=256, L=4, clip_dim=0, **kw):
        super().__init__(d=d, L=L)
        self.obj_in = nn.Sequential(nn.LayerNorm(448), nn.Linear(448, d), nn.GELU(), nn.Linear(d, d))
        self.clip_in = nn.Sequential(nn.LayerNorm(clip_dim), nn.Linear(clip_dim, d)) if clip_dim else None
        self.obj_tag, self.node_tag = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.obj_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)); self.node_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.node_obj = nn.Linear(d, d)   # 노드 토큰에 자기 물체 토큰을 더함(물체 소속 표시)

    def forward(self, b, dev):
        P, T, M = self.text_feats(b["q"], dev)
        t = torch.cat([self.pool_in(P).unsqueeze(1), self.tok_in(T)], 1); tpad = torch.cat([M.new_zeros(len(M), 1), M], 1)
        o = self.obj_in(b["oroot"].to(dev)) + self.obj_tag
        if self.clip_in is not None: o = o + self.clip_in(b["oclip"].to(dev))
        x = self.node_in(b["tok"].to(dev)) + self.pe_s(b["cen"].to(dev)) + self.pe_o(b["cobj"].to(dev)) + self.geo(b["geo"].to(dev)) + self.node_tag
        x = x + self.node_obj(torch.gather(o, 1, b["nobj"].to(dev).unsqueeze(-1).expand(-1, -1, o.shape[-1])))
        B, K = o.shape[:2]
        seq = torch.cat([self.null.expand(B, 1, -1), o, x], 1)
        pad = torch.cat([b["opad"].new_zeros(B, 1), b["opad"], b["npad"]], 1).to(dev)
        for l in self.layers: seq = l(seq, pad, t, tpad)
        lo = self.obj_out(seq[:, :1 + K]).squeeze(-1).float().masked_fill(pad[:, :1 + K], -1e4)
        ln = self.node_out(seq[:, 1 + K:]).squeeze(-1).float()
        return lo.log_softmax(-1), ln                                    # [∅, 물체...], 노드 로짓

    @staticmethod
    def point_map3(logp_o, ln, b, dev):
        B, N = b["gt"].shape; N1 = N + 1
        l1m = F.logsigmoid(-ln).masked_fill(b["npad"].to(dev), 0)      # log(1 - s_i)
        d = torch.zeros(B, N1, device=dev)
        d.scatter_add_(1, b["st"].to(dev), l1m); d.scatter_add_(1, b["en"].to(dev), -l1m)
        r = 1 - d.cumsum(1)[:, :N].clamp(max=0).exp()                   # noisy-OR, 순열 순서
        pk = logp_o[:, 1:].exp(); po = torch.gather(pk, 1, b["pobj"].to(dev).clamp(max=pk.shape[1] - 1))
        yp = po * r
        y = torch.zeros(B, N, device=dev); y.scatter_(1, b["perm"].to(dev), yp); return y


class PP(nn.Module):
    """Espresso-3D 점별 기준선. enc=obj: 물체별 캐시 특징, enc=scene: 장면 통째 PartField."""
    def __init__(self, enc):
        super().__init__(); self.enc = enc; self.m = Espresso3D(PF)
        if INIT.endswith(".safetensors"):
            from safetensors.torch import load_file; sd = load_file(INIT)
        else:
            sd = torch.load(INIT, map_location="cpu", weights_only=False); sd = sd.get("model", sd)
        self.m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)

    def forward(self, b, dev):
        xyz = b["xyz"].to(dev); B = xyz.shape[0]
        f = self.m.vision(xyz) if self.enc == "scene" else b["pfeat"].to(dev)
        # 패딩 점은 원점 근처에 있지만 출력에서 가린다(장면 크기가 같을 때만 정확; 배치는 K가 같도록 묶지 않으므로 키 가림 없음 — 아래 bucket으로 보장)
        lg = self.m(xyz, list(b["q"]), None, point_feat=f)          # 장면마다 문장 하나(k=1)
        return lg


# ----------------------------------------------------------------------------------------- train / predict
def bucket_iter(stream, bs, by_n):
    """점별 모델은 장면 점 수(K)가 같은 것끼리 묶어 패딩 점이 attention에 끼지 않게 한다."""
    if not by_n:
        buf = []
        for it in stream:
            buf.append(it)
            if len(buf) == bs: yield collate(buf); buf = []
    pools = {}
    for it in stream:
        k = len(it["gt"]); pools.setdefault(k, []).append(it)
        if len(pools[k]) == bs: yield collate(pools.pop(k))


def _ident(x):
    return x


def make_model(a):
    if a.arch == "hps3":
        set_clip(getattr(a, "clip", "")); cd = next(iter(CLIP_EMB.values())).shape[-1] if CLIP_EMB else 0
        return HPS3(L=a.layers, clip_dim=cd)
    return HPS(L=a.layers, gamma=a.gamma) if a.arch == "hps" else PP(a.enc)


def step_loss(model, b, dev, a):
    if a.arch == "hps":
        logp = model(b, dev); q, _ = node_target(b, dev, a.gamma)
        sel = -(q * logp).sum(1).mean(); y = HPS.point_map(logp, b, dev)
        ml = map_loss(y, b["gt"].to(dev), b["pmask"].to(dev)); return sel + a.lam_map * ml, dict(sel=sel.item(), map=ml.item())
    if a.arch == "hps3":
        lo, ln = model(b, dev); tgt = (b["target"] + 1).clamp(min=0).to(dev)        # -1(음성) -> 0(∅)
        lobj = F.nll_loss(lo, tgt)
        # 노드 표적 = 노드 안 정답 평균(CompassAD L_grp 표적), 대상 물체 노드만
        B, N = b["gt"].shape; gp = torch.gather(b["gt"].to(dev), 1, b["perm"].to(dev)) * b["pmask"].to(dev)
        cg = torch.cat([torch.zeros(B, 1, device=dev), gp.cumsum(1)], 1); st, en = b["st"].to(dev).clamp(max=N), b["en"].to(dev).clamp(max=N)
        ybar = (cg.gather(1, en) - cg.gather(1, st)) / (en - st).clamp(min=1).float()
        on = (b["nobj"].to(dev) == b["target"].to(dev)[:, None]) & ~b["npad"].to(dev)
        tnode = union_target(ybar, on, b, dev, gp)
        lnode = (F.binary_cross_entropy_with_logits(ln, tnode, reduction="none") * on).sum() / on.sum().clamp(min=1)
        y = HPS3.point_map3(lo, ln, b, dev); ml = map_loss(y, b["gt"].to(dev), b["pmask"].to(dev))
        return lobj + lnode + a.lam_map * ml, dict(obj=lobj.item(), node=lnode.item(), map=ml.item())
    lg = model(b, dev); gt = b["gt"].to(dev)
    from espresso.metrics import bce_dice_loss
    l, bce, dice = bce_dice_loss(lg, gt); return l, dict(bce=bce.item(), dice=dice.item())


@torch.no_grad()
def predict_items(model, items, dev, arch):
    model.eval(); out = []
    for it in items:
        b = collate([it])
        if arch == "hps":
            y = HPS.point_map(model(b, dev), b, dev)[0]
        elif arch == "hps3":
            y = HPS3.point_map3(*model(b, dev), b, dev)[0]
        else:
            y = model(b, dev)[0].sigmoid()
        out.append(y[:len(it["gt"])].float().cpu().numpy())
    model.train(); return out


def val_scenes(split="val", n=400, seed=0):
    D = LasoMultiIntent(ROOT, split, qfile=INTENT) if INTENT else LasoMulti(ROOT, split); rng = np.random.default_rng(seed); S = []
    for i in rng.choice(len(D.anno), n, replace=False):
        S.append(D.sample(int(i), rng))
    for i in rng.choice(len(D.anno), n // 5, replace=False):
        S.append(D.sample(int(i), rng, negative=True))
    return [s for s in S if s is not None]


def quick_metrics(S, preds):
    a = [sample_metrics(p, s["gt"])[0] for s, p in zip(S, preds) if not s["negative"]]
    n = [float(p.max() < .5) for s, p in zip(S, preds) if s["negative"]]
    return float(np.nanmean(a) * 100), float(np.mean(n) * 100)


def train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device("cuda"); os.makedirs(a.out + "/ckpt", exist_ok=True)
    json.dump(vars(a), open(a.out + "/args.json", "w"), indent=1)
    model = make_model(a).to(dev)
    params = [p for n, p in model.named_parameters() if p.requires_grad and ".vision." not in n and not n.startswith("m.vision") and ".text." not in n and not n.startswith("text.")]
    txt = [p for n, p in model.named_parameters() if p.requires_grad and (".text." in n or n.startswith("text."))]
    groups = [dict(params=params, lr=a.lr)] + ([dict(params=txt, lr=a.text_lr)] if txt and a.text_lr > 0 else [])
    if a.text_lr == 0:
        for p in txt: p.requires_grad = False
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    sched = lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    step = 0; best = -1
    if os.path.exists(a.out + "/ckpt/last.pt"):
        ck = torch.load(a.out + "/ckpt/last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False); opt.load_state_dict(ck["opt"]); step = ck["step"]; best = ck.get("best", -1)
        print("resume", step, flush=True)
    need_points = a.arch == "pp"
    dl = torch.utils.data.DataLoader(SceneStream(os.environ.get("TRAIN_SPLIT", "train"), a.setting, a.seed + step, need_points, a.neg_frac, a.k1), batch_size=None, collate_fn=_ident, num_workers=a.workers, prefetch_factor=4)
    VS = val_scenes(); VC = Cache("val"); VI = [build_item(s, VC, need_points) for s in VS]
    log = open(a.out + "/train_log.jsonl", "a"); t0 = time.time(); model.train()
    micro = 0                                   # gradient accumulation: 실효 배치 = bs, 한 번에 bs/accum씩
    for b in bucket_iter(iter(dl), a.bs // a.accum, need_points):
        if micro == 0:
            for g, base in zip(opt.param_groups, [a.lr, a.text_lr]): g["lr"] = base * sched(step)
            opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, info = step_loss(model, b, dev, a)
        (loss / a.accum).backward(); micro += 1
        if micro < a.accum: continue
        micro = 0; torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if step % 50 == 0:
            log.write(json.dumps(dict(step=step, loss=loss.item(), **info, sec=time.time() - t0)) + "\n"); log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            aiou, nacc = quick_metrics(VS, predict_items(model, VI, dev, a.arch))
            rec = dict(step=step, val_aiou=aiou, val_nacc=nacc, sec=time.time() - t0); print(rec, flush=True)
            open(a.out + "/val_log.jsonl", "a").write(json.dumps(rec) + "\n")
            sd = {k: v for k, v in model.state_dict().items() if ".vision." not in k and not k.startswith("m.vision") and not k.startswith("text.") and ".text." not in k} if a.text_lr == 0 else \
                 {k: v for k, v in model.state_dict().items() if ".vision." not in k and not k.startswith("m.vision")}
            if aiou > best:
                best = aiou; torch.save(dict(model=sd, step=step, val=rec), a.out + "/ckpt/best.pt")
            torch.save(dict(model=sd, opt=opt.state_dict(), step=step, best=best), a.out + "/ckpt/last.pt.tmp"); os.replace(a.out + "/ckpt/last.pt.tmp", a.out + "/ckpt/last.pt")
        if step >= a.steps: break
    json.dump(dict(done=True, step=step, best_val_aiou=best, min=(time.time() - t0) / 60), open(a.out + "/status.json", "w"))


def load_for_eval(ckpt):
    a = argparse.Namespace(**json.load(open(os.path.join(os.path.dirname(os.path.dirname(ckpt)), "args.json"))))
    dev = torch.device(os.environ.get("DEV", "cuda")); m = make_model(a).to(dev)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]; m.load_state_dict(sd, strict=False); m.eval(); return m, a, dev


def predict(S, ckpt, split="test"):
    """eval_multi.py에서 부름. S = test 장면(LasoMulti.sample 형식)."""
    m, a, dev = load_for_eval(ckpt); C = Cache(split)
    return predict_items(m, (build_item(s, C, a.arch == "pp") for s in S), dev, a.arch)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    ap.add_argument("--arch", default="hps"); ap.add_argument("--enc", default="obj"); ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--accum", type=int, default=1); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--text_lr", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--lam_map", type=float, default=1.0); ap.add_argument("--neg_frac", type=float, default=0.2); ap.add_argument("--k1", type=float, default=0.2)
    ap.add_argument("--clip", default=""); ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "train": train(a)


@torch.no_grad()
def predict_combo(S, ck_sel, ck_part, split="test", oracle_obj=False):
    """두 단계 비교(학습 없음): 물체 선택 π는 v3.1(ck_sel)에서, 고른 물체 안의 부위는 점별 모델(ck_part)의 σ(logit)로.
    ŷ(x) = π_{k(x)} · p_point(x).  oracle_obj=True면 π = 정답 물체 원-핫(음성은 0) — 부위 단계만의 품질 비교용.
    같은 함수로 v3.1 자신의 부위(r)에도 oracle π를 씌운 값을 함께 돌려준다."""
    msel, asel, dev = load_for_eval(ck_sel); mpart, apart, _ = load_for_eval(ck_part); C = Cache(split)
    out_combo, out_self = [], []
    for s in S:
        it = build_item(s, C, True); b = collate([it])
        lo, ln = msel(b, dev); pi = lo[0].exp()                                   # [∅, 물체...]
        if oracle_obj:
            pi = torch.zeros_like(pi); pi[0 if s["negative"] else s["target"] + 1] = 1
            lo = pi.clamp(min=1e-9).log()[None]
        N = len(s["gt"]); pobj = b["pobj"][0, :N].to(dev)
        pp = mpart(b, dev)[0, :N].sigmoid()                                       # 점별 모델 지도(장면 점 순서)
        po = torch.zeros(N, device=dev); obj = torch.from_numpy(s["obj"]).to(dev)
        y_combo = pi[1:][obj] * pp
        y_self = HPS3.point_map3(lo, ln, b, dev)[0][:N]
        out_combo.append(y_combo.float().cpu().numpy()); out_self.append(y_self.float().cpu().numpy())
    return out_combo, out_self
