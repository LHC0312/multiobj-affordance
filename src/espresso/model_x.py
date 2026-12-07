import os
"""Experimental Espresso-3D variants (2026-10-23 autonomous run). Base model untouched.

EspressoX adds, behind flags:
  fc_dim > 0   : functional-correspondence head g(f) -> z (unit norm) and a zero-initialised branch
                 v = point_in(f) + W_z z, so the pretrained behaviour is unchanged at init (A3).
  null_kv      : a learnable null key/value appended to every object's key set, so the cross-attention
                 softmax is no longer forced onto the object's own points (C4).
  notarget     : object-level applicability head c = sigmoid(w^T [mean(v); t] + b); final probability
                 is c * sigmoid(logit) (C4).
  fuse2d       : multi-view 2D point features f2d (B, N, f2d_dim; espresso/feat2d.py) enter the decoder (RQ4):
                 "add"  v = point_in(f) + W f2d                 (zero-init W, keys and point embeddings)
                 "gate" v = point_in(f) + sigmoid(G[v; f2d]) * W f2d
                 "p"    p = normalize(p_out(v) + W_p f2d)       (scoring embedding only; keys unchanged)
  roles        : RQ5 semantic-role slots: 2 learned role queries (0 = Theme, 1 = Location) attend to the text tokens;
                 their outputs are appended to the decoder's query sequence and their attention over tokens is
                 exposed in extra["role_attn"] (supervised by the template role labels in train_x.py).
  rel          : RQ5 reciprocal relation vector. "lang": r(u) = MLP(pooled text), language only (zero-init output);
                 "free": r = one learned vector (same offset for every sentence, control). The decoder query becomes
                 t = normalize(q_out(q0) + sign * r / 2) with sign = +1 for the noun the sentence asks about and -1 for
                 its partner, so one sentence scores both participants with opposite offsets.
  mixed        : hierarchical (mixed-effects) query: a population query t_fix = h(pooled text) shared by every
                 object (fixed effect per sentence) is exposed in extra["t_fix"]; the decoder query t is the
                 instance-level estimate, shrunk toward t_fix by a training loss (train_x.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Espresso3D, PartFieldEncoder


def cb_log_norm(lam):
    """log C(lambda) of the continuous Bernoulli on [0,1] (Loaiza-Ganem & Cunningham 2019): C = 2 atanh(1-2l) / (1-2l)"""
    lam = lam.clamp(1e-6, 1 - 1e-6); x = 1 - 2 * lam
    safe = torch.where(x.abs() < 1e-3, torch.full_like(x, 1e-3), x)
    exact = torch.log(2 * torch.atanh(safe) / safe)
    return torch.where(x.abs() < 1e-3, torch.log(torch.tensor(2.0, device=x.device)) + x * x / 3, exact)


def cb_mean(lam):
    """E[h] under the continuous Bernoulli: l/(2l-1) + 1/(2 atanh(1-2l)); 1/2 + (l-1/2)/3 near l = 1/2"""
    lam = lam.clamp(1e-6, 1 - 1e-6); x = 1 - 2 * lam
    safe = torch.where(x.abs() < 1e-3, torch.full_like(x, 1e-3), x)
    exact = lam / (2 * lam - 1 + (x.abs() < 1e-3).float()) + 1 / (2 * torch.atanh(safe))
    return torch.where(x.abs() < 1e-3, 0.5 + (lam - 0.5) / 3, exact)


def pca_frames(xyz):
    """Frame of Puny et al. (ICLR 2022) restricted to SE(3): the object in the 4 poses given by its centroid and principal axes
    with the sign choices of det +1. (B, N, 3) -> (B, 4, N, 3); the set of 4 poses does not change when xyz is moved rigidly."""
    with torch.autocast("cuda", enabled=False):
        x = xyz.float() - xyz.float().mean(1, keepdim=True)
        V = torch.linalg.eigh(x.transpose(1, 2) @ x)[1]
        V = torch.cat([V[..., :2], V[..., 2:] * torch.det(V)[..., None, None]], -1)
        sg = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=x.dtype, device=x.device)
        return (x @ V).unsqueeze(1) * sg[None, :, None]


class EspressoX(Espresso3D):
    def __init__(self, partfield_ckpt=None, fc_dim=0, null_kv=False, notarget=False, fc_text=False, mixed=False, fuse2d=None, f2d_dim=32, roles=False, roles_v=1, rel="none", hyp=0, hyp_init=0.05, hyp_selx=False, hyp_td=False, hyp_bneck=False, hyp_selmatch=False, rolefac=False, frame=False, **kw):
        super().__init__(partfield_ckpt, **kw)
        self.frame = frame   # frame averaging at inference: mean logit over the 4 PCA poses (training samples one pose, train_x.py)
        dim = self.kv_norm.normalized_shape[0]
        self.fc_dim, self.use_null, self.use_nt = fc_dim, null_kv, notarget
        if fc_dim:
            self.fc_head = nn.Sequential(nn.LayerNorm(PartFieldEncoder.out_dim), nn.Linear(PartFieldEncoder.out_dim, 512),
                                         nn.GELU(), nn.Linear(512, fc_dim))
            self.fc_in = nn.Linear(fc_dim, dim)
            nn.init.zeros_(self.fc_in.weight); nn.init.zeros_(self.fc_in.bias)
        self.use_fct = bool(fc_dim and fc_text)
        if self.use_fct:  # text-only query in z space (shape-independent by construction)
            self.fc_tq = nn.Linear(self.text.embed_dim, fc_dim)
            self.fc_w = nn.Parameter(torch.tensor(0.1))
        if null_kv:
            self.null_k = nn.Parameter(torch.zeros(1, 1, dim))
        self.use_mixed = mixed
        if mixed:
            self.fix_head = nn.Sequential(nn.LayerNorm(self.text.embed_dim), nn.Linear(self.text.embed_dim, dim), nn.GELU(),
                                          nn.Linear(dim, dim))
        self.fuse2d = fuse2d or None
        if self.fuse2d in ("add", "gate"):
            self.f2d_in = nn.Linear(f2d_dim, dim); nn.init.zeros_(self.f2d_in.weight); nn.init.zeros_(self.f2d_in.bias)
            if self.fuse2d == "gate":
                self.f2d_gate = nn.Linear(dim + f2d_dim, dim)
        if self.fuse2d == "p":
            self.f2d_p = nn.Linear(f2d_dim, dim); nn.init.zeros_(self.f2d_p.weight); nn.init.zeros_(self.f2d_p.bias)
        self.use_roles = roles
        if roles:
            tw = self.text.width
            self.role_q = nn.Parameter(torch.randn(2, dim) * 0.02); self.role_kv = nn.Linear(tw, dim)
            self.role_att = nn.MultiheadAttention(dim, 4, batch_first=True); self.role_out = nn.Linear(dim, dim)
            self.roles_v = roles_v
            if roles_v >= 2:  # contextualise the projected tokens before the slots attend (as in the text probe)
                self.role_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, batch_first=True), 1)
        # latent reciprocal hypotheses: K relation axes learned from data, each read from both sides (+/-);
        # hypothesis (k, s): t = norm(q + s/2 r_k). The sentence chooses with pi(k, s | u); no role labels.
        self.hyp = hyp
        if hyp:
            # orthogonal axes of norm hyp_init: hypotheses start out different from each other (breaks the symmetry that
            # otherwise leaves pi(z|u) unable to tell them apart)
            q_, _ = torch.linalg.qr(torch.randn(dim, hyp))
            self.hyp_axes = nn.Parameter(q_.T.contiguous() * hyp_init)
            # selx: the choice of relation and side reads the object too, pi(k, s | u, X) -- from the sentence summary and
            # the text query after it has read this object's points (NRI: edge types inferred from both ends' own features)
            self.hyp_selx, self.hyp_td, self.hyp_bneck = hyp_selx, hyp_td, hyp_bneck
            sel_in = self.text.embed_dim + (dim if hyp_selx else 0)
            self.hyp_sel = nn.Sequential(nn.LayerNorm(sel_in), nn.Linear(sel_in, dim), nn.GELU(), nn.Linear(dim, 2 * hyp))
            if hyp_td:
                # td: each relation acts on the point embeddings through a point-dependent rank-1 map (TransD:
                # h_perp = (h_p . h) r_p + h), p^(k) = norm(p + (p . u_k) v_k); v_k = 0 at init (identity)
                self.hyp_tu = nn.Parameter(torch.randn(hyp, dim) * dim ** -0.5); self.hyp_tv = nn.Parameter(torch.zeros(hyp, dim))
            self.hyp_selmatch = hyp_selmatch
            if hyp_selmatch:
                # selmatch: pi(z | u, X) scores each hypothesis by matching the sentence query against that hypothesis'
                # object-conditioned query (as mask embeddings are matched to text in MaskFormer-style open-vocabulary
                # segmentation), so the choice can see what each hypothesis covers on this object
                self.hyp_sm_t = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim)); self.hyp_sm_h = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
                self.hyp_sm_scale = nn.Parameter(torch.tensor(2.3)); self.hyp_sm_bias = nn.Parameter(torch.zeros(2 * hyp))
            if hyp_bneck:
                # bneck: the per-hypothesis maps never see the sentence -- hypothesis tokens m_k +/- r_k/2 read only the
                # object's points through the query decoder, so everything the sentence says must pass through pi(z | u, X)
                # (Marcheggiani & Titov 2016: a decoder with the sentence lets the relation variable collapse)
                self.hyp_mid = nn.Parameter(torch.randn(hyp, dim) * 0.02)
            # outlier component of the likelihood: prior weight eps and a constant continuous-Bernoulli rate rho (both learned)
            self.hyp_eps_logit = nn.Parameter(torch.tensor(-3.0)); self.hyp_rho_logit = nn.Parameter(torch.tensor(-3.0))
        # rolefac: query = t(bag of words) + s * r(bag of words) / 2. The interaction t and its relation axis r come from the
        # sentence read as a SET of non-contextual token embeddings (decoder tokens carry no position), so two sentences that
        # differ only in who does what to whom give the same t and r; the only way their maps can differ is the role scalar
        # s in (-1, 1), read from the contextual (order-aware) token states. Role labels are never given.
        self.rolefac = rolefac
        if rolefac:
            tw = self.text.width
            self.rf_pool = nn.Linear(tw, dim); self.rf_tok = nn.Linear(tw, dim)
            self.rf_rel = nn.Sequential(nn.LayerNorm(tw), nn.Linear(tw, dim), nn.GELU(), nn.Linear(dim, dim))
            self.rf_role = nn.Sequential(nn.LayerNorm(tw), nn.Linear(tw, dim), nn.GELU(), nn.Linear(dim, 1))
            nn.init.normal_(self.rf_rel[-1].weight, std=0.02); nn.init.zeros_(self.rf_rel[-1].bias)
        self.rel = rel or "none"
        if self.rel == "lang":
            self.rel_head = nn.Sequential(nn.LayerNorm(self.text.embed_dim), nn.Linear(self.text.embed_dim, dim), nn.GELU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.rel_head[-1].weight); nn.init.zeros_(self.rel_head[-1].bias)
        elif self.rel == "free":
            self.rel_vec = nn.Parameter(torch.zeros(dim))
        if notarget:
            self.nt_head = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
            nn.init.zeros_(self.nt_head[-1].weight); nn.init.constant_(self.nt_head[-1].bias, 4.0)  # c ~ 0.98 at init

    def fc_embed(self, point_feat):
        return F.normalize(self.fc_head(point_feat.float()), dim=-1)

    def forward(self, xyz, texts, obj_index=None, point_feat=None, return_extra=False, f2d=None, sign=None):
        if self.frame and not self.training:
            self.frame = False
            try:
                out = [self(xf, texts, obj_index, return_extra=True, f2d=f2d, sign=sign) for xf in pca_frames(xyz).unbind(1)]
            finally:
                self.frame = True
            logits = torch.stack([o[0].float() for o in out]).mean(0)
            if not return_extra:
                return logits
            extra = dict(out[0][1]); extra["t"] = F.normalize(torch.stack([o[1]["t"].float() for o in out]).mean(0), dim=-1)
            extra["p"] = F.normalize(torch.stack([o[1]["p"].float() for o in out]).mean(0), dim=-1)
            return logits, extra
        if point_feat is None:
            point_feat = self.vision(xyz)
        n_obj = xyz.shape[0]
        k = len(texts) // n_obj
        pooled, tokens, pad = self.text(texts, xyz.device)
        extra = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = self.point_in(point_feat)
            if self.fc_dim:
                z = self.fc_embed(point_feat)
                extra["z"] = z
                v = v + self.fc_in(z)
            if self.fuse2d in ("add", "gate") and f2d is not None:
                f2 = f2d.to(v.dtype); a2 = self.f2d_in(f2)
                if self.fuse2d == "gate":
                    a2 = a2 * torch.sigmoid(self.f2d_gate(torch.cat([v, f2], -1)))
                v = v + a2
            key = self.kv_norm(v + self.pos(PartFieldEncoder.normalize(xyz)))
            if self.use_null:
                key = torch.cat([key, self.null_k.expand(n_obj, 1, -1).to(key.dtype)], 1)
            if getattr(self, "rolefac", False):
                st = self.text.last_static.to(v.dtype); keep = (~pad).unsqueeze(-1).to(st.dtype)
                bag = (st * keep).sum(1) / keep.sum(1).clamp_min(1)                                    # order-free sentence
                ctx = (tokens.float() * keep.float()).sum(1) / keep.float().sum(1).clamp_min(1)        # order-aware mean
                q = torch.cat([self.rf_pool(bag).unsqueeze(1), self.rf_tok(st)], 1)
                rf_s = torch.tanh(self.rf_role(ctx.float()))                                           # (P, 1) role
                if os.environ.get("ROLE_FLIP") == "1": rf_s = -rf_s
                rf_r = self.rf_rel(bag.float())                                                        # (P, D) relation axis
                extra["role_s"] = rf_s
            else:
                q = torch.cat([self.pool_in(pooled).unsqueeze(1), self.tok_in(tokens)], 1)
            q_pad = torch.cat([pad.new_zeros(pad.shape[0], 1), pad], 1)
            if self.use_roles:
                kv = self.role_kv(tokens)
                if getattr(self, "roles_v", 1) >= 2:
                    kv = self.role_enc(kv, src_key_padding_mask=pad)
                r, w = self.role_att(self.role_q.to(kv.dtype).expand(len(kv), -1, -1), kv, kv, key_padding_mask=pad, need_weights=True)
                extra["role_attn"] = w                                     # (P, 2, L)
                q = torch.cat([q, self.role_out(r)], 1); q_pad = torch.cat([q_pad, pad.new_zeros(pad.shape[0], 2)], 1)
            for layer in self.layers:
                q = layer(q, q_pad, key, key, k)
            tq = self.q_out(q[:, 0])
            if getattr(self, "rolefac", False):
                tq = tq.float() + 0.5 * rf_s * rf_r
            if self.rel != "none":
                r = self.rel_head(pooled.float()) if self.rel == "lang" else self.rel_vec.expand(len(tq), -1)
                sg = torch.ones(len(tq), device=tq.device) if sign is None else sign.to(tq.device).float()
                tq = tq.float() + 0.5 * sg[:, None] * r.float()
                extra["r"] = r
            t = F.normalize(tq, dim=-1).view(n_obj, k, -1)
            p = self.p_out(v)
            if self.fuse2d == "p" and f2d is not None:
                p = p + self.f2d_p(f2d.to(p.dtype))
            p = F.normalize(p, dim=-1)
            if return_extra:
                extra["t"], extra["p"] = t, p
                extra["u"] = pooled
                if self.use_mixed:
                    extra["t_fix"] = F.normalize(self.fix_head(pooled.float()), dim=-1).view(n_obj, k, -1)
            logits = torch.einsum("ond,okd->okn", p, t).reshape(n_obj * k, -1)
            logits = logits.float() * self.logit_scale.exp() + self.logit_bias
            if self.hyp:
                K2 = 2 * self.hyp
                sg = torch.tensor([1.0, -1.0], device=tq.device)
                if getattr(self, "hyp_bneck", False):
                    e = self.hyp_mid.float()[:, None] + 0.5 * sg[None, :, None] * self.hyp_axes.float()[:, None]      # (K,2,D)
                    hq = e.reshape(1, K2, -1).expand(n_obj, -1, -1).to(key.dtype)
                    hpad = torch.zeros(n_obj, K2, dtype=torch.bool, device=hq.device)
                    for layer in self.layers:
                        hq = layer(hq, hpad, key, key, 1)
                    hq_out = self.q_out(hq).float()                                                                  # (O,2K,D)
                    th = F.normalize(hq_out, dim=-1)[:, None].expand(n_obj, k, K2, -1)                            # (O,k,2K,D)
                else:
                    th = tq.float()[:, None, None] + 0.5 * sg[None, None, :, None] * self.hyp_axes.float()[None, :, None, :]   # (P,K,2,D)
                    th = F.normalize(th.reshape(len(tq), K2, -1), dim=-1).view(n_obj, k, K2, -1)
                lh = torch.einsum("ond,okhd->okhn", p.float(), th)                                                # (O,k,2K,N)
                if getattr(self, "hyp_td", False):
                    pf_ = p.float(); a_ = pf_ @ self.hyp_tu.float().T; pv = pf_ @ self.hyp_tv.float().T             # (O,N,K)
                    nrm = (1 + 2 * a_ * pv + a_ ** 2 * (self.hyp_tv.float() ** 2).sum(-1)).clamp_min(1e-6).sqrt()  # |p + a v|
                    vt = torch.einsum("okhd,hd->okh", th, self.hyp_tv.float().repeat_interleave(2, 0))             # (O,k,2K)
                    a2, n2 = a_.repeat_interleave(2, -1).permute(0, 2, 1), nrm.repeat_interleave(2, -1).permute(0, 2, 1)  # (O,2K,N)
                    lh = (lh + a2[:, None] * vt[..., None]) / n2[:, None]
                lh = lh.reshape(n_obj * k, K2, -1) * self.logit_scale.exp() + self.logit_bias                       # (P,2K,N)
                sel_in = torch.cat([pooled.float(), tq.float()], -1) if getattr(self, "hyp_selx", False) else pooled.float()
                if getattr(self, "hyp_selmatch", False):
                    hsrc = hq_out if getattr(self, "hyp_bneck", False) else th.reshape(n_obj, k * K2, -1)[:, :K2]
                    a_t = F.normalize(self.hyp_sm_t(tq.float()), dim=-1).view(n_obj, k, -1)
                    a_h = F.normalize(self.hyp_sm_h(hsrc.float()), dim=-1)                                           # (O,2K,D)
                    sc = torch.einsum("okd,ohd->okh", a_t, a_h).reshape(n_obj * k, K2)
                    pi = (sc * self.hyp_sm_scale.exp() + self.hyp_sm_bias).softmax(-1)
                else:
                    pi = self.hyp_sel(sel_in).softmax(-1)                                                          # (P,2K)
                hmap = lh.sigmoid() if os.environ.get("HYP_PRED") == "lambda" else cb_mean(lh.sigmoid())
                prob = (pi[:, :, None] * hmap).sum(1).clamp(1e-6, 1 - 1e-6)   # posterior predictive E[h_i] (or lambda mixture)
                logits = torch.log(prob) - torch.log1p(-prob)    # returned as one map, so eval code is unchanged
                extra["hyp_logits"], extra["hyp_pi"] = lh, pi
            if self.use_fct:
                tz = F.normalize(self.fc_tq(pooled.float()), dim=-1).view(n_obj, k, -1)
                zl = torch.einsum("ond,okd->okn", z.float(), tz).reshape(n_obj * k, -1)
                extra["z_logit"] = zl
                logits = logits + self.fc_w * 10.0 * zl
            if self.use_nt:
                extra["raw_logits"] = logits
                vm = v.float().mean(1)                                   # (O, D)
                tt = t.float().reshape(n_obj * k, -1)
                c_logit = self.nt_head(torch.cat([vm.repeat_interleave(k, 0), tt], -1)).squeeze(-1)
                extra["c_logit"] = c_logit
                # final probability = sigmoid(c) * sigmoid(logit)  ->  log-space combination as a logit
                logp = F.logsigmoid(c_logit)[:, None] + F.logsigmoid(logits)
                log1mp = torch.log1p(-torch.exp(logp).clamp(max=1 - 1e-6))
                logits = logp - log1mp
        return (logits, extra) if return_extra else logits


def build_x(partfield_ckpt, args_like):
    g = lambda n, d: getattr(args_like, n, d) if not isinstance(args_like, dict) else args_like.get(n, d)
    return EspressoX(partfield_ckpt, fc_dim=g("fc_dim", 0), null_kv=g("null_kv", False), notarget=g("notarget", False))
