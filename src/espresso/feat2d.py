"""Multi-view 2D features for a point cloud WITHOUT meshes (RQ4): the point cloud itself is splat-rendered (z-buffer,
Lambert grey shading from kNN normals) from 8 views (elev 30 at az 0/90/180/270, elev -15 at az 45/135/225/315),
DINOv2-base patch features at 336 px are back-projected to visible points (z-buffer test) and averaged over views,
then reduced to `dim` dims with a fixed PCA basis. Validated on the 111-object diagnostic (cross-instance prototype AUC
0.737 vs 0.730 for mesh renders, 3DV/analysis/diag2d_pcrender.py).
Everything runs on GPU; ~40 ms per 16k-point object on a G4."""
import numpy as np
import torch
import torch.nn.functional as F

VIEWS = [(30, a) for a in range(0, 360, 90)] + [(-15, a) for a in range(45, 360, 90)]


def _look_at(eye):
    f = -eye / np.linalg.norm(eye); up = np.array([0, 1., 0]); r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1., 0, 0])
    r /= np.linalg.norm(r); u = np.cross(r, f); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, eye
    return M


class PC2D:
    def __init__(self, device="cuda", res=336, pca=None, max_r=8):
        from transformers import AutoModel
        self.dev = torch.device(device); self.S = res; self.yfov = np.deg2rad(40); self.fpx = (res / 2) / np.tan(self.yfov / 2)
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").to(self.dev).eval().half()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1).half()
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1).half()
        off = [(dx, dy) for dx in range(-max_r, max_r + 1) for dy in range(-max_r, max_r + 1)]
        self.off = torch.tensor(off, device=self.dev); self.ofr = (self.off.float() ** 2).sum(1).sqrt(); self.max_r = max_r
        self.pca = None
        if pca is not None:
            z = np.load(pca); self.pca = (torch.from_numpy(z["mu"]).float().to(self.dev), torch.from_numpy(z["W"]).float().to(self.dev))

    @torch.no_grad()
    def geometry(self, P):
        """P (N,3) torch on device -> unit normals (N,3), local spacing (N,)"""
        N = len(P); nb = torch.empty(N, 16, dtype=torch.long, device=self.dev); dd = torch.empty(N, 16, device=self.dev)
        for i in range(0, N, 4096):
            d = torch.cdist(P[i:i + 4096], P); v, j = d.topk(16, largest=False); nb[i:i + 4096], dd[i:i + 4096] = j, v
        Q = P[nb] - P[nb].mean(1, keepdim=True); C = Q.transpose(1, 2) @ Q
        nrm = torch.linalg.eigh(C)[1][:, :, 0]
        return nrm, dd[:, 1:4].mean(1)

    @torch.no_grad()
    def render(self, P, nrm, sp, pose):
        S = self.S; Vm = torch.from_numpy(np.linalg.inv(pose)).float().to(self.dev); pc = P @ Vm[:3, :3].T + Vm[:3, 3]; z = -pc[:, 2]
        u = pc[:, 0] / z * self.fpx + S / 2; v = -pc[:, 1] / z * self.fpx + S / 2
        rad = (1.1 * sp * self.fpx / z).clamp(1.0, float(self.max_r))
        keep = self.ofr[None, :] <= rad[:, None]
        pu = (u[:, None] + self.off[None, :, 0]).round().long(); pv = (v[:, None] + self.off[None, :, 1]).round().long()
        ok = keep & (pu >= 0) & (pu < S) & (pv >= 0) & (pv < S)
        pix = (pv * S + pu)[ok]; pid = torch.arange(len(P), device=self.dev)[:, None].expand_as(ok)[ok]
        key = (z[pid] * 1e6).long() * (1 << 20) + pid
        big = torch.iinfo(torch.long).max; buf = torch.full((S * S,), big, device=self.dev, dtype=torch.long); buf.scatter_reduce_(0, pix, key, "amin")
        hit = buf < big; idx = buf % (1 << 20); zbuf = torch.full((S * S,), float("inf"), device=self.dev); zbuf[hit] = z[idx[hit]]
        view = torch.from_numpy(pose[:3, 2]).float().to(self.dev); light = view + torch.tensor([0.3, 0.6, 0.0], device=self.dev); light = light / light.norm()
        dn = (z - z.min()) / (z.max() - z.min() + 1e-9); g = (0.62 + 0.36 * (nrm @ light).abs() - 0.10 * dn).clamp(0, 1)
        img = torch.ones(S * S, device=self.dev); img[hit] = g[idx[hit]]
        return img.view(S, S), zbuf.view(S, S), u, v, z

    @torch.no_grad()
    def __call__(self, xyz, sub=None):
        """xyz (N,3) numpy/torch (any scale); sub: indices whose features are returned (default all).
        -> (len(sub), D) float32 numpy, D = 768 or PCA dim; invisible points get zeros."""
        P = torch.as_tensor(np.asarray(xyz, dtype=np.float32), device=self.dev)
        lo, hi = P.min(0).values, P.max(0).values; P = (P - (lo + hi) / 2) / (hi - lo).norm()
        nrm, sp = self.geometry(P); sub = torch.arange(len(P), device=self.dev) if sub is None else torch.as_tensor(sub, device=self.dev)
        dist = P.norm(dim=1).max().item() / np.sin(self.yfov / 2) * 1.15; S = self.S
        imgs, proj = [], []
        for el, az in VIEWS:
            e, a = np.deg2rad(el), np.deg2rad(az); pose = _look_at(dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]))
            img, zb, u, v, z = self.render(P, nrm, sp, pose)
            uu, vv, zz = u[sub], v[sub], z[sub]; ui, vi = uu.round().long().clamp(0, S - 1), vv.round().long().clamp(0, S - 1)
            vis = (zz <= zb[vi, ui] + 2.5 * sp[sub]) & (uu >= 0) & (uu < S) & (vv >= 0) & (vv < S)
            imgs.append(img); proj.append((uu, vv, vis))
        x = torch.stack(imgs)[:, None].expand(-1, 3, -1, -1).half(); x = (x - self.mean) / self.std
        h = self.dino(pixel_values=x).last_hidden_state[:, 1:]; g = S // 14
        fm = h.reshape(len(VIEWS), g, g, -1).permute(0, 3, 1, 2).float()
        acc = torch.zeros(len(sub), fm.shape[1], device=self.dev); cnt = torch.zeros(len(sub), device=self.dev)
        for k, (uu, vv, vis) in enumerate(proj):
            if vis.sum() == 0:
                continue
            grid = torch.stack([uu / S * 2 - 1, vv / S * 2 - 1], 1)[vis].view(1, 1, -1, 2)
            smp = F.grid_sample(fm[k:k + 1], grid, align_corners=False)[0, :, 0].T; i = torch.where(vis)[0]
            acc[i] += F.normalize(smp, dim=-1); cnt[i] += 1
        f = acc / cnt.clamp(min=1)[:, None]
        if self.pca is not None:
            f = (f - self.pca[0]) @ self.pca[1]; f = F.normalize(f, dim=-1) * (cnt > 0).float()[:, None]
        return f.cpu().numpy()


def nn_map(xyz, sub):
    """index (into sub) of the nearest sub-point for every point -> uint16 (N,)"""
    P = torch.as_tensor(np.asarray(xyz, dtype=np.float32)); Q = P[torch.as_tensor(sub)]
    out = torch.empty(len(P), dtype=torch.long)
    for i in range(0, len(P), 4096):
        out[i:i + 4096] = torch.cdist(P[i:i + 4096], Q).argmin(1)
    return out.numpy().astype(np.uint16)
