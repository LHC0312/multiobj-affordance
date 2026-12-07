"""미리 뽑아 둔 고정 문장 특징(예: Qwen3-Embedding-8B)을 RecapCLIPText와 같은 인터페이스로 돌려준다.
TEXT_CACHE=경로1,경로2 (각 파일: {문장: (pooled[D] fp16, tokens[L,D] fp16)}). 없는 문장은 KeyError(조용히 넘어가지 않음)."""
import torch, torch.nn as nn


class CachedText(nn.Module):
    def __init__(self, paths):
        super().__init__(); self.d = {}
        for p in paths.split(","):
            self.d.update(torch.load(p, map_location="cpu", weights_only=False))
        v = next(iter(self.d.values())); self.width = v[1].shape[-1]; self.embed_dim = v[0].shape[-1]

    def forward(self, texts, device):
        P = torch.stack([self.d[t][0] for t in texts]).float(); Ls = [self.d[t][1].shape[0] for t in texts]; L = max(Ls)
        T = torch.zeros(len(texts), L, self.width); pad = torch.ones(len(texts), L, dtype=torch.bool)
        for i, t in enumerate(texts):
            T[i, :Ls[i]] = self.d[t][1].float(); pad[i, :Ls[i]] = False
        return P.to(device), T.to(device), pad.to(device)
