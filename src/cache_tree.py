"""LASO 물체별 PartField 특징(물체 혼자 인코딩)과 Ward 부위 나무 캐시.
 나무: 특징(L2 정규화) Ward 계층 군집, scipy leaves_list 순서(perm)로 점을 늘어놓으면 모든 노드가 연속 구간 [s, e).
 저장(split마다): feats_<split>.npy (S, 2048, 448) fp16 memmap, perm_<split>.npy (S, 2048) int16,
       nodes_<split>.npz: 노드 구간(start, end, depth), 물체별 오프셋 — 크기 >= MIN 인 노드만.
 usage: cache_tree.py OUT_DIR [splits...]"""
import os, sys, json, pickle, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from espresso.model import PartFieldEncoder
from espresso.data import pc_normalize
from scipy.cluster.hierarchy import linkage, leaves_list

ROOT = os.environ.get("LASO_ROOT", "/home/super/capstone/아포던스/data/LASO/LASO_dataset")
PF = os.environ.get("PF_CKPT", "/home/super/capstone/아포던스/pretrained/partfield_objaverse.ckpt")
MIN = int(os.environ.get("NODE_MIN", 16))


def tree(F):
    Z = linkage(F.astype(np.float64), "ward"); n = len(F)
    perm = leaves_list(Z); pos = np.empty(n, int); pos[perm] = np.arange(n)
    # 노드 구간: 잎 i -> [pos[i], pos[i]+1); 내부 노드 = 두 자식 구간의 합(연속)
    st = np.zeros(2 * n - 1, int); en = np.zeros(2 * n - 1, int); dp = np.zeros(2 * n - 1, int)
    st[:n] = pos; en[:n] = pos + 1
    for i, (a, b, _, _) in enumerate(Z):
        a, b = int(a), int(b); st[n + i] = min(st[a], st[b]); en[n + i] = max(en[a], en[b])
    for i in range(len(Z) - 1, -1, -1):          # 깊이: 뿌리 0
        for c in Z[i, :2].astype(int): dp[c] = dp[n + i] + 1
    keep = np.where(en - st >= MIN)[0]
    return perm.astype(np.int16), np.stack([st[keep], en[keep], dp[keep]], 1).astype(np.int16)


def main():
    out = sys.argv[1]; splits = sys.argv[2:] or ["train", "val", "test"]; os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda"); pf = PartFieldEncoder(PF).to(dev).eval()
    for sp in splits:
        objs = pickle.load(open(os.path.join(ROOT, f"objects_{sp}.pkl"), "rb")); sids = sorted(objs)
        F = np.lib.format.open_memmap(os.path.join(out, f"feats_{sp}.npy"), "w+", np.float16, (len(sids), 2048, 448))
        normed = []
        BS = int(os.environ.get("PF_BS", 32))
        for i in range(0, len(sids), BS):
            X = np.stack([pc_normalize(np.asarray(objs[s], np.float32)) for s in sids[i:i + BS]]).astype(np.float32)
            with torch.no_grad():
                f = pf(torch.from_numpy(X).to(dev))
            F[i:i + len(X)] = f.cpu().numpy().astype(np.float16)
            normed += list(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        F.flush(); print(sp, "feats", len(sids), flush=True)
        with Pool(min(16, os.cpu_count())) as p:
            res = p.map(tree, normed, chunksize=8)
        perm = np.stack([r[0] for r in res]); off = np.cumsum([0] + [len(r[1]) for r in res])
        np.save(os.path.join(out, f"perm_{sp}.npy"), perm)
        np.savez(os.path.join(out, f"nodes_{sp}.npz"), nodes=np.concatenate([r[1] for r in res]), off=off)
        json.dump(sids, open(os.path.join(out, f"sids_{sp}.json"), "w"))
        print(sp, "nodes/obj", round(float(np.diff(off).mean()), 1), flush=True)


if __name__ == "__main__":
    main()
