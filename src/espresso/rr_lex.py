"""RQ5 real-affordance role sentences (Affogato GT, two-object phrasing).

Each verb entry is (phrase, subject_role): the role the sentence subject plays when the verb is used as
"... the part of the X that would {phrase} the Y" (X = subject) or "... that the Y would {phrase}" (X = object).
Role A = source / agent side (spout, key bit, loop, blade, base), role B = goal / receiver side (opening, keyhole,
hook, the thing cut, top surface). TRAIN verbs are used in training; HELD verbs never appear in training and
measure transfer to unseen phrasing. Every action has one verb with subject A and one converse verb with subject B.
"""
import random

VERBS = {
    "pour":    {"train": [("pour liquid into", "A"), ("receive liquid from", "B")],
                "held":  [("empty its contents into", "A"), ("catch liquid from", "B")]},
    "insert":  {"train": [("go into", "A"), ("take in", "B")],
                "held":  [("plug into", "A"), ("accept", "B")]},
    "hang":    {"train": [("hang on", "A"), ("hold up", "B")],
                "held":  [("dangle from", "A"), ("suspend", "B")]},
    "cut":     {"train": [("cut", "A"), ("get cut by", "B")],
                "held":  [("slice", "A"), ("get sliced by", "B")]},
    "support": {"train": [("rest on", "A"), ("support", "B")],
                "held":  [("stand on", "A"), ("carry", "B")]},
    "attach":  {"train": [("attach to", "A"), ("anchor", "B")],
                "held":  [("be mounted on", "A"), ("hold in place", "B")]},
    "stack":   {"train": [("be stacked on", "A"), ("sit under", "B")],
                "held":  [("go on top of", "A"), ("lie beneath", "B")]},
    "contain": {"train": [("be put inside", "A"), ("contain", "B")],
                "held":  [("fit inside", "A"), ("enclose", "B")]},
    "cover":   {"train": [("cover", "A"), ("get covered by", "B")],
                "held":  [("close", "A"), ("get closed by", "B")]},
    "strike":  {"train": [("hit", "A"), ("get hit by", "B")],
                "held":  [("strike", "A"), ("get struck by", "B")]},
    "write":   {"train": [("write on", "A"), ("get written on by", "B")],
                "held":  [("draw on", "A"), ("receive marks from", "B")]},
    "scoop":   {"train": [("scoop out of", "A"), ("get scooped out by", "B")],
                "held":  [("dig into", "A"), ("give its contents to", "B")]},
}
# extra TRAIN-only paraphrases (--rr_wide): more verb variety per action; never overlaps the HELD verbs used in evaluation
VERBS_X = {
    "pour":    [("pour water into", "A"), ("transfer liquid to", "A"), ("be filled from", "B"), ("take liquid from", "B")],
    "insert":  [("fit into", "A"), ("slide into", "A"), ("receive", "B"), ("let in", "B")],
    "hang":    [("be hung on", "A"), ("hook onto", "A"), ("take the weight of", "B"), ("have hanging from it", "B")],
    "cut":     [("chop", "A"), ("cut into", "A"), ("be chopped by", "B"), ("get cut into by", "B")],
    "support": [("sit on", "A"), ("lean on", "A"), ("bear", "B"), ("prop up", "B")],
    "attach":  [("connect to", "A"), ("fasten to", "A"), ("secure", "B"), ("grip", "B")],
    "stack":   [("be piled on", "A"), ("rest on top of", "A"), ("be under", "B"), ("sit below", "B")],
    "contain": [("be placed in", "A"), ("go inside", "A"), ("store", "B"), ("house", "B")],
    "cover":   [("cap", "A"), ("seal", "A"), ("be capped by", "B"), ("get sealed by", "B")],
    "strike":  [("bang", "A"), ("knock", "A"), ("be banged by", "B"), ("get knocked by", "B")],
    "write":   [("mark", "A"), ("write onto", "A"), ("be marked by", "B"), ("take ink from", "B")],
    "scoop":   [("ladle out of", "A"), ("spoon out of", "A"), ("be emptied by", "B"), ("get ladled by", "B")],
}
OTHER = {"A": "B", "B": "A"}


def sentence(X, Y, verb, role):
    """X plays `role` in the event described by `verb` = (phrase, subject_role) with partner Y."""
    phrase, subj = verb
    if subj == role:
        return f"Point to the part of the {X} that would {phrase} the {Y}."
    return f"Point to the part of the {X} that the {Y} would {phrase}."


def pick(action, group, rng=random):
    return VERBS[action][group][rng.randrange(len(VERBS[action][group]))]


def clean_name(c):
    return c.lower().strip()


# ---------------------------------------------------------------- training events
import os
import numpy as np
import torch
from torch.utils.data import Dataset


def load_roles(path):
    rows = []
    for l in open(path):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 5:
            rows.append((p[0], int(p[1]), clean_name(p[2]), p[3], p[4]))
    return rows


class RoleEvents(Dataset):
    """One item = one two-object event of an action: X plays role r (its Affogato query GT), partner Y plays the
    other role (Y's own query GT). For each of X and Y three sentences (all with TRAIN verbs):
      u      : correct role                       -> labeled
      u_swap : same verb, roles swapped           -> labeled only if the object also has the other role's query
      u_ctrl : a different action's sentence      -> never labeled (control for the exclusivity term)
    Objects are loaded alone (no scene)."""

    def __init__(self, root, roles_path, n_points=8192, seed=0, wide=False):
        self.root, self.n, self.wide = root, n_points, wide
        self.rows = [r for r in load_roles(roles_path) if r[3] in VERBS and r[2]]
        self.pool, self.has = {}, {}
        for i, (oid, qi, c, a, ro) in enumerate(self.rows):
            self.pool.setdefault((a, ro), []).append(i)
            self.has.setdefault((oid, a), {})[ro] = qi
        self.acts = sorted({a for a, _ in self.pool if (a, "A") in self.pool and (a, "B") in self.pool})
        self.rows = [r for r in self.rows if r[3] in self.acts]
        # balanced sampling weights: 1/sqrt(count) per (action, role)
        cnt = {}
        for r in self.rows:
            cnt[(r[3], r[4])] = cnt.get((r[3], r[4]), 0) + 1
        self.weights = torch.tensor([1.0 / np.sqrt(cnt[(r[3], r[4])]) for r in self.rows], dtype=torch.double)
        self._reindex()

    def _reindex(self):
        self.pool = {}
        for i, r in enumerate(self.rows):
            self.pool.setdefault((r[3], r[4]), []).append(i)

    def __len__(self):
        return len(self.rows)

    def _obj(self, oid, rng):
        a = np.load(os.path.join(self.root, oid, "xyzc.npy")).astype(np.float32)
        sel = rng.choice(len(a), self.n, replace=False) if self.n < len(a) else np.arange(len(a))
        a = a[sel]
        xyz = a[:, :3] * rng.uniform(0.9, 1.1, size=(1, 3)).astype(np.float32)
        return xyz, np.clip(a[:, 3:8].T, 0, 1)

    def __getitem__(self, i):
        rng = np.random.default_rng()
        oid, qi, cx, act, ro = self.rows[i]
        cand = self.pool[(act, OTHER[ro])]
        j = cand[int(rng.integers(len(cand)))]
        for _ in range(10):
            if self.rows[j][2] != cx and self.rows[j][2] not in cx and cx not in self.rows[j][2]:
                break
            j = cand[int(rng.integers(len(cand)))]
        oy, qy, cy, _, ry = self.rows[j]
        vs = VERBS[act]["train"] + (VERBS_X[act] if self.wide else [])
        v = vs[int(rng.integers(len(vs)))]
        ca = [a_ for a_ in self.acts if a_ != act]
        out = []
        for (o, q, me, other, r) in ((oid, qi, cx, cy, ro), (oy, qy, cy, cx, ry)):
            xyz, hm = self._obj(o, rng)
            r2 = OTHER[r]; q2 = self.has.get((o, act), {}).get(r2)
            a_c = ca[int(rng.integers(len(ca)))]; v_c = VERBS[a_c]["train"][int(rng.integers(2))]
            texts = [sentence(me, other, v, r), sentence(me, other, v, r2), sentence(me, other, v_c, ["A", "B"][int(rng.integers(2))])]
            H = np.zeros((3, len(xyz)), np.float32); H[0] = hm[q]
            lab = [1.0, 0.0, 0.0]
            if q2 is not None:
                H[1] = hm[q2]; lab[1] = 1.0
            out.append(dict(xyz=torch.from_numpy(xyz), hm=torch.from_numpy(H), own=torch.from_numpy(hm[q].copy()),
                            texts=texts, lab=torch.tensor(lab), meta=(o, act, r)))
        return out


def collate_events(batch):
    objs = [o for ev in batch for o in ev]
    return dict(xyz=torch.stack([o["xyz"] for o in objs]), hm=torch.cat([o["hm"] for o in objs]),
                own=torch.stack([o["own"] for o in objs]), texts=[t for o in objs for t in o["texts"]],
                lab=torch.cat([o["lab"] for o in objs]), meta=[o["meta"] for o in objs])
