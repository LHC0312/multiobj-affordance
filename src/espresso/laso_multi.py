"""LASO-Multi: CompassAD(arXiv 2604.02060 §3.2) 합성 절차를 LASO 사람 정답에 적용한 다물체 장면.

CompassAD 원문 절차: 기존 단일 물체 affordance 정답 상속, 물체별 정규화, 무작위 공간 배치, 슬롯 순서 치환,
기능 경쟁 물체(같은 affordance를 가진 다른 범주) + 방해 물체 0~2개(장면당 물체 2~4개), 답 없는 음성 질의(정답 0).
LASO 질문은 물체 이름을 포함하므로(예: "this bag") 이 판은 '명시 질의' 판이다. 음성 = 질의가 가리키는 범주가 장면에 없음.

장면 = 물체 목록 [(shape_id, offset(3,))], 정답 = 대상 물체 점에 LASO mask, 나머지 0. 물체당 LASO 2048점 전부.
"""
import os, pickle, numpy as np, pandas as pd
from .data import pc_normalize, laso_is_heldout

GAP = (0.3, 1.0)          # 물체 경계구(반지름 1) 사이 간격 (지름 비율이 아니라 절대값, 반지름 1 기준)


class LasoMulti:
    def __init__(self, root, split, setting="seen"):
        self.split = split
        anno = pickle.load(open(os.path.join(root, f"anno_{split}.pkl"), "rb"))
        if setting == "unseen" and split == "train":
            anno = [a for a in anno if not laso_is_heldout(a["class"], a["affordance"])]
        self.anno = anno
        self.objects = pickle.load(open(os.path.join(root, f"objects_{split}.pkl"), "rb"))
        self.pts = {}
        self.cls_of = {str(a["shape_id"]): a["class"] for a in anno}
        self.by_aff = {}                               # affordance -> [anno index]
        for i, a in enumerate(anno):
            self.by_aff.setdefault(a["affordance"], []).append(i)
        self.shapes = sorted(self.cls_of)
        df = pd.read_csv(os.path.join(root, "Affordance-Question.csv"))
        self.questions = {(r["Object"], r["Affordance"]): r for _, r in df.iterrows()}

    def points(self, sid):
        if sid not in self.pts:
            self.pts[sid] = pc_normalize(np.asarray(self.objects[sid], np.float32)).astype(np.float32)
        return self.pts[sid]

    def question(self, cls, aff, rng):
        if self.split != "train":
            return self.questions[(cls, aff)]["Question0"]
        return self.questions[(cls, aff)][f"Question{rng.integers(1, 15)}"]

    def layout(self, n, rng):
        """반지름 1 경계구 n개를 xz 평면에 겹치지 않게 놓는다(간격 GAP)."""
        pos = []
        for _ in range(n):
            for _ in range(1000):
                p = rng.uniform(-2.5 * n, 2.5 * n, 2)
                g = rng.uniform(*GAP)
                if all(np.linalg.norm(p - q) >= 2 + g for q in pos):
                    pos.append(p); break
            else:
                raise RuntimeError("layout")
        c = np.mean(pos, 0)
        return [np.array([p[0] - c[0], 0.0, p[1] - c[1]], np.float32) for p in pos]

    def sample(self, i, rng, negative=False, single=False):
        """anno i를 대상으로 한 장면 하나. negative=True면 대상 물체를 빼고 같은 질의를 쓴다(정답 0).
        single=True면 물체 1개(양성: 대상만, 음성: 다른 범주 하나) — 단일 물체 LASO와 같은 조건."""
        a = self.anno[i]; tsid, tcls, aff = str(a["shape_id"]), a["class"], a["affordance"]
        K = 1 if single else int(rng.integers(2, 5))
        if single and negative: K = 2                    # 대상 빼면 1개 남음
        comp = [j for j in self.by_aff[aff] if self.anno[j]["class"] != tcls]
        others = []
        if comp and K >= 2:
            others.append(str(self.anno[comp[rng.integers(len(comp))]]["shape_id"]))
        while len(others) < K - 1:
            s = self.shapes[rng.integers(len(self.shapes))]
            if self.cls_of[s] != tcls and s not in others:
                others.append(s)
        sids = ([] if negative else [tsid]) + others
        if negative and len(sids) < 2:
            s = self.shapes[rng.integers(len(self.shapes))]
            while self.cls_of[s] == tcls or s in sids: s = self.shapes[rng.integers(len(self.shapes))]
            sids.append(s)
        rng.shuffle(sids)                                # 슬롯 순서 치환
        offs = self.layout(len(sids), rng)
        X, Y, O = [], [], []
        for k, (s, o) in enumerate(zip(sids, offs)):
            P = self.points(s); X.append(P + o); O.append(np.full(len(P), k))
            Y.append(np.asarray(a["mask"], np.float32) if (s == tsid and not negative) else np.zeros(len(P), np.float32))
        return dict(xyz=np.concatenate(X), gt=np.concatenate(Y), obj=np.concatenate(O), sids=sids, offs=np.stack(offs),
                    q=self.question(tcls, aff, rng), cls=tcls, aff=aff, negative=negative,
                    heldout=bool(laso_is_heldout(tcls, aff)), target=-1 if negative else sids.index(tsid))


def build_test(root, split="test", neg_frac=0.2, seed=0):
    """고정 평가 장면: anno마다 양성 1개 + 무작위 anno의 neg_frac 비율만큼 음성."""
    D = LasoMulti(root, split); rng = np.random.default_rng(seed); out = []
    for i in range(len(D.anno)):
        s = D.sample(i, rng); s["anno"] = i; out.append(s)
    for i in rng.choice(len(D.anno), int(neg_frac * len(D.anno)), replace=False):
        s = D.sample(int(i), rng, negative=True); s["anno"] = int(i); out.append(s)
    return D, out


class LasoMultiIntent(LasoMulti):
    """의도 질의판(METHOD_v3 5.1). 질의 = 물체 이름 없는 의도 문장, 각 문장의 만족 범주 집합 S(q)(생성+독립 검증의 합집합).
    양성: 대상 + (같은 affordance이지만 S(q) 밖인 범주 = 기능 경쟁) + S(q) 밖 방해 물체. 대상 유일.
    음성: 장면의 어떤 물체도 S(q)에 없음(정답 0). 문장 split: train 15 / test 5(다른 상황)."""
    def __init__(self, root, split, setting="seen", qfile=None, sat_key="union_satisfiers"):
        super().__init__(root, split, setting)
        import json
        Qs = json.load(open(qfile)); self.iq = {}
        qsplit = "train" if split == "train" else "test"
        for key, lst in Qs.items():
            if key.startswith("_"): continue
            c, a = key.split("|")
            keep = [e for e in lst if e["split"] == qsplit and e.get("keep", True)]
            self.iq[(c, a)] = [(e["q"], set(e.get(sat_key) or e["satisfiers"])) for e in keep]
        self.by_cls = {}
        for s, c in self.cls_of.items(): self.by_cls.setdefault(c, []).append(s)
        self.aff_classes = {}
        for a in self.anno: self.aff_classes.setdefault(a["affordance"], set()).add(a["class"])

    def sample(self, i, rng, negative=False, single=False):
        a = self.anno[i]; tsid, tcls, aff = str(a["shape_id"]), a["class"], a["affordance"]
        cand = self.iq.get((tcls, aff), [])
        if not cand: return None
        q, sat = cand[rng.integers(len(cand))]
        K = 1 if single else int(rng.integers(2, 5))
        if single and negative: K = 2
        okc = [c for c in self.by_cls if c not in sat]                        # 장면에 넣어도 되는 범주
        comp = [c for c in self.aff_classes.get(aff, ()) if c not in sat]     # 같은 affordance, 의도 불만족
        others = []
        if comp and K >= 2:
            c = comp[rng.integers(len(comp))]; others.append(self.by_cls[c][rng.integers(len(self.by_cls[c]))])
        while len(others) < K - 1:
            c = okc[rng.integers(len(okc))]; s = self.by_cls[c][rng.integers(len(self.by_cls[c]))]
            if s not in others: others.append(s)
        sids = ([] if negative else [tsid]) + others
        while negative and not single and len(sids) < 2:                     # 음성도 물체 2개 이상(CompassAD 2~4)
            c = okc[rng.integers(len(okc))]; s = self.by_cls[c][rng.integers(len(self.by_cls[c]))]
            if s not in sids: sids.append(s)
        rng.shuffle(sids); offs = self.layout(len(sids), rng)
        X, Y, O = [], [], []
        for k, (s, o) in enumerate(zip(sids, offs)):
            P = self.points(s); X.append(P + o); O.append(np.full(len(P), k))
            Y.append(np.asarray(a["mask"], np.float32) if (s == tsid and not negative) else np.zeros(len(P), np.float32))
        return dict(xyz=np.concatenate(X), gt=np.concatenate(Y), obj=np.concatenate(O), sids=sids, offs=np.stack(offs),
                    q=q, cls=tcls, aff=aff, negative=negative, heldout=bool(laso_is_heldout(tcls, aff)),
                    target=-1 if negative else sids.index(tsid))


def build_test_intent(root, qfile, split="test", neg_frac=0.2, seed=0):
    D = LasoMultiIntent(root, split, qfile=qfile); rng = np.random.default_rng(seed); out = []
    for i in range(len(D.anno)):
        s = D.sample(i, rng)
        if s is not None: s["anno"] = i; out.append(s)
    for i in rng.choice(len(D.anno), int(neg_frac * len(D.anno)), replace=False):
        s = D.sample(int(i), rng, negative=True)
        if s is not None: s["anno"] = int(i); out.append(s)
    return D, out
