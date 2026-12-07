"""v1 few-shot 오픈 LLM 리더: Qwen3-8B NF4, 생각 모드 끔, 제약 디코딩(open_llm.py와 같은 계산), 시스템 프롬프트 = p5(SYS) 그대로.
 예시는 학습 문장(학습 조합 588)에서만 뽑는다. 예시는 user/assistant 대화 턴으로 넣고, 가까운 예시를 질의 바로 앞에 둔다.
 설정: zs(영샷 p5) | rK(검색 k개) | rKcM(검색 k개, 조합당 최대 M) | fxN(라벨마다 중심에 가까운 N개 고정)
 usage: fs_llm.py cv CFG1,CFG2,.. OUT.json     학습-검증(조합 단위 5겹): 검증 겹 문장의 예시는 나머지 겹에서만
        fs_llm.py run CFG OUT.json              sentences_v2_for_qwen.json 672, 예시 풀 = 학습 588 전체"""
import os, sys, json, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, "/home/super/capstone/3DV/analysis/ours/v1/fs"); sys.path.insert(0, "/home/super/capstone/3DV/analysis/ours/v1")
import re, numpy as np, torch
from common import TR, XTR, NF, feat, macro
import open_llm as OL
AFFS, SYS = OL.AFFS, OL.SYS


def pick(cfg, qx, pool):
    """qx: 질의 임베딩, pool: TR 인덱스 목록 → 예시 [(q, aff)] (먼 것 → 가까운 것 순)."""
    if cfg == "zs": return []
    if cfg.startswith("fx"):
        n = int(cfg[2:]); ex = []
        for a in AFFS:
            ids = [i for i in pool if TR[i]["aff"] == a]
            if not ids: continue
            c = XTR[ids].mean(0); o = np.argsort(-(XTR[ids] @ c))[:n]; ex += [(TR[ids[j]]["q"], a) for j in o]
        return ex
    m = re.fullmatch(r"r(\d+)(?:c(\d+))?", cfg); k = int(m[1]); cap = int(m[2]) if m[2] else 10 ** 9
    s = XTR[pool] @ qx; ex, cnt = [], {}
    for j in np.argsort(-s):
        r = TR[pool[j]]
        if cnt.get(r["pair"], 0) >= cap: continue
        cnt[r["pair"]] = cnt.get(r["pair"], 0) + 1; ex.append((r["q"], r["aff"]))
        if len(ex) == k: break
    return ex[::-1]


def msgs(q, ex):
    M = [{"role": "system", "content": SYS}]
    for eq, ea in ex: M += [{"role": "user", "content": f"Sentence: {eq}\nLabel:"}, {"role": "assistant", "content": ea}]
    return M + [{"role": "user", "content": f"Sentence: {q}\nLabel:"}]


@torch.no_grad()
def score(tok, m, M):
    end = tok.convert_tokens_to_ids("<|im_end|>")
    C = [tok(a, add_special_tokens=False)["input_ids"] + [end] for a in AFFS]; T = max(map(len, C)); pad = tok.pad_token_id or end
    txt = tok.apply_chat_template(M, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    P = tok(txt, add_special_tokens=False)["input_ids"]; L = len(P)
    o = m(input_ids=torch.tensor([P], device=0), use_cache=True); first = o.logits[0, -1].float().log_softmax(-1)
    kv = o.past_key_values; kv.batch_repeat_interleave(len(C))
    ids = torch.tensor([c + [pad] * (T - len(c)) for c in C], device=0)
    att = torch.tensor([[1] * (L + len(c)) + [0] * (T - len(c)) for c in C], device=0)
    lg = m(input_ids=ids, attention_mask=att, past_key_values=kv).logits.float().log_softmax(-1)
    return [round(float(first[c[0]] + sum(lg[k, t - 1, c[t]] for t in range(1, len(c)))), 3) for k, c in enumerate(C)], L


def score_retry(tok, m, M):
    for t in range(20):
        try: return score(tok, m, M)
        except torch.OutOfMemoryError:
            print("OOM, wait 60s", flush=True); torch.cuda.empty_cache(); time.sleep(60)
    raise RuntimeError("OOM x20")


def load_retry():
    for t in range(20):
        try: return OL.load()
        except torch.OutOfMemoryError:
            print("OOM at load, wait 60s", flush=True); torch.cuda.empty_cache(); time.sleep(60)
    raise RuntimeError("OOM x20")


if __name__ == "__main__":
    cmd, cfgs, dst = sys.argv[1:4]; t0 = time.time(); tok, m = load_retry(); out = dict(cmd=cmd, sys=SYS, res={})
    if cmd == "cv":
        for cfg in cfgs.split(","):
            R = {}; t1 = time.time(); Ls = []
            for f in range(NF):
                pool = [i for i, r in enumerate(TR) if r["fold"] != f]
                for i, r in enumerate(TR):
                    if r["fold"] != f: continue
                    ex = pick(cfg, XTR[i], pool); lp, L = score_retry(tok, m, msgs(r["q"], ex)); Ls.append(L)
                    R[r["q"]] = dict(logp=lp, pred=AFFS[int(np.argmax(lp))], nex=len(ex))
            elig = [r for r in TR if r["aff"] in {x["aff"] for x in TR if x["fold"] != r["fold"]}]
            acc = dict(all=macro(TR, {q: v["pred"] for q, v in R.items()}), elig=macro(elig, {q: v["pred"] for q, v in R.items()}),
                       n_elig=len(elig), sec=round(time.time() - t1), mean_prompt_tok=round(float(np.mean(Ls))))
            out["res"][cfg] = dict(acc=acc, rows=R); print(cfg, acc, flush=True)
            json.dump(out, open(dst, "w"), ensure_ascii=False)
    else:
        qs = json.load(open("/home/super/capstone/3DV/analysis/eval_fix/sentences_v2_for_qwen.json")); X = feat(qs); pool = list(range(len(TR)))
        R = {}
        for i, q in enumerate(qs):
            ex = pick(cfgs, X[i], pool); lp, L = score_retry(tok, m, msgs(q, ex)); R[q] = dict(logp=lp, pred=AFFS[int(np.argmax(lp))], ex=ex)
            if i % 50 == 0: print(i, len(qs), flush=True)
        out["res"][cfgs] = R; out["sec"] = time.time() - t0; json.dump(out, open(dst, "w"), ensure_ascii=False)
    print("done sec", round(time.time() - t0), flush=True)
    del m; torch.cuda.empty_cache()
