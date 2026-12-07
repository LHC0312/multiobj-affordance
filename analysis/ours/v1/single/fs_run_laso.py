"""LASO Q0 58문장에 v1 few-shot 리더(fs_llm.py, r16c2, 예시 = 학습 의도 문장 588) 그대로 적용. 질의 임베딩은 같은 Qwen3-Embedding-8B 캐시(runs_pg_vm/textcache/text_test.pt).
 usage: PYTHONPATH=../.pylib fs_run_laso.py OUT.json"""
import sys, json, time, torch, numpy as np
sys.path.insert(0, "/home/super/capstone/3DV/analysis/ours/v1/fs"); sys.path.insert(0, "/home/super/capstone/3DV/analysis/ours/v1")
import common
common._Q.update(torch.load("/home/super/capstone/아포던스/runs_pg_vm/textcache/text_test.pt", weights_only=False))
import fs_llm as FS, copy


@torch.no_grad()
def score_chunk(tok, m, M, ch=3):
    """fs_llm.score와 같은 계산(접두부 1회 + 18 라벨 연속 로그우도). 공유 GPU 메모리 부족으로 라벨 후보를 ch개씩 나눠 KV를 복제한다(값은 bf16 오차 안에서 같음)."""
    end = tok.convert_tokens_to_ids("<|im_end|>")
    C = [tok(a, add_special_tokens=False)["input_ids"] + [end] for a in FS.AFFS]; T = max(map(len, C)); pad = tok.pad_token_id or end
    txt = tok.apply_chat_template(M, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    P = tok(txt, add_special_tokens=False)["input_ids"]; L = len(P)
    o = m(input_ids=torch.tensor([P], device=0), use_cache=True, logits_to_keep=1); first = o.logits[0, -1].float().log_softmax(-1); kv0 = o.past_key_values; out = []
    for j in range(0, len(C), ch):
        Cs = C[j:j + ch]; kv = copy.deepcopy(kv0); kv.batch_repeat_interleave(len(Cs))
        ids = torch.tensor([c + [pad] * (T - len(c)) for c in Cs], device=0)
        att = torch.tensor([[1] * (L + len(c)) + [0] * (T - len(c)) for c in Cs], device=0)
        lg = m(input_ids=ids, attention_mask=att, past_key_values=kv).logits.float().log_softmax(-1)
        out += [round(float(first[c[0]] + sum(lg[k, t - 1, c[t]] for t in range(1, len(c)))), 3) for k, c in enumerate(Cs)]
        del kv, lg; torch.cuda.empty_cache()
    return out, L


FS.score = score_chunk
rows = json.load(open("/home/super/capstone/3DV/analysis/ours/v1/single/laso_q0_test.json")); qs = [r["q"] for r in rows]
t0 = time.time(); tok, m = FS.load_retry(); X = common.feat(qs); pool = list(range(len(common.TR))); R = {}
for i, q in enumerate(qs):
    ex = FS.pick("r16c2", X[i], pool); lp, L = FS.score_retry(tok, m, FS.msgs(q, ex)); print(i, flush=True); R[q] = dict(logp=lp, pred=FS.AFFS[int(np.argmax(lp))], ex=ex)
json.dump(dict(cfg="r16c2", sys=FS.SYS, sec=round(time.time() - t0), res=R), open(sys.argv[1], "w"), ensure_ascii=False)
json.dump({q: v["pred"] for q, v in R.items()}, open(sys.argv[1].replace("_raw.json", ".json"), "w"), ensure_ascii=False, indent=0)
print("done sec", round(time.time() - t0))
