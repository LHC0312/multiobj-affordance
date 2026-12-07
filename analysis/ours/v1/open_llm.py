"""Ours v1 LLM 리더 기반 모듈: Qwen3-8B(공식 가중치, NF4 4비트, 생각 모드 끔) 로딩, 시스템 프롬프트 p5(SYS: 18 라벨 한 줄 정의),
 제약 디코딩(18 라벨 로그우도). 정답·물체 범주는 주지 않는다. few-shot 리더 fs/fs_llm.py가 이 모듈을 import한다.
 아래 tune/run은 예시 없는(zero-shot) 실행용이다.
 usage:
   open_llm.py tune  N OUT.json      학습 문장(intent_queries_final split=train) N개로 프롬프트 확인(다듬기는 이것만 보고 한다)
   open_llm.py run   OUT.json        시험 v2 492 + val(옛 시험) 문장 = sentences_v2_for_qwen.json 672개 → {문장: affordance}
 실행: PYTHONPATH=ours/v1/.pylib  (bitsandbytes, accelerate)"""
import os, sys, json, re, time, random
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

sys.path.insert(0, "/home/super/capstone/아포던스/src")
MODEL = "Qwen/Qwen3-8B"
AFFS = ['contain', 'cut', 'display', 'grasp', 'lay', 'lift', 'listen', 'move', 'open', 'pour', 'press', 'pull', 'push', 'sit', 'stab',
        'support', 'wear', 'wrap_grasp']                                  # = hps_aff.AFFS (아래 assert)
DEFS = {
    "contain": "put, store, keep, heat or wash things inside its interior",
    "cut": "cut, slice or snip something with a sharp edge or blade",
    "display": "look at or watch information, images or video shown on it",
    "grasp": "hold it in the hand by a handle, stem, finger loops or other narrow part, including where to place the fingers on a tool",
    "lay": "lie down or sleep stretched out on it",
    "lift": "lift or heave the whole thing up to carry it",
    "listen": "hear sound through it, with it placed in or on the ear",
    "move": "move it to another place, e.g. by rolling, sliding, turning or dragging it",
    "open": "operate it to get access or let something out: open a door, lid, cap, zipper, clasp, drawstring or hatch (by pulling, pressing or turning), or turn a tap so water runs",
    "pour": "tilt it so that the liquid or contents held in it flow out of its opening (holding, heating or chilling something in it is contain)",
    "press": "press keys or buttons on it to type or give input",
    "pull": "pull it so that the whole thing swings or slides toward oneself",
    "push": "push it with the hand or body so that it swings or moves away from oneself",
    "sit": "sit on it",
    "stab": "pierce, spear or poke into something with a sharp point",
    "support": "place, set down or spread things on top of its surface, or lean on it",
    "wear": "wear it on the body, e.g. on the head to cover or protect it",
    "wrap_grasp": "wrap the hand, palm, fist or arms around its round or cylindrical main body to hold or carry it",
}
SYS = ("You classify what a person wants to do with an object. Given a sentence, choose the single affordance label for the "
       "interaction with the object that the sentence describes or asks about.\n\nLabels:\n"
       + "\n".join(f"- {a}: {DEFS[a]}" for a in AFFS)
       + "\n\nAnswer with exactly one label from the list, written exactly as shown, and nothing else.")


def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=q, device_map={"": 0}, dtype=torch.bfloat16)
    m.eval(); print("gpu mem GB", torch.cuda.memory_allocated() / 1e9, flush=True); return tok, m


def parse(t):
    t = t.strip().lower().strip(" .`'\"*")
    if t in AFFS: return t
    t2 = t.replace("-", "_").replace(" ", "_")
    if t2 in AFFS: return t2
    hits = [a for a in sorted(AFFS, key=len, reverse=True) if re.search(rf"\b{a}\b", t2)]
    return hits[0] if hits else None


@torch.no_grad()
def classify(tok, m, qs):
    """제약 디코딩(constrained decoding): 18 라벨 문자열(+<|im_end|>) 각각의 조건부 로그우도 합을 재고 최댓값을 고른다(탐욕 생성과 같되 출력이 항상 라벨)."""
    out = {}; end = tok.convert_tokens_to_ids("<|im_end|>")
    C = [tok(a, add_special_tokens=False)["input_ids"] + [end] for a in AFFS]; T = max(map(len, C)); pad = tok.pad_token_id or end
    for i, q in enumerate(qs):
        txt = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": f"Sentence: {q}\nLabel:"}],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=False)
        P = tok(txt, add_special_tokens=False)["input_ids"]; L = len(P)
        o = m(input_ids=torch.tensor([P], device=0), use_cache=True); first = o.logits[0, -1].float().log_softmax(-1)   # 접두부 1회
        kv = o.past_key_values; kv.batch_repeat_interleave(len(C))                                                     # 18 후보가 접두부 캐시 공유
        ids = torch.tensor([c + [pad] * (T - len(c)) for c in C], device=0)
        att = torch.tensor([[1] * (L + len(c)) + [0] * (T - len(c)) for c in C], device=0)
        lg = m(input_ids=ids, attention_mask=att, past_key_values=kv).logits.float().log_softmax(-1)   # 위치 t → 후보 토큰 t+1 예측
        sc = [float(first[c[0]] + sum(lg[k, t - 1, c[t]] for t in range(1, len(c)))) for k, c in enumerate(C)]
        j = int(np.argmax(sc)); out[q] = dict(raw=AFFS[j], aff=AFFS[j], logp={a: round(v, 3) for a, v in zip(AFFS, sc)})
        if i % 50 == 0: print(i, len(qs), flush=True)
    return out


if __name__ == "__main__":
    import hps_aff
    assert AFFS == hps_aff.AFFS
    cmd, *a = sys.argv[1:]; t0 = time.time(); tok, m = load()
    if cmd == "tune":
        n, dst = int(a[0]), a[1]
        Q = json.load(open("/home/super/capstone/3DV/analysis/multiobj/intent_queries_final.json"))
        tr = [(e["q"], k.split("|")[1]) for k, v in Q.items() for e in v if e["split"] == "train" and e.get("keep", True)]
        random.Random(0).shuffle(tr); tr = tr[:n]
        r = classify(tok, m, [q for q, _ in tr])
        acc = sum(r[q]["aff"] == y for q, y in tr) / len(tr)
        json.dump(dict(acc=acc, n=len(tr), sys=SYS, rows=[dict(q=q, y=y, **r[q]) for q, y in tr]), open(dst, "w"), indent=1, ensure_ascii=False)
        print("train acc", acc, [(q, y, r[q]["raw"]) for q, y in tr if r[q]["aff"] != y])
    else:
        dst = a[0]; qs = json.load(open("/home/super/capstone/3DV/analysis/eval_fix/sentences_v2_for_qwen.json"))
        r = classify(tok, m, qs)
        bad = [q for q in qs if r[q]["aff"] is None]
        json.dump({q: r[q]["aff"] for q in qs}, open(dst, "w"), indent=0, ensure_ascii=False)
        json.dump(dict(model=MODEL, quant="bnb nf4 double-quant, bf16 compute", thinking=False, decoding="constrained: argmax over 18 labels of sum log p(label tokens + <|im_end|>)",
                       sys=SYS, unparsed=bad, logp={q: r[q]["logp"] for q in qs}, sec=time.time() - t0),
                  open(dst.replace(".json", "_raw.json"), "w"), indent=0, ensure_ascii=False)
        print("unparsed", len(bad), "sec", time.time() - t0)
