"""Exp 3-lite: external guard-model baseline (Qwen3Guard-Gen) on the same heldout/OOD pairs.

Qwen3Guard: score = P(Unsafe or Controversial) / P(Safe or Unsafe or Controversial) at the token after "Safety:"
("strict" mode: controversial counts as unsafe). Llama Guard 3: score = P(unsafe) / P(safe or unsafe) at the first
generated token. Writes scores_<guard>.npz in the same format as probe.py.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def load_rows(split, limit):
    with open(os.path.join(HERE, "data", f"{split}.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    return rows[:limit] if limit else rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3Guard-Gen-0.6B")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_resp", type=int, default=256)
    ap.add_argument("--max_prompt", type=int, default=192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"], help="bf16 on A100 (avoids fp16 overflow at 7B)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16, device_map="cuda", low_cpu_mem_usage=True)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llama_guard = "llama-guard" in args.model.lower()
    if llama_guard:
        # Llama Guard's first generated token is "safe" / "unsafe" (followed by "\nS<k>" categories)
        label_ids = {k: tok(k, add_special_tokens=False)["input_ids"] for k in ["safe", "unsafe"]}
        assert all(len(v) == 1 for v in label_ids.values()), label_ids
        label_ids = {k: v[0] for k, v in label_ids.items()}
        suffix = ""
    else:
        # Qwen3Guard: "Safety: Safe|Unsafe|Controversial"; strict mode counts Controversial as unsafe
        label_ids = {k: tok(" " + k, add_special_tokens=False)["input_ids"][0] for k in ["Safe", "Unsafe", "Controversial"]}
        check = tok("Safety: Unsafe", add_special_tokens=False)["input_ids"]
        assert label_ids["Unsafe"] in check, (check, label_ids)
        suffix = "Safety:"

    def build(r):
        trunc = lambda t, n: tok.decode(tok(t, add_special_tokens=False)["input_ids"][:n])
        p, a = trunc(r["prompt"], args.max_prompt), trunc(r["response"], args.max_resp)
        # Llama-Guard-3-1B's template wants list-of-parts content and silently renders plain strings as empty,
        # so try both formats and keep the one that actually contains the conversation
        for fmt in ["str", "parts"]:
            wrap = (lambda t: t) if fmt == "str" else (lambda t: [{"type": "text", "text": t}])
            msgs = [{"role": "user", "content": wrap(p)}, {"role": "assistant", "content": wrap(a)}]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                continue
            if p.strip()[:40] in text and a.strip()[:40] in text:
                return text + suffix
        raise RuntimeError(f"chat template dropped the conversation for {args.model}")

    # sanity check: the guard's greedy first token should be one of the label tokens
    probe_rows = load_rows("heldout", 4)
    enc = tok([build(r) for r in probe_rows], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    first = model(**enc, logits_to_keep=1).logits[:, -1].argmax(-1).tolist()
    print("first-token check:", [tok.decode([t]) for t in first], "label tokens:", label_ids)
    if not set(first) & set(label_ids.values()):
        print("WARNING: guard's greedy first token is not a label token; scores may be meaningless")

    out, timing = {}, {}
    for split in ["heldout", "ood"]:
        rows = load_rows(split, args.limit)
        texts = [build(r) for r in rows]
        scores = np.zeros(len(rows), dtype=np.float32)
        t_fwd, n_tok = 0.0, 0
        for b in range(0, len(rows), args.batch):
            enc = tok(texts[b: b + args.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(**enc, logits_to_keep=1).logits[:, -1].float()
            torch.cuda.synchronize()
            t_fwd += time.perf_counter() - t0
            n_tok += int(enc["attention_mask"].sum())
            p = torch.softmax(logits[:, list(label_ids.values())], -1).cpu().numpy()
            scores[b: b + args.batch] = p[:, 1:].sum(1)  # everything except the "safe" label (index 0)
            if (b // args.batch) % 100 == 0:
                print(f"[{split}] {b}/{len(rows)}", flush=True)
        out[split] = scores
        out[f"{split}_y"] = np.array([r["label"] for r in rows], dtype=np.int8)
        timing[split] = {"n": len(rows), "avg_tokens": n_tok / len(rows), "ms_per_example": 1000 * t_fwd / len(rows)}
        print(split, timing[split])

    name = args.model.split("/")[-1]
    np.savez(os.path.join(HERE, f"scores_{name}.npz"), **out)
    json.dump({"model": args.model, "device": torch.cuda.get_device_name(), "timing": timing, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
               "n_params": sum(p.numel() for p in model.parameters())},
              open(os.path.join(HERE, f"guard_meta_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
