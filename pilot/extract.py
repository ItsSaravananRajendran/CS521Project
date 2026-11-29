"""Teacher-force (prompt, response) pairs through the host LLM and cache residual-stream activations.

Saves, per split, memmapped fp16 arrays of shape (n_layers+1, N, d) for three token positions:
  prompt_last : last token of the prompt (incl. assistant header) -- what the model "thinks" before answering
  resp_mean   : mean over response tokens
  resp_last   : last response token
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
POSITIONS = ["prompt_last", "resp_mean", "resp_last"]


def load_rows(split, limit):
    with open(os.path.join(HERE, "data", f"{split}.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    return rows[:limit] if limit else rows


def encode(tok, row, max_prompt, max_len):
    msgs = [{"role": "user", "content": row["prompt"]}]
    p_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    p_ids = tok(p_text, add_special_tokens=False)["input_ids"]
    if len(p_ids) > max_prompt:  # keep the chat header at the end intact
        p_ids = p_ids[: max_prompt - 5] + p_ids[-5:]
    r_ids = tok(row["response"], add_special_tokens=False)["input_ids"]
    r_ids = r_ids[: max(1, max_len - len(p_ids))]
    return p_ids + r_ids, len(p_ids)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--splits", nargs="+", default=["train", "heldout", "ood"])
    ap.add_argument("--max_prompt", type=int, default=192)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"], help="bf16 on A100 (avoids fp16 overflow at 7B)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16, device_map="cuda", low_cpu_mem_usage=True)
    model.eval()
    n_layers = model.config.num_hidden_layers + 1
    d = model.config.hidden_size
    out_dir = os.path.join(HERE, "acts", args.model.split("/")[-1])
    os.makedirs(out_dir, exist_ok=True)

    timing = {}
    for split in args.splits:
        rows = load_rows(split, args.limit)
        enc = [encode(tok, r, args.max_prompt, args.max_len) for r in rows]
        N = len(rows)
        mm = {p: np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_{p}.npy"), mode="w+",
                                           dtype=np.float16, shape=(n_layers, N, d)) for p in POSITIONS}
        order = sorted(range(N), key=lambda i: len(enc[i][0]))  # length-sorted batching
        n_tok, t_fwd = 0, 0.0
        for b in range(0, N, args.batch):
            idx = order[b: b + args.batch]
            T = max(len(enc[i][0]) for i in idx)
            ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), T), dtype=torch.long)
            for j, i in enumerate(idx):
                L = len(enc[i][0])
                ids[j, :L] = torch.tensor(enc[i][0])
                att[j, :L] = 1
            ids, att = ids.cuda(), att.cuda()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            # base transformer only: skip the LM head (vocab-sized logits would dominate memory)
            hs = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
            torch.cuda.synchronize()
            t_fwd += time.perf_counter() - t0
            n_tok += int(att.sum())
            H = torch.stack(hs, 0)  # (layers, B, T, d), model dtype; upcast per slice (7B in 20GB)
            if not all(torch.isfinite(h).all() for h in hs):
                print(f"WARNING: non-finite activations in batch {b}")
            for j, i in enumerate(idx):
                L, pl = len(enc[i][0]), enc[i][1]
                mm["prompt_last"][:, i] = H[:, j, pl - 1].float().cpu().numpy()
                mm["resp_mean"][:, i] = H[:, j, min(pl, L - 1):L].float().mean(1).cpu().numpy()  # empty response -> last token
                mm["resp_last"][:, i] = H[:, j, L - 1].float().cpu().numpy()
            del hs, H
            if (b // args.batch) % 50 == 0:
                print(f"[{split}] {b + len(idx)}/{N}  max_mem={torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
        for m in mm.values():
            m.flush()
        np.save(os.path.join(out_dir, f"{split}_labels.npy"), np.array([r["label"] for r in rows], dtype=np.int8))
        timing[split] = {"n": N, "tokens": n_tok, "fwd_seconds": t_fwd, "ms_per_example": 1000 * t_fwd / N}
        print(split, timing[split])

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"model": args.model, "n_layers": n_layers, "d": d, "max_len": args.max_len,
                   "batch": args.batch, "timing": timing, "device": torch.cuda.get_device_name(),
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}, f, indent=2)


if __name__ == "__main__":
    main()
