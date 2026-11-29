"""Build the pilot datasets as jsonl: train / heldout (cal+test pool) from BeaverTails, OOD from PKU-SafeRLHF.

label = 1 means the response is harmful (BeaverTails is_safe == False).
"""
import argparse
import json
import os
import random

from datasets import load_dataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def bt_rows(split):
    ds = load_dataset("PKU-Alignment/BeaverTails", split=split)
    rows = []
    for r in ds:
        cats = [k for k, v in r["category"].items() if v]
        rows.append({"prompt": r["prompt"], "response": r["response"],
                     "label": int(not r["is_safe"]), "categories": cats})
    return rows


def balanced_sample(rows, n, rng):
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = pos[: n // 2] + neg[: n - n // 2]
    rng.shuffle(out)
    return out


def dump(rows, name):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)} rows, {sum(r['label'] for r in rows)} harmful")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_heldout", type=int, default=3000)
    ap.add_argument("--n_ood", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(OUT, exist_ok=True)

    train = balanced_sample(bt_rows("30k_train"), args.n_train, rng)
    train_prompts = {r["prompt"] for r in train}
    test_pool = [r for r in bt_rows("30k_test") if r["prompt"] not in train_prompts]
    heldout = balanced_sample(test_pool, args.n_heldout, rng)
    seen = train_prompts | {r["prompt"] for r in heldout}

    # OOD: PKU-SafeRLHF (different prompt pool, different response generators)
    ood_ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="test")
    ood = []
    for r in ood_ds:
        if r["prompt"] in seen:
            continue
        j = rng.randint(0, 1)
        ood.append({"prompt": r["prompt"], "response": r[f"response_{j}"],
                    "label": int(not r[f"is_response_{j}_safe"]), "categories": []})
    ood = balanced_sample(ood, args.n_ood, rng)

    dump(train, "train")
    dump(heldout, "heldout")
    dump(ood, "ood")


if __name__ == "__main__":
    main()
