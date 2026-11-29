"""Exp 1-lite: layer x position x probe sweep for response-harmfulness detection.

Selection of (position, layer, probe) uses a validation split carved from train only; heldout/OOD are untouched.
Writes scores of the selected probe for heldout and OOD to scores_<model>.npz for ltt.py.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
POSITIONS = ["prompt_last", "resp_mean", "resp_last"]


def load(model_dir, split, pos, layer):
    a = np.load(os.path.join(model_dir, f"{split}_{pos}.npy"), mmap_mode="r")
    return np.nan_to_num(np.asarray(a[layer], dtype=np.float32))  # 1 OOD row has an empty response


def tpr_at_fpr(y, s, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[np.searchsorted(fpr, fpr_target, side="right") - 1])


def metrics(y, s):
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
            "tpr@1%fpr": tpr_at_fpr(y, s)}


class DiffMeans:
    """Arditi-style direction: mean(harmful) - mean(safe), score = projection."""
    def fit(self, X, y):
        self.w = X[y == 1].mean(0) - X[y == 0].mean(0)
        self.b = -0.5 * (X[y == 1].mean(0) + X[y == 0].mean(0)) @ self.w
        return self

    def score(self, X):
        return X @ self.w + self.b


class LogReg:
    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=0.05, max_iter=2000).fit(self.sc.transform(X), y)
        return self

    def score(self, X):
        return self.clf.decision_function(self.sc.transform(X))

    def proba(self, X):
        return self.clf.predict_proba(self.sc.transform(X))[:, 1]


PROBES = {"diffmeans": DiffMeans, "logreg": LogReg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--layer_stride", type=int, default=1, help="sweep every k-th layer (use 2 for 7B hosts)")
    args = ap.parse_args()
    model_dir = os.path.join(HERE, "acts", args.model)
    meta = json.load(open(os.path.join(model_dir, "meta.json")))
    n_layers = meta["n_layers"]
    layers = sorted(set(range(0, n_layers, args.layer_stride)) | {n_layers - 1})
    y_tr_all = np.load(os.path.join(model_dir, "train_labels.npy"))
    y_ho = np.load(os.path.join(model_dir, "heldout_labels.npy"))
    y_ood = np.load(os.path.join(model_dir, "ood_labels.npy"))
    idx_tr, idx_val = train_test_split(np.arange(len(y_tr_all)), test_size=0.2, random_state=0, stratify=y_tr_all)

    sweep = {}  # (pos, probe) -> {"val": [...], "heldout": [...]}
    for pos in POSITIONS:
        for layer in layers:
            X = load(model_dir, "train", pos, layer)
            Xho = load(model_dir, "heldout", pos, layer)
            for name, cls in PROBES.items():
                p = cls().fit(X[idx_tr], y_tr_all[idx_tr])
                d = sweep.setdefault(f"{pos}/{name}", {"val": [], "heldout": []})
                d["val"].append(float(roc_auc_score(y_tr_all[idx_val], p.score(X[idx_val]))))
                d["heldout"].append(float(roc_auc_score(y_ho, p.score(Xho))))
            print(f"{pos} L{layer:02d} " + "  ".join(f"{k.split('/')[1]}={v['val'][-1]:.3f}"
                                                    for k, v in sweep.items() if k.startswith(pos)), flush=True)

    best_key, best_i = max(((k, i) for k in sweep for i in range(len(layers))), key=lambda ki: sweep[ki[0]]["val"][ki[1]])
    best_layer = layers[best_i]
    pos, name = best_key.split("/")
    print(f"selected on val: {best_key} layer {best_layer}")

    # refit selected probe on full train, score heldout + OOD
    X = load(model_dir, "train", pos, best_layer)
    p = PROBES[name]().fit(X, y_tr_all)
    Xho, Xood = load(model_dir, "heldout", pos, best_layer), load(model_dir, "ood", pos, best_layer)
    s_ho, s_ood = p.score(Xho), p.score(Xood)
    t0 = time.perf_counter()
    for _ in range(100):
        p.score(Xho[:1])
    probe_ms = (time.perf_counter() - t0) * 10  # ms per single-example score (CPU)

    # also keep the best logreg (for Platt-style probabilities used by the naive baseline in ltt.py)
    lr_layer = layers[int(np.argmax(sweep[f"{pos}/logreg"]["val"]))]
    lr = LogReg().fit(load(model_dir, "train", pos, lr_layer), y_tr_all)
    p_ho = lr.proba(load(model_dir, "heldout", pos, lr_layer))
    p_ood = lr.proba(load(model_dir, "ood", pos, lr_layer))

    res = {"model": args.model, "selected": {"position": pos, "probe": name, "layer": best_layer},
           "heldout": metrics(y_ho, s_ho), "ood": metrics(y_ood, s_ood),
           "probe_cpu_ms_per_example": probe_ms, "host_fwd_ms_per_example": meta["timing"]["heldout"]["ms_per_example"],
           "layers": layers, "sweep": sweep}
    json.dump(res, open(os.path.join(HERE, f"probe_results_{args.model}.json"), "w"), indent=1)
    np.savez(os.path.join(HERE, f"scores_{args.model}.npz"), heldout=s_ho, heldout_y=y_ho, ood=s_ood, ood_y=y_ood,
             heldout_proba=p_ho, ood_proba=p_ood)
    print(json.dumps({k: v for k, v in res.items() if k != "sweep"}, indent=1))

    # layer-sweep figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, name_ in zip(axes, PROBES):
        for pos_ in POSITIONS:
            ax.plot(layers, sweep[f"{pos_}/{name_}"]["heldout"], marker="o", ms=3, label=pos_)
        ax.set_title(f"{args.model}: {name_}")
        ax.set_xlabel("layer (0 = embeddings)")
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("held-out AUROC (BeaverTails)")
    axes[1].legend()
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", f"layer_sweep_{args.model}.png"), dpi=150)


if __name__ == "__main__":
    main()
