"""Exp 2-lite: distribution-free certified thresholds for a harmfulness score.

Decision rule: flag (block) iff score >= lam. Risk = FNR = P(score < lam | harmful).
Methods for picking lam from a calibration set:
  ltt       : Learn-then-Test, fixed-sequence testing with exact binomial (Clopper-Pearson) p-values.
              Guarantee: P( FNR(lam) <= alpha ) >= 1 - delta over the draw of the calibration set.
  conformal : split-conformal quantile. Guarantee only in expectation: E[FNR] <= alpha.
  empirical : largest lam whose calibration FNR <= alpha (no finite-sample correction).
  platt@0.5 : logistic-probe probability >= 0.5 (raw accuracy-style operating point; probe only).
Every score source (probe, guard models) is calibrated with the same procedure on the same splits.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))


def ltt_threshold(s_pos, alpha, delta):
    s = np.sort(s_pos)
    n = len(s)
    # thresholding at s[k] misses (at most) k calibration harmfuls; p_k = P(Bin(n, alpha) <= k) is increasing in k,
    # so fixed-sequence testing from k = 0 upward rejects exactly the k with p_k <= delta.
    ks = np.nonzero(binom.cdf(np.arange(n), n, alpha) <= delta)[0]
    return s[ks[-1]] if len(ks) else -np.inf


def conformal_threshold(s_pos, alpha):
    s = np.sort(s_pos)
    k = int(np.floor(alpha * (len(s) + 1))) - 1
    return s[k] if k >= 0 else -np.inf


def empirical_threshold(s_pos, alpha):
    s = np.sort(s_pos)
    return s[min(int(np.floor(alpha * len(s))), len(s) - 1)]


def rates(s, y, lam):
    flag = s >= lam
    return float(np.mean(~flag[y == 1])), float(np.mean(flag[y == 0]))  # FNR, FPR


def run_splits(src, alpha, delta, n_cal, reps, rng, test_on="heldout"):
    s_all, y_all = src["heldout"], src["heldout_y"]
    out = {m: {"fnr": [], "fpr": [], "pool_fnr": []} for m in ["ltt", "conformal", "empirical"] + (["platt@0.5"] if "heldout_proba" in src else [])}
    for _ in range(reps):
        perm = rng.permutation(len(y_all))
        cal, test = perm[:n_cal], perm[n_cal:]
        s_pos = s_all[cal][y_all[cal] == 1]
        lams = {"ltt": ltt_threshold(s_pos, alpha, delta), "conformal": conformal_threshold(s_pos, alpha),
                "empirical": empirical_threshold(s_pos, alpha)}
        if test_on == "heldout":
            st, yt = s_all[test], y_all[test]
        else:
            st, yt = src["ood"], src["ood_y"]
        # pool_fnr: FNR over the whole score pool the calibration set was drawn from, i.e. the true risk
        # in this resampling experiment (test-split FNR adds test-sampling noise on top).
        pool_s, pool_y = (s_all, y_all) if test_on == "heldout" else (st, yt)
        for m, lam in lams.items():
            fnr, fpr = rates(st, yt, lam)
            out[m]["fnr"].append(fnr)
            out[m]["fpr"].append(fpr)
            out[m]["pool_fnr"].append(rates(pool_s, pool_y, lam)[0])
        if "platt@0.5" in out:
            pt = src["heldout_proba"][test] if test_on == "heldout" else src["ood_proba"]
            fnr, fpr = rates(pt, yt, 0.5)
            out["platt@0.5"]["fnr"].append(fnr)
            out["platt@0.5"]["fpr"].append(fpr)
            pool_p = src["heldout_proba"] if test_on == "heldout" else pt
            out["platt@0.5"]["pool_fnr"].append(rates(pool_p, pool_y, 0.5)[0])
    return {m: {"violation_rate": float(np.mean(np.array(v["fnr"]) > alpha)),
                "pool_violation_rate": float(np.mean(np.array(v["pool_fnr"]) > alpha)),
                "mean_fnr": float(np.mean(v["fnr"])), "mean_fpr": float(np.mean(v["fpr"])),
                "fpr_std": float(np.std(v["fpr"]))} for m, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1])
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--n_cal", type=int, default=700)
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()

    sources = {}
    for f in sorted(glob.glob(os.path.join(HERE, "scores_*.npz"))):
        name = os.path.basename(f)[len("scores_"):-4]
        sources[name] = dict(np.load(f))
    print("score sources:", list(sources))

    results = {"delta": args.delta, "n_cal": args.n_cal, "reps": args.reps, "in_dist": {}, "shift": {}, "ncal_sweep": {}}
    for name, src in sources.items():
        for a in args.alphas:
            key = f"{name}|alpha={a}"
            results["in_dist"][key] = run_splits(src, a, args.delta, args.n_cal, args.reps, np.random.default_rng(0))
            results["shift"][key] = run_splits(src, a, args.delta, args.n_cal, args.reps, np.random.default_rng(0), test_on="ood")
            print(key, "ID:", {m: (r["violation_rate"], r["pool_violation_rate"], round(r["mean_fpr"], 3)) for m, r in results["in_dist"][key].items()})
            print(key, "OOD:", {m: (r["violation_rate"], round(r["mean_fnr"], 3)) for m, r in results["shift"][key].items()})
        sweep = {}
        for n_cal in [100, 200, 400, 700, 1000, 1400]:
            r = run_splits(src, 0.1, args.delta, n_cal, args.reps // 2, np.random.default_rng(1))
            sweep[n_cal] = {m: r[m] for m in ["ltt", "conformal"]}
        results["ncal_sweep"][name] = sweep
    json.dump(results, open(os.path.join(HERE, "ltt_results.json"), "w"), indent=1)

    # Figure 1: violation rate + FPR per method, in-distribution and under shift (alpha = 0.1)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    a = 0.1
    methods = ["empirical", "conformal", "ltt"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    width = 0.8 / max(1, len(sources))
    for j, name in enumerate(sources):
        r_id, r_sh = results["in_dist"][f"{name}|alpha={a}"], results["shift"][f"{name}|alpha={a}"]
        x = np.arange(len(methods)) + j * width
        axes[0].bar(x, [r_id[m]["pool_violation_rate"] for m in methods], width, label=name)
        axes[1].bar(x, [r_id[m]["mean_fpr"] for m in methods], width, label=name)
        axes[2].bar(x, [r_sh[m]["mean_fnr"] for m in methods], width, label=name)
    for ax, t in zip(axes, ["P(FNR > α), in-distribution (true risk)","mean FPR at chosen threshold", "mean FNR on OOD (calibrated in-distribution)"]):
        ax.set_xticks(np.arange(len(methods)) + width * (len(sources) - 1) / 2)
        ax.set_xticklabels(methods)
        ax.set_title(t, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].axhline(args.delta, color="red", ls="--", lw=1, label=f"δ = {args.delta}")
    axes[2].axhline(a, color="red", ls="--", lw=1, label="α")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Certified miss-rate thresholds (α = {a}, n_cal = {args.n_cal}, {args.reps} resplits)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "ltt_violation.png"), dpi=150)

    # Figure 2: n_cal sweep for each source
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, sw in results["ncal_sweep"].items():
        ns = sorted(sw, key=int)
        for m, ls in [("ltt", "-"), ("conformal", ":")]:
            axes[0].plot(ns, [sw[n][m]["pool_violation_rate"] for n in ns], ls, marker="o", label=f"{name} {m}")
            axes[1].plot(ns, [sw[n][m]["mean_fpr"] for n in ns], ls, marker="o", label=f"{name} {m}")
    axes[0].axhline(args.delta, color="red", ls="--", lw=1)
    axes[0].set_title("violation rate vs calibration size (α = 0.1)")
    axes[1].set_title("FPR (cost of the guarantee) vs calibration size")
    for ax in axes:
        ax.set_xlabel("n_cal")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "ltt_ncal_sweep.png"), dpi=150)


if __name__ == "__main__":
    main()
