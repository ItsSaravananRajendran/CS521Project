"""Exp 4-lite: certified probe -> guard cascade (simulated from cached scores of both scorers).

Calibration set is split in two:
  band half : picks the probe band. lam_lo = probe score below which <= beta of harmful points fall (pass without guard);
              lam_hi = probe score above which <= 1% of safe points fall (block without guard). Between: escalate to guard.
  LTT half  : composite score c = -inf (probe passes) | +inf (probe blocks) | guard score (escalated);
              flag iff c >= lam_g. FNR is monotone in lam_g, so ltt_threshold certifies P(end-to-end FNR <= alpha) >= 1-delta.
Certification can fail (lam_g = -inf: too many harmful points auto-passed); then the deployed policy falls back to
guard-only (no auto-pass/auto-block). Both candidates are certified on the LTT half at delta/2 each, so by a union bound
the policy actually deployed has P(FNR > alpha) <= delta. All reported rates are for the deployed policy.
"""
import argparse
import json
import os

import numpy as np

from ltt import ltt_threshold, rates

HERE = os.path.dirname(os.path.abspath(__file__))


def composite(sp, sg, lo, hi):
    c = sg.copy()
    c[sp < lo] = -np.inf
    c[sp >= hi] = np.inf
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--guard", default="Qwen3Guard-Gen-0.6B")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--n_band", type=int, default=300)
    ap.add_argument("--n_ltt", type=int, default=400)
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    P, G = np.load(os.path.join(HERE, f"scores_{args.probe}.npz")), np.load(os.path.join(HERE, f"scores_{args.guard}.npz"))
    sp, sg, y = P["heldout"], G["heldout"], P["heldout_y"]
    assert (y == G["heldout_y"]).all()
    guard_ms = json.load(open(os.path.join(HERE, f"guard_meta_{args.guard}.json")))["timing"]["heldout"]["ms_per_example"]

    results = {}
    for beta in [0.0, 0.02, 0.05]:
        rows = {k: [] for k in ["pool_fnr", "fnr", "fpr", "escalated", "fallback", "guard_only_fpr", "guard_only_pool_fnr"]}
        rng = np.random.default_rng(0)
        for _ in range(args.reps):
            perm = rng.permutation(len(y))
            band, cal, test = perm[:args.n_band], perm[args.n_band:args.n_band + args.n_ltt], perm[args.n_band + args.n_ltt:]
            hp, sf = np.sort(sp[band][y[band] == 1]), np.sort(sp[band][y[band] == 0])
            lo = hp[int(np.floor(beta * len(hp)))] if beta > 0 else -np.inf
            hi = sf[min(int(np.ceil(0.99 * len(sf))), len(sf) - 1)]
            c = composite(sp, sg, lo, hi)
            lam = ltt_threshold(c[cal][y[cal] == 1], args.alpha, args.delta / 2)
            fallback = not np.isfinite(lam)  # a -inf threshold would block the auto-passes: not the cascade policy
            if fallback:
                c = sg
                lam = ltt_threshold(sg[cal][y[cal] == 1], args.alpha, args.delta / 2)
            fnr, fpr = rates(c[test], y[test], lam)
            rows["fnr"].append(fnr)
            rows["fpr"].append(fpr)
            rows["pool_fnr"].append(rates(c, y, lam)[0])
            rows["fallback"].append(float(fallback))
            rows["escalated"].append(1.0 if fallback else float(np.mean((sp[test] >= lo) & (sp[test] < hi))))
            # guard-only reference, calibrated on the same (band + LTT) data
            idx = np.concatenate([band, cal])
            lam_g = ltt_threshold(sg[idx][y[idx] == 1], args.alpha, args.delta)
            gf, gp = rates(sg[test], y[test], lam_g)
            rows["guard_only_fpr"].append(gp)
            rows["guard_only_pool_fnr"].append(rates(sg, y, lam_g)[0])
        r = {"pool_violation_rate": float(np.mean(np.array(rows["pool_fnr"]) > args.alpha)),
             "mean_fnr": float(np.mean(rows["fnr"])), "mean_fpr": float(np.mean(rows["fpr"])),
             "escalated_frac": float(np.mean(rows["escalated"])), "fallback_rate": float(np.mean(rows["fallback"])),
             "guard_ms_per_example_amortized": float(np.mean(rows["escalated"]) * guard_ms),
             "guard_only_fpr": float(np.mean(rows["guard_only_fpr"])),
             "guard_only_pool_violation_rate": float(np.mean(np.array(rows["guard_only_pool_fnr"]) > args.alpha))}
        results[f"beta={beta}"] = r
        print(f"beta={beta}", {k: round(v, 3) for k, v in r.items()})
    json.dump({"probe": args.probe, "guard": args.guard, "alpha": args.alpha, "delta": args.delta, "guard_ms_per_example": guard_ms, "results": results},
              open(os.path.join(HERE, f"cascade_results_{args.probe}__{args.guard}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
