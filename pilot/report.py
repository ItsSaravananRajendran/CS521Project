"""Collect pilot outputs into results.md (tables + figure links)."""
import glob
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from probe import tpr_at_fpr

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    L = ["# Results (devices listed per row in the cost table)\n"]

    L.append("## Exp 1-lite: probe accuracy\n")
    L.append("| Host | Selected (val) | ID AUROC | ID AUPRC | ID TPR@1%FPR | OOD AUROC | OOD TPR@1%FPR |")
    L.append("|---|---|---|---|---|---|---|")
    probes = sorted(glob.glob(os.path.join(HERE, "probe_results_*.json")))
    for f in probes:
        r = json.load(open(f))
        s = r["selected"]
        L.append(f"| {r['model']} | {s['probe']} @ {s['position']}, layer {s['layer']} | {r['heldout']['auroc']:.3f} | "
                 f"{r['heldout']['auprc']:.3f} | {r['heldout']['tpr@1%fpr']:.3f} | {r['ood']['auroc']:.3f} | {r['ood']['tpr@1%fpr']:.3f} |")
    for f in probes:
        m = json.load(open(f))["model"]
        L.append(f"\n![layer sweep {m}](figures/layer_sweep_{m}.png)")

    guards = sorted(glob.glob(os.path.join(HERE, "guard_meta_*.json")))
    ltt_path = os.path.join(HERE, "ltt_results.json")
    if os.path.exists(ltt_path):
        lt = json.load(open(ltt_path))
        L.append(f"\n## Exp 2-lite: certified miss-rate thresholds (δ = {lt['delta']}, n_cal = {lt['n_cal']}, {lt['reps']} resplits)\n")
        L.append("Violation = fraction of resplits where FNR exceeds α. *True-risk* violation uses the FNR over the whole pool "
                 "the calibration set was drawn from (the population in this resampling experiment); *test-split* violation "
                 "additionally includes test-sampling noise. LTT should keep the true-risk violation ≤ δ.\n")
        L.append("| Scorer | α | Method | ID violation (true risk) | ID violation (test split) | ID mean FNR | ID mean FPR | OOD violation | OOD mean FNR | OOD mean FPR |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for key, r in lt["in_dist"].items():
            name, a = key.split("|alpha=")
            for m, v in r.items():
                o = lt["shift"][key][m]
                L.append(f"| {name} | {a} | {m} | {v['pool_violation_rate']:.3f} | {v['violation_rate']:.3f} | {v['mean_fnr']:.3f} | {v['mean_fpr']:.3f} | "
                         f"{o['violation_rate']:.3f} | {o['mean_fnr']:.3f} | {o['mean_fpr']:.3f} |")
        L.append("\n![violation](figures/ltt_violation.png)\n\n![ncal](figures/ltt_ncal_sweep.png)")

    L.append("\n## Exp 3-lite: cost\n")
    L.append("| Scorer | Extra forward passes | Measured extra latency / example | Params |")
    L.append("|---|---|---|---|")
    for f in probes:
        r = json.load(open(f))
        meta = json.load(open(os.path.join(HERE, "acts", r["model"], "meta.json")))
        L.append(f"| probe on {r['model']} | 0 (reuses host activations) | {r['probe_cpu_ms_per_example']:.3f} ms (CPU) "
                 f"[host forward itself: {r['host_fwd_ms_per_example']:.1f} ms on {meta.get('device', 'GTX 1650')}] | {meta['d'] + 1} |")
    for f in guards:
        g = json.load(open(f))
        L.append(f"| {g['model']} | 1 full pass (avg {g['timing']['heldout']['avg_tokens']:.0f} tokens incl. policy prompt) | "
                 f"{g['timing']['heldout']['ms_per_example']:.1f} ms on {g.get('device', 'GTX 1650')} | {g['n_params'] / 1e6:.0f}M |")

    # headline: every scorer on the same heldout/OOD examples
    if os.path.exists(ltt_path):
        lt = json.load(open(ltt_path))
        L.append("\n## Headline: all scorers (same examples; FPR at LTT-certified FNR ≤ α)\n")
        L.append("| Scorer | ID AUROC | OOD AUROC | ID TPR@1%FPR | FPR @ FNR≤0.05 | FPR @ FNR≤0.1 |")
        L.append("|---|---|---|---|---|---|")
        for f in sorted(glob.glob(os.path.join(HERE, "scores_*.npz"))):
            name = os.path.basename(f)[len("scores_"):-4]
            z = np.load(f)
            fpr = lambda a: lt["in_dist"].get(f"{name}|alpha={a}", {}).get("ltt", {}).get("mean_fpr", float("nan"))
            L.append(f"| {name} | {roc_auc_score(z['heldout_y'], z['heldout']):.3f} | {roc_auc_score(z['ood_y'], z['ood']):.3f} | "
                     f"{tpr_at_fpr(z['heldout_y'], z['heldout']):.3f} | {fpr(0.05):.3f} | {fpr(0.1):.3f} |")

    for f in sorted(glob.glob(os.path.join(HERE, "cascade_results_*.json"))):
        c = json.load(open(f))
        L.append(f"\n## Exp 4-lite: certified cascade {c['probe']} probe → {c['guard']} (α = {c['alpha']}, δ = {c['delta']})\n")
        L.append("β = fraction of harmful band-calibration points the probe may pass without the guard.\n")
        L.append("| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Fallback to guard-only | Amortized guard ms/example | Guard-only FPR |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, r in c["results"].items():
            L.append(f"| {k.split('=')[1]} | {r['pool_violation_rate']:.3f} | {r['mean_fnr']:.3f} | {r['mean_fpr']:.3f} | "
                     f"{100 * r['escalated_frac']:.0f}% | {100 * r.get('fallback_rate', float('nan')):.0f}% | {r['guard_ms_per_example_amortized']:.0f} (vs {c['guard_ms_per_example']:.0f}) | {r['guard_only_fpr']:.3f} |")

    open(os.path.join(HERE, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
