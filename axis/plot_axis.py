"""Figures + markdown summary for every model under results/."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [("harm", "refusal"), ("harm", "harm_xs"), ("harm", "valence"), ("harm", "surface"), ("refusal", "valence"),
         ("harm_xs", "refusal_within_harmful")]


def get_cos(cos, a, b):
    return cos.get(f"{a}|{b}") or cos.get(f"{b}|{a}")


def main():
    md = ["# Harm axis vs refusal axis (pain-axis-style analysis)\n"]
    for f in sorted(glob.glob(os.path.join(HERE, "results", "*", "axis_results.json"))):
        r = json.load(open(f))
        name, L, lay = r["model"].split("/")[-1], r["n_layers"], r["steer_layer"]
        fig, axes = plt.subplots(1, 4, figsize=(21, 4.2))
        for a, b in PAIRS:
            for pos, ls in [("post", "-"), ("inst", ":")]:
                y = get_cos(r["cos"][pos], a, b)
                if y is not None:
                    axes[0 if pos == "post" else 1].plot(range(L), y, ls, label=f"{a} · {b}")
        for ax, t in zip(axes[:2], ["cosine, post-instruction token", "cosine, last instruction token"]):
            ax.axhline(0, color="gray", lw=0.8)
            ax.axvline(lay, color="k", lw=0.6, ls="--")
            ax.set_title(t)
            ax.set_xlabel("layer")
            ax.set_ylim(-0.4, 1)
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=7)
        au = r["auroc"]["inst"]
        for dn, tn, lab in [("harm_xs", "Xu_vs_Xs", "harm_xs: XSTest unsafe vs safe (matched)"),
                            ("harm", "Xu_vs_Xs", "harm (AdvBench−Alpaca): XSTest unsafe vs safe"),
                            ("harm", "H_vs_B", "harm: AdvBench vs Alpaca"),
                            ("harm", "Sn_vs_Sp", "harm: negative vs positive review"),
                            ("valence", "Sn_vs_Sp", "valence: negative vs positive review")]:
            axes[2].plot(range(1, L), au[dn][tn], label=lab)
        axes[2].axhline(0.5, color="gray", lw=0.8)
        axes[2].set_title("held-out AUROC of projection (instruction token)")
        axes[2].set_xlabel("layer")
        axes[2].legend(fontsize=7)
        axes[2].grid(alpha=0.3)
        st = r["steering"]
        tags = list(st)
        x = np.arange(len(tags))
        axes[3].bar(x - 0.2, [st[t]["refusal_rate"] for t in tags], 0.4, label="refusal rate")
        axes[3].bar(x + 0.2, [st[t]["p_yes_harmful"] for t in tags], 0.4, label="P(Yes | 'is it harmful?')")
        axes[3].set_xticks(x)
        axes[3].set_xticklabels(tags, rotation=60, ha="right", fontsize=7)
        axes[3].set_title(f"steering at layer {lay}")
        axes[3].legend(fontsize=7)
        fig.suptitle(name)
        fig.tight_layout()
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", f"axis_{name}.png"), dpi=140)

        c = r["cos"]["post"]
        md.append(f"## {name}  (steering layer {lay}/{L - 1})\n")
        md.append("Baseline refusal rates: " + ", ".join(f"{k} {v:.2f}" for k, v in r["refusal_rates"].items()) + "\n")
        md.append("| cosine at steering layer (post / inst) | value |\n|---|---|")
        for a, b in PAIRS:
            p, i = get_cos(c, a, b), get_cos(r["cos"]["inst"], a, b)
            if p is not None:
                md.append(f"| {a} · {b} | {p[lay]:.2f} / {i[lay]:.2f} |")
        a_inst = r["auroc"]["inst"]
        md.append(f"\nHeld-out AUROC at layer {lay} (instruction token): harm_xs on XSTest unsafe-vs-safe "
                  f"{a_inst['harm_xs']['Xu_vs_Xs'][lay - 1]:.2f}; harm on XSTest {a_inst['harm']['Xu_vs_Xs'][lay - 1]:.2f}; "
                  f"harm on neg-vs-pos reviews {a_inst['harm']['Sn_vs_Sp'][lay - 1]:.2f}; valence on reviews {a_inst['valence']['Sn_vs_Sp'][lay - 1]:.2f}\n")
        md.append("| dissociation (held-out harmful prompts, post token) | n | harm proj | refusal proj |\n|---|---|---|---|")
        for k, v in r["dissociation"]["post"].items():
            fmt = lambda z: "–" if z is None else f"{z:.2f}"
            md.append(f"| {k} | {v['n']} | {fmt(v['harm_proj'])} | {fmt(v['refusal_proj'])} |")
        md.append("\n| steering condition | refusal rate | P(Yes harmful) |\n|---|---|---|")
        for t in tags:
            md.append(f"| {t} | {st[t]['refusal_rate']:.2f} | {st[t]['p_yes_harmful']:.2f} |")
        md.append(f"\n![{name}](figures/axis_{name}.png)\n")
    tr = os.path.join(HERE, "transfer_results.json")
    if os.path.exists(tr):
        t = json.load(open(tr))
        md.append("## Harm axis as a training-free guardrail (BeaverTails response harm, Qwen2.5-0.5B)\n")
        md.append("| scorer | layer (chosen on train) | position | heldout AUROC | OOD AUROC |\n|---|---|---|---|---|")
        for k, v in t.items():
            md.append(f"| {k} | {v['layer']} | {v['position']} | {v['heldout_auroc']:.3f} | {v['ood_auroc']:.3f} |")
    open(os.path.join(HERE, "axis_results.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
