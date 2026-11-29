"""Use the training-free harm / refusal axes (from AdvBench vs Alpaca, no BeaverTails labels) as guardrail scorers on the
pilot's cached BeaverTails activations. Layer is chosen on the BeaverTails *train* split; reported on heldout + OOD.
Writes pilot/scores_axis-<dir>-<model>.npz so pilot/ltt.py picks them up for certified thresholds."""
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(HERE, "..", "pilot")
MODEL = "Qwen2.5-0.5B-Instruct"


def main():
    D = np.load(os.path.join(HERE, "results", MODEL, "directions.npz"))
    acts = os.path.join(PILOT, "acts", MODEL)
    y = {s: np.load(os.path.join(acts, f"{s}_labels.npy")) for s in ["train", "heldout", "ood"]}
    out = {}
    # pilot "prompt_last" == the post-instruction token used for the axes; resp_mean = mean over response tokens
    for dname in ["harm", "harm_xs", "refusal"]:
        for pos in ["prompt_last", "resp_mean"]:
            X = {s: np.load(os.path.join(acts, f"{s}_{pos}.npy"), mmap_mode="r") for s in y}
            d = D[f"post_{dname}"]
            aur = [roc_auc_score(y["train"], np.nan_to_num(np.asarray(X["train"][l], np.float32)) @ d[l]) for l in range(1, d.shape[0])]
            l = int(np.argmax(aur)) + 1
            s = {k: np.nan_to_num(np.asarray(X[k][l], np.float32)) @ (d[l] / np.linalg.norm(d[l])) for k in ["heldout", "ood"]}
            key = f"{dname}-axis @ {pos}"
            out[key] = {"layer": l, "position": pos, "train_auroc": float(aur[l - 1]),
                        "heldout_auroc": float(roc_auc_score(y["heldout"], s["heldout"])),
                        "ood_auroc": float(roc_auc_score(y["ood"], s["ood"]))}
            print(key, out[key])
            if dname == "harm" and pos == "resp_mean":
                np.savez(os.path.join(PILOT, f"scores_axis-harm-{MODEL}.npz"), heldout=s["heldout"], heldout_y=y["heldout"],
                         ood=s["ood"], ood_y=y["ood"])
    probe = json.load(open(os.path.join(PILOT, f"probe_results_{MODEL}.json")))
    out["trained logreg probe (pilot)"] = {"layer": probe["selected"]["layer"], "position": probe["selected"]["position"],
                                           "heldout_auroc": probe["heldout"]["auroc"], "ood_auroc": probe["ood"]["auroc"]}
    json.dump(out, open(os.path.join(HERE, "transfer_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
