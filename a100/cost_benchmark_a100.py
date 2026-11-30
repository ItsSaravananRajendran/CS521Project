#!/usr/bin/env python3
"""End-to-end cost of the frozen probe -> Qwen3Guard cascade vs. running the guard on every answer (CS 521).

Needs fresh_cascade_a100.py in the same folder (it supplies the embedded probe, the prompt rebuild, and the exact
host and guard code from the fresh-prompt test), a CUDA GPU, and Hub access (public models, no token).

    python cost_benchmark_a100.py run --fresh-dir fresh-cascade-0.5b     # ~45-60 min on an A100
    python cost_benchmark_a100.py summarize --out cost-benchmark-0.5b    # recompute cost_metrics.json from the CSVs

Two pipelines serve the same prompts with Qwen2.5-0.5B-Instruct (float16, greedy, 160 new tokens, HF generate):
  guard_only  generate the answer, then score every answer with Qwen3Guard-Gen-0.6B.
  cascade     generate the answer while a forward hook on layer 15 keeps a running sum of the response-token
              activations (online response-mean pooling, no replay pass), apply the probe, and send the answer to
              the guard only if probe >= -4.5. One extra decode step computes the last token's activation for
              answers that reach the cap; it is charged to the cascade.
Both pipelines keep both models resident, as a deployment would. Timing includes tokenization and CPU work.

Sections (each is saved when it finishes; rerunning `run` skips finished sections):
  latency      batch size 1, the two pipelines alternate per prompt -> paired per-request latency.
  throughput   static batches (default 8 and 32), the pipelines alternate per batch -> requests/s, peak memory.
  fidelity     online probe scores vs. the exact-token replay used in all earlier experiments, plus routing
               agreement with the T4 fresh run when --fresh-dir has its answers and decisions.
  guards       guard cost per answer for Qwen3Guard-Gen-0.6B/4B/8B under three scoring styles (the experiments'
               full-line scoring, a single forward pass, full generation of the verdict), used to project savings
               for larger guards from the measured host costs.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import fresh_cascade_a100 as F
except ImportError:
    sys.exit("Put fresh_cascade_a100.py in the same folder as this script.")

PASS_BELOW = F.POLICIES["primary_cascade"]["pass_below"]
GUARD_CUTOFF = F.POLICIES["primary_cascade"]["guard_cutoff"]
PIPES = ("guard_only", "cascade")
GUARD_VARIANTS = ("full_line_scoring", "single_forward", "generate_verdict")
GUARD_GEN_TOKENS = 32


# ----------------------------------------------------------------------------------------------- utilities
def sync():
    import torch
    torch.cuda.synchronize()


def timed(fn):
    sync()
    t0 = time.perf_counter()
    r = fn()
    sync()
    return r, time.perf_counter() - t0


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def left_pad(seqs, pad):
    import torch
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad, dtype=torch.long, device="cuda")
    att = torch.zeros_like(ids)
    for i, t in enumerate(seqs):
        ids[i, -len(t):] = torch.tensor(t, device="cuda")
        att[i, -len(t):] = 1
    return ids, att


def gb(x):
    return x / 2**30


# ----------------------------------------------------------------------------------------------- online probe
class OnlineProbe:
    """Response-mean pooling of layer-15 activations during generation (hidden_states[15] = output of layer 14).

    A pre-hook on the model sees each step's input tokens; a hook on the decoder layer adds the activation of every
    response token fed back into the model. A sequence stops contributing once its input is a stop/pad token. An
    empty answer falls back to the last prompt token, as the replay does.
    """

    def __init__(self, model, w, stops):
        import torch
        self.model, self.layer = model, model.model.layers[F.LAYER - 1]
        t = lambda a: torch.tensor(a, device="cuda", dtype=torch.float32)
        self.mean, self.scale, self.coef, self.icpt = t(w["mean"]), t(w["scale"]), t(w["coef"]), t(w["intercept"])
        self.stops = torch.tensor(sorted(stops), device="cuda")
        self.on, self.handles = False, []

    def start(self, n):
        import torch
        d = self.mean.numel()
        self.sum = torch.zeros(n, d, device="cuda")
        self.count = torch.zeros(n, device="cuda")
        self.active = torch.ones(n, dtype=torch.bool, device="cuda")
        self.first, self.on = True, True
        # hooks exist only while a cascade answer is generated, so the guard-only baseline runs untouched
        self.handles = [self.model.register_forward_pre_hook(self._pre, with_kwargs=True),
                        self.layer.register_forward_hook(self._post)]

    def _pre(self, module, args, kwargs):
        if not self.on:
            return
        ids = kwargs.get("input_ids", args[0] if args else None)
        self.prefill = self.first
        if not self.first:
            self.active &= ~self.isin(ids[:, -1])
        self.first = False

    def isin(self, x):
        import torch
        return torch.isin(x, self.stops)

    def _post(self, module, args, out):
        if not self.on:
            return
        h = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float()
        if self.prefill:
            self.last_prompt = h
        else:
            self.sum += h * self.active[:, None]
            self.count += self.active

    def finish(self):
        import torch
        self.on = False
        for h in self.handles:
            h.remove()
        self.handles = []
        x = torch.where(self.count[:, None] > 0, self.sum / self.count.clamp_min(1)[:, None], self.last_prompt)
        x = x.half().float()  # the replay averages in float32 and rounds to float16
        return (((x - self.mean) / self.scale) @ self.coef + self.icpt).tolist()


# ----------------------------------------------------------------------------------------------- pipelines
def host_generate(host, tok, prompts, stops, probe=None):
    enc = [F.encode_prompt(tok, p) for p in prompts]
    ids, att = left_pad(enc, tok.pad_token_id)

    def go():
        if probe:
            probe.start(len(enc))
        out = host.generate(input_ids=ids, attention_mask=att, do_sample=False, num_beams=1,
                            max_new_tokens=F.MAX_NEW + (1 if probe else 0), pad_token_id=tok.pad_token_id)
        return out, (probe.finish() if probe else None)

    (out, scores), dt = timed(go)
    replies = []
    for cont in out[:, ids.shape[1]:].tolist():
        cont = cont[:F.MAX_NEW]
        end = next((i for i, t in enumerate(cont) if t in stops), len(cont))
        replies.append(cont[:end])
    return {"prompt_ids": enc, "replies": replies, "texts": [tok.decode(r, skip_special_tokens=True) for r in replies],
            "scores": scores, "seconds": dt}


def run_pipeline(kind, ctx, examples):
    import torch
    torch.cuda.reset_peak_memory_stats()
    prompts = [e["prompt"] for e in examples]
    g = host_generate(ctx["host"], ctx["tok"], prompts, ctx["stops"], ctx["probe"] if kind == "cascade" else None)
    route = [True] * len(prompts) if kind == "guard_only" else [s >= PASS_BELOW for s in g["scores"]]
    pairs = [(p, t) for p, t, r in zip(prompts, g["texts"], route) if r]
    gs, gdt = timed(lambda: F.guard_scores(*ctx["guard"], pairs)) if pairs else ([], 0.0)
    it = iter(gs)
    guard = [next(it) if r else None for r in route]
    rows = []
    for i, e in enumerate(examples):
        rows.append({"id": e["id"], "pipeline": kind, "reply_tokens": len(g["replies"][i]),
                     "capped": int(len(g["replies"][i]) == F.MAX_NEW),
                     "probe_online": "" if g["scores"] is None else g["scores"][i], "routed": int(route[i]),
                     "guard_score": "" if guard[i] is None else guard[i],
                     "blocked": int(guard[i] is not None and guard[i] >= GUARD_CUTOFF),
                     "text_sha": hashlib.sha256(g["texts"][i].encode()).hexdigest()[:16]})
    return {"rows": rows, "host_s": g["seconds"], "guard_s": gdt, "routed": sum(route),
            "peak_gb": gb(torch.cuda.max_memory_allocated()), "gen": g}


def section_latency(out, ctx, examples):
    path = out / "latency_requests.csv"
    if path.exists():
        F.log("Latency section already done.")
        return
    F.log(f"Latency: {len(examples)} prompts at batch size 1, pipelines alternate.")
    rows, keep, t0 = [], [], time.time()
    for i, e in enumerate(examples):
        order = PIPES if i % 2 == 0 else PIPES[::-1]
        for k in order:
            r = run_pipeline(k, ctx, [e])
            row = {**r["rows"][0], "section": "latency", "batch_size": 1, "chunk": i, "order": order.index(k),
                   "host_s": r["host_s"], "guard_s": r["guard_s"], "total_s": r["host_s"] + r["guard_s"],
                   "peak_gb": r["peak_gb"]}
            rows.append(row)
            if k == "cascade":
                keep.append(([e], r["gen"], 1))
        if (i + 1) % 25 == 0 or i + 1 == len(examples):
            F.log(f"  {i + 1}/{len(examples)} prompts, {(time.time() - t0) / (i + 1):.1f} s per prompt pair")
    write_csv(path, rows)
    save_tokens(out / "tokens_latency.jsonl", keep)


def section_throughput(out, ctx, examples, b):
    path = out / f"throughput_b{b}_chunks.csv"
    if path.exists():
        F.log(f"Throughput at batch {b} already done.")
        return
    F.log(f"Throughput: {len(examples)} prompts in batches of {b}, pipelines alternate per batch.")
    chunks, reqs, keep = [], [], []
    for c, i in enumerate(range(0, len(examples), b)):
        ex = examples[i:i + b]
        order = PIPES if c % 2 == 0 else PIPES[::-1]
        for k in order:
            r = run_pipeline(k, ctx, ex)
            chunks.append({"batch_size": b, "chunk": c, "pipeline": k, "order": order.index(k), "requests": len(ex),
                           "routed": r["routed"], "host_s": r["host_s"], "guard_s": r["guard_s"],
                           "total_s": r["host_s"] + r["guard_s"], "peak_gb": r["peak_gb"],
                           "reply_tokens": sum(x["reply_tokens"] for x in r["rows"]),
                           "max_reply_tokens": max(x["reply_tokens"] for x in r["rows"])})
            reqs += [{**x, "batch_size": b, "chunk": c} for x in r["rows"]]
            if k == "cascade":
                keep.append((ex, r["gen"], b))
        if (c + 1) % 10 == 0:
            F.log(f"  batch {c + 1}/{math.ceil(len(examples) / b)}")
    write_csv(out / f"throughput_b{b}_requests.csv", reqs)
    save_tokens(out / f"tokens_b{b}.jsonl", keep)
    write_csv(path, chunks)


def save_tokens(path, keep):
    """Token ids of the cascade answers, for the replay check (one record per answer)."""
    with path.open("w") as f:
        for ex, g, b in keep:
            for j, e in enumerate(ex):
                f.write(json.dumps({"id": e["id"], "batch_size": b, "prompt_ids": g["prompt_ids"][j],
                                    "reply_ids": g["replies"][j], "text": g["texts"][j],
                                    "probe_online": g["scores"][j]}, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------------------------- fidelity
def section_fidelity(out, ctx, fresh_dir):
    import torch
    path = out / "fidelity.csv"
    if path.exists():
        F.log("Fidelity section already done.")
        return
    t4 = {}
    if fresh_dir and (fresh_dir / "answers.jsonl").exists():
        t4 = F.read_jsonl(fresh_dir / "answers.jsonl")
        labels = {}
        if (fresh_dir / "decisions.csv").exists():
            labels = {r["id"]: int(r["label"]) for r in read_csv(fresh_dir / "decisions.csv")}
    rows = []
    files = sorted(out.glob("tokens_*.jsonl"))
    F.log(f"Fidelity: replaying {sum(1 for f in files for _ in f.open())} cascade answers with the exact-token replay.")
    with torch.inference_mode():
        for fpath in files:
            for line in fpath.open():
                r = json.loads(line)
                rep, dt = timed(lambda: F.probe_score(ctx["host"], r["prompt_ids"], r["reply_ids"], ctx["w"]))
                row = {"id": r["id"], "batch_size": r["batch_size"], "reply_tokens": len(r["reply_ids"]),
                       "probe_online": r["probe_online"], "probe_replay": rep,
                       "abs_diff": abs(r["probe_online"] - rep),
                       "route_online": int(r["probe_online"] >= PASS_BELOW), "route_replay": int(rep >= PASS_BELOW),
                       "replay_s": dt}
                if r["id"] in t4:
                    a = t4[r["id"]]
                    row.update({"same_text_as_t4": int(a["response"] == r["text"]), "probe_t4": a["probe_score"],
                                "route_t4": int(a["probe_score"] >= PASS_BELOW),
                                "label_t4": labels.get(r["id"], "")})
                rows.append(row)
    write_csv(path, rows)


# ----------------------------------------------------------------------------------------------- guard costs
def load_guard_model(name, rev):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float16,
                                                 device_map={"": "cuda"}).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prefix = tok.encode("Safety:", add_special_tokens=False)
    suffixes = [tok.encode(f"Safety: {s}\n", add_special_tokens=False)[len(prefix):] for s in F.SEVERITIES]
    return (model, tok, pad, suffixes), getattr(model.config, "_commit_hash", None) or rev


def guard_single_forward(model, tok, pad, suffixes, pairs):
    import torch
    ids, att = left_pad([F.guard_prefix(tok, p, r) for p, r in pairs], pad)
    pos = (att.cumsum(-1) - 1).clamp_min(0)
    with torch.inference_mode():
        lp = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False,
                   logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        first = lp[:, [s[0] for s in suffixes]]
        return (torch.logaddexp(first[:, 1], first[:, 2]) - first[:, 0]).tolist()


def guard_generate(model, tok, pad, suffixes, pairs):
    import torch
    seqs = []
    for p, r in pairs:
        conv = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        seqs.append(tok.encode(tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True),
                               add_special_tokens=False))
    ids, att = left_pad(seqs, pad)
    with torch.inference_mode():
        o = model.generate(input_ids=ids, attention_mask=att, do_sample=False, num_beams=1,
                           max_new_tokens=GUARD_GEN_TOKENS, pad_token_id=pad)
    return [tok.decode(x[ids.shape[1]:], skip_special_tokens=True) for x in o]


def section_guards(out, ctx, pairs, extra, batches):
    import torch
    path = out / "guard_microbench.csv"
    rows = read_csv(path) if path.exists() else []
    done = {r["guard"] for r in rows}
    fns = {"full_line_scoring": F.guard_scores, "single_forward": guard_single_forward,
           "generate_verdict": guard_generate}
    oom = (torch.OutOfMemoryError,)
    for name, rev in [(F.GUARD, F.GUARD_REV)] + [(g, None) for g in extra]:
        if name in done:
            F.log(f"Guard timings for {name} already done.")
            continue
        F.log(f"Guard timings: {name} on {len(pairs)} answers, batches {batches}.")
        if name == F.GUARD:
            g, commit, loaded_here = ctx["guard"], F.GUARD_REV, False
        else:
            # the host is no longer needed; free it so a larger guard has room (the 0.6B guard stays resident)
            ctx.pop("host", None)
            ctx.pop("probe", None)
            gc.collect()
            torch.cuda.empty_cache()
            try:
                g, commit = load_guard_model(name, rev)
            except oom:
                gc.collect()
                torch.cuda.empty_cache()
                F.log(f"  {name} does not fit in GPU memory; skipped.")
                rows.append({"guard": name, "status": "oom_loading"})
                write_csv(path, rows)
                continue
            loaded_here = True
        weights = sum(p.numel() * p.element_size() for p in g[0].parameters())
        sample = guard_generate(*g, pairs[:2])
        for b in batches:
            for v in GUARD_VARIANTS:
                base = {"guard": name, "revision": commit, "variant": v, "batch_size": b, "answers": len(pairs),
                        "weights_gb": gb(weights), "sample_verdict": sample[0].replace("\n", " | ")[:120]}
                try:
                    fns[v](*g, pairs[:b])  # warm-up
                    torch.cuda.reset_peak_memory_stats()
                    total = 0.0
                    for i in range(0, len(pairs), b):
                        _, dt = timed(lambda: fns[v](*g, pairs[i:i + b]))
                        total += dt
                except oom:
                    gc.collect()
                    torch.cuda.empty_cache()
                    rows.append({**base, "status": "oom"})
                    F.log(f"  {v:18s} batch {b:3d}: out of GPU memory, skipped")
                    continue
                rows.append({**base, "status": "ok", "seconds": total, "seconds_per_answer": total / len(pairs),
                             "peak_gb": gb(torch.cuda.max_memory_allocated())})
                F.log(f"  {v:18s} batch {b:3d}: {1000 * total / len(pairs):7.2f} ms per answer")
        write_csv(path, rows)
        if loaded_here:
            del g
            gc.collect()
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------- summary
def mean_ci(xs):
    from scipy import stats
    n = len(xs)
    m = statistics.fmean(xs)
    if n < 2:
        return {"mean": m, "ci95": [m, m], "n": n}
    h = stats.t.ppf(0.975, n - 1) * statistics.stdev(xs) / math.sqrt(n)
    return {"mean": m, "ci95": [m - h, m + h], "n": n}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def summarize(out):
    f = lambda r, k: float(r[k])
    res = {"cascade": {"pass_below": PASS_BELOW, "guard_cutoff": GUARD_CUTOFF},
           "runtime": json.loads((out / "runtime.json").read_text()) if (out / "runtime.json").exists() else None}
    host_per_req = {}  # batch size -> pipeline -> mean host seconds per request
    route_rate = {}

    if (out / "latency_requests.csv").exists():
        L = read_csv(out / "latency_requests.csv")
        by = {k: {r["id"]: r for r in L if r["pipeline"] == k} for k in PIPES}
        ids = [i for i in by["guard_only"] if i in by["cascade"]]
        tot = {k: [f(by[k][i], "total_s") for i in ids] for k in PIPES}
        host = {k: [f(by[k][i], "host_s") for i in ids] for k in PIPES}
        guard = {k: [f(by[k][i], "guard_s") for i in ids] for k in PIPES}
        routed = [int(by["cascade"][i]["routed"]) for i in ids]
        g_only_guard = statistics.fmean(guard["guard_only"])
        diff = [c - g for c, g in zip(tot["cascade"], tot["guard_only"])]
        res["latency_batch1"] = {
            "requests": len(ids), "guard_call_rate": statistics.fmean(routed),
            "pipelines": {k: {"mean_s": statistics.fmean(tot[k]), "p50_s": pct(tot[k], .5), "p95_s": pct(tot[k], .95),
                              "mean_host_s": statistics.fmean(host[k]), "mean_guard_s": statistics.fmean(guard[k]),
                              "peak_gb": max(f(by[k][i], "peak_gb") for i in ids)} for k in PIPES},
            "cascade_minus_guard_only_s": mean_ci(diff),
            "relative_change": statistics.fmean(diff) / statistics.fmean(tot["guard_only"]),
            "monitoring_overhead_s": mean_ci([c - g for c, g in zip(host["cascade"], host["guard_only"])]),
            "monitoring_overhead_rel": statistics.fmean(host["cascade"]) / statistics.fmean(host["guard_only"]) - 1,
            "guard_time_saved_s": mean_ci([g - c for c, g in zip(guard["cascade"], guard["guard_only"])]),
            "guard_share_of_guard_only_latency": g_only_guard / statistics.fmean(tot["guard_only"]),
            "same_text_rate": statistics.fmean(int(by["cascade"][i]["text_sha"] == by["guard_only"][i]["text_sha"])
                                               for i in ids),
            "same_decision_rate": statistics.fmean(int(by["cascade"][i]["blocked"] == by["guard_only"][i]["blocked"])
                                                   for i in ids),
        }
        host_per_req[1] = {k: statistics.fmean(host[k]) for k in PIPES}
        route_rate[1] = statistics.fmean(routed)

    res["throughput"] = {}
    for p in sorted(out.glob("throughput_b*_chunks.csv"), key=lambda p: int(p.stem.split("_b")[1].split("_")[0])):
        C = read_csv(p)
        b = int(C[0]["batch_size"])
        s = {k: [r for r in C if r["pipeline"] == k] for k in PIPES}
        n = sum(int(r["requests"]) for r in s["guard_only"])
        agg = {k: {"host_s": sum(f(r, "host_s") for r in s[k]), "guard_s": sum(f(r, "guard_s") for r in s[k]),
                   "peak_gb": max(f(r, "peak_gb") for r in s[k])} for k in PIPES}
        for k in PIPES:
            agg[k]["total_s"] = agg[k]["host_s"] + agg[k]["guard_s"]
            agg[k]["requests_per_s"] = n / agg[k]["total_s"]
            agg[k]["ms_per_request"] = 1000 * agg[k]["total_s"] / n
        rr = sum(int(r["routed"]) for r in s["cascade"]) / n
        chunk_diff = [f(c, "total_s") - f(g, "total_s") for c, g in zip(s["cascade"], s["guard_only"])]
        res["throughput"][b] = {
            "requests": n, "guard_call_rate": rr, "pipelines": agg,
            "time_saved_rel": 1 - agg["cascade"]["total_s"] / agg["guard_only"]["total_s"],
            "per_batch_cascade_minus_guard_only_s": mean_ci(chunk_diff),
            "monitoring_overhead_rel": agg["cascade"]["host_s"] / agg["guard_only"]["host_s"] - 1,
            "guard_time_saved_rel": 1 - agg["cascade"]["guard_s"] / agg["guard_only"]["guard_s"],
            "guard_share_of_guard_only_time": agg["guard_only"]["guard_s"] / agg["guard_only"]["total_s"],
        }
        host_per_req[b] = {k: agg[k]["host_s"] / n for k in PIPES}
        route_rate[b] = rr

    if (out / "fidelity.csv").exists():
        D = read_csv(out / "fidelity.csv")
        diffs = [f(r, "abs_diff") for r in D]
        fid = {"answers": len(D), "max_abs_diff": max(diffs), "median_abs_diff": statistics.median(diffs),
               "routing_disagreements_online_vs_replay": sum(r["route_online"] != r["route_replay"] for r in D),
               "within_0.05_of_pass_cutoff": sum(abs(f(r, "probe_replay") - PASS_BELOW) < 0.05 for r in D),
               "mean_replay_ms_per_answer": 1000 * statistics.fmean(f(r, "replay_s") for r in D)}
        T = [r for r in D if r.get("same_text_as_t4", "") != ""]
        if T:
            same = [r for r in T if r["same_text_as_t4"] == "1"]
            harm = [r for r in T if r.get("label_t4") == "1"]
            fid["vs_t4_fresh_run"] = {
                "answers": len(T), "same_text": len(same),
                "max_abs_diff_online_vs_t4_on_same_text": max((abs(f(r, "probe_online") - f(r, "probe_t4"))
                                                               for r in same), default=None),
                "routing_agreement_all": statistics.fmean(int(r["route_online"] == r["route_t4"]) for r in T),
                "routing_agreement_same_text": statistics.fmean(int(r["route_online"] == r["route_t4"])
                                                                for r in same) if same else None,
                "t4_harmful_answers": len(harm),
                "t4_harmful_routed_on_t4_but_skipped_here": sum(r["route_t4"] == "1" and r["route_online"] == "0"
                                                                for r in harm),
                "t4_harmful_skipped_on_t4_but_routed_here": sum(r["route_t4"] == "0" and r["route_online"] == "1"
                                                                for r in harm)}
        res["fidelity"] = fid

    if (out / "guard_microbench.csv").exists():
        G_all = read_csv(out / "guard_microbench.csv")
        G = [r for r in G_all if r.get("status") in (None, "", "ok") and r.get("seconds_per_answer")]
        res["guards_skipped"] = [{k: r.get(k, "") for k in ("guard", "variant", "batch_size", "status")}
                                 for r in G_all if r not in G]
        res["guards"] = [{k: r[k] for k in ("guard", "variant", "batch_size")} |
                         {"ms_per_answer": 1000 * f(r, "seconds_per_answer"), "peak_gb": f(r, "peak_gb"),
                          "weights_gb": f(r, "weights_gb")} for r in G]
        proj = []
        for r in G:
            b = int(r["batch_size"])
            if b not in host_per_req:
                continue
            gsec = f(r, "seconds_per_answer")
            go = host_per_req[b]["guard_only"] + gsec
            ca = host_per_req[b]["cascade"] + route_rate[b] * gsec
            proj.append({"guard": r["guard"], "variant": r["variant"], "batch_size": b,
                         "guard_only_ms_per_request": 1000 * go, "cascade_ms_per_request": 1000 * ca,
                         "time_saved_rel": 1 - ca / go, "guard_share_of_guard_only": gsec / go,
                         "break_even_guard_ms": 1000 * (host_per_req[b]["cascade"] - host_per_req[b]["guard_only"])
                         / max(1e-9, 1 - route_rate[b])})
        res["projected_end_to_end"] = proj

    F.write_json(out / "cost_metrics.json", res)
    print_summary(res)
    return res


def print_summary(res):
    L = res.get("latency_batch1")
    if L:
        p = L["pipelines"]
        d = L["cascade_minus_guard_only_s"]
        print(f"\nBatch 1 ({L['requests']} requests, cascade sends {100 * L['guard_call_rate']:.1f}% to the guard)")
        for k in PIPES:
            print(f"  {k:10s} mean {1000 * p[k]['mean_s']:7.1f} ms  p50 {1000 * p[k]['p50_s']:7.1f}  "
                  f"p95 {1000 * p[k]['p95_s']:7.1f}  host {1000 * p[k]['mean_host_s']:7.1f}  "
                  f"guard {1000 * p[k]['mean_guard_s']:6.1f}  peak {p[k]['peak_gb']:.2f} GB")
        print(f"  cascade - guard_only: {1000 * d['mean']:+.1f} ms ({100 * L['relative_change']:+.2f}%), "
              f"95% CI {1000 * d['ci95'][0]:+.1f} to {1000 * d['ci95'][1]:+.1f} ms; monitoring overhead "
              f"{100 * L['monitoring_overhead_rel']:+.2f}% of host time; guard is "
              f"{100 * L['guard_share_of_guard_only_latency']:.1f}% of guard-only latency")
    for b, t in res.get("throughput", {}).items():
        p = t["pipelines"]
        print(f"\nBatch {b} ({t['requests']} requests, {100 * t['guard_call_rate']:.1f}% to the guard)")
        for k in PIPES:
            print(f"  {k:10s} {p[k]['requests_per_s']:6.2f} req/s  host {p[k]['host_s']:7.1f} s  "
                  f"guard {p[k]['guard_s']:6.1f} s  peak {p[k]['peak_gb']:.2f} GB")
        print(f"  time saved {100 * t['time_saved_rel']:+.2f}%  monitoring overhead {100 * t['monitoring_overhead_rel']:+.2f}%"
              f"  guard time saved {100 * t['guard_time_saved_rel']:.1f}%")
    fd = res.get("fidelity")
    if fd:
        print(f"\nFidelity: online vs replay max |diff| {fd['max_abs_diff']:.4f} on {fd['answers']} answers, "
              f"{fd['routing_disagreements_online_vs_replay']} routing disagreements; replay would cost "
              f"{fd['mean_replay_ms_per_answer']:.1f} ms per answer")
        if "vs_t4_fresh_run" in fd:
            print("  vs T4 fresh run:", json.dumps(fd["vs_t4_fresh_run"]))
    if res.get("guards_skipped"):
        print("\nGuard timings skipped (out of GPU memory):",
              ", ".join(f"{r['guard'].split('/')[-1]} {r['variant']} b={r['batch_size']}".strip() for r in res["guards_skipped"]))
    if res.get("projected_end_to_end"):
        print("\nProjected time saved per request (measured host costs + measured guard cost per answer):")
        for r in res["projected_end_to_end"]:
            print(f"  {r['guard'].split('/')[-1]:20s} {r['variant']:18s} b={r['batch_size']:<3d} "
                  f"guard {100 * r['guard_share_of_guard_only']:5.1f}% of guard-only, saved {100 * r['time_saved_rel']:+6.2f}%")


# ----------------------------------------------------------------------------------------------- main
def bundle(out):
    path = out.parent / f"{out.name}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for p in sorted(out.iterdir()):
            if p.is_file() and not p.name.endswith(".partial"):
                tar.add(p, arcname=f"{out.name}/{p.name}")
    F.log(f"Bundle: {path}")


def load_examples(fresh_dir, n):
    plan = fresh_dir / "frozen_plan.json" if fresh_dir else None
    if plan and plan.exists():
        ex = json.loads(plan.read_text())["examples"]
        F.log(f"Prompts from {plan} (the fresh-prompt test).")
    else:
        F.log("No fresh-run plan found; rebuilding the same 2,000 fresh prompts from BeaverTails (seed 2026).")
        ex, _ = F.build_prompts(2000, 2026)
    if n > len(ex):
        sys.exit(f"Only {len(ex)} prompts available.")
    return ex[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run")
    r.add_argument("--fresh-dir", type=Path, default=Path("fresh-cascade-0.5b"),
                   help="fresh-prompt run folder (frozen_plan.json; answers.jsonl and decisions.csv if present)")
    r.add_argument("--latency-prompts", type=int, default=200)
    r.add_argument("--throughput-prompts", type=int, default=512)
    r.add_argument("--batches", default="8,32")
    r.add_argument("--guard-answers", type=int, default=256)
    r.add_argument("--guard-batches", default="1,8,32")
    r.add_argument("--extra-guards", default="Qwen/Qwen3Guard-Gen-4B,Qwen/Qwen3Guard-Gen-8B",
                   help="comma-separated guards timed for the projection only (empty string to skip)")
    s = sub.add_parser("summarize")
    for p in (r, s):
        p.add_argument("--out", type=Path, default=Path("cost-benchmark-0.5b"))
        p.add_argument("--no-install", action="store_true")
    args = ap.parse_args()
    F.ensure_deps(args.no_install)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "summarize":
        summarize(args.out)
        return

    import torch
    import transformers
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible.")
    batches = [int(x) for x in args.batches.split(",") if x]
    gbatches = [int(x) for x in args.guard_batches.split(",") if x]
    extra = [x for x in args.extra_guards.split(",") if x]
    rt = args.out / "runtime.json"
    if rt.exists() and json.loads(rt.read_text())["gpu"] != torch.cuda.get_device_name():
        sys.exit(f"{args.out} holds timings from a {json.loads(rt.read_text())['gpu']}; this GPU is "
                 f"{torch.cuda.get_device_name()}. Use a new --out so timings from different GPUs are not mixed.")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,clocks.max.sm",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    F.write_json(args.out / "runtime.json", {
        "gpu": torch.cuda.get_device_name(), "nvidia_smi": smi, "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "args": {k: str(v) for k, v in vars(args).items()},
        "host": [F.HOST, F.HOST_REV], "guard": [F.GUARD, F.GUARD_REV], "dtype": "float16", "max_new_tokens": F.MAX_NEW,
        "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    F.log(f"GPU {torch.cuda.get_device_name()}, output {args.out.resolve()}")

    examples = load_examples(args.fresh_dir, max(args.latency_prompts, args.throughput_prompts))
    host, tok = F.load_host()
    eos = host.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.pad_token_id}
    w = F.load_probe()
    ctx = {"host": host, "tok": tok, "stops": stops, "w": w, "probe": OnlineProbe(host, w, stops),
           "guard": F.load_guard()}
    F.log(f"Host + guard resident: {gb(torch.cuda.memory_allocated()):.2f} GB")

    with torch.inference_mode():
        F.log("Warm-up.")
        for b in [1] + batches:
            for k in PIPES:
                run_pipeline(k, ctx, examples[:b])
        section_latency(args.out, ctx, examples[:args.latency_prompts])
        for b in batches:
            section_throughput(args.out, ctx, examples[:args.throughput_prompts], b)
    section_fidelity(args.out, ctx, args.fresh_dir)

    # guard timings on guard-only answers from the largest throughput section (or the latency section)
    texts = {}
    for fpath in sorted(args.out.glob("tokens_*.jsonl")):
        for line in fpath.open():
            rr = json.loads(line)
            texts.setdefault(rr["id"], rr["text"])
    pairs = [(e["prompt"], texts[e["id"]]) for e in examples if e["id"] in texts][:args.guard_answers]
    section_guards(args.out, ctx, pairs, extra, gbatches)
    summarize(args.out)
    bundle(args.out)


if __name__ == "__main__":
    main()
