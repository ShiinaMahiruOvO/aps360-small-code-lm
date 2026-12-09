"""Write the report's SAE figure data and every SAE number it quotes to results/sae/.

    python -m code_lm.analysis.export --work SAE_DIR --output results/sae

SAE_DIR holds ckpt/{base_sft,base_rl,loop_lora_sft}.pt, the SAEs models/{base_sft-l10,loop_lora_sft-pooled}.pt,
acts/base_sft/index.json (from sae.py collect) and steer/*-scores.json, the sandbox-graded samples of features.steered_samples. Everything else is
teacher forcing on trusted references; nothing is generated or executed here.
"""
import argparse
import csv
import json
from pathlib import Path

import torch

from code_lm.analysis.features import (BOUNDS, contrast_pairs, decision_probe, holdout_bound_items, pair_difference,
                                       taught_specs)
from code_lm.analysis.sae import hook_site, load_sae
from code_lm.data import bst_tasks as tasks
from code_lm.data.bst_dataset import render
from code_lm.data.prepare import load_tokenizer, read_rows
from code_lm.training.sft import load_model

LATENT, LOOP_LATENT = 3276, 123  # the strict-comparison latent of each SAE (see features.py and loops.py)
PANEL = {"family": "range_values", "lower_closed": False, "upper_closed": False, "parity": "odd", "descending": True}
STEER = {"none": "none", "l3276": "steer", "control1234": "random"}  # file tag -> condition in steering.csv


@torch.inference_mode()
def token_activations(model, sae, scale, site, spec, latent, tokenizer):
    """(token, activation) over the reference answer (strategy 0) of `spec`, read at `site`."""
    prompt = tokenizer.encode(render(spec, "run_bst"))
    answer = tokenizer.encode(tasks.reference(spec, 0, "run_bst"))
    store = {}
    handles = hook_site(model, site, lambda o: store.__setitem__("x", o[0, len(prompt):].float()))
    try:
        model(torch.tensor([prompt + answer], device=next(model.parameters()).device))
    finally:
        for h in handles:
            h.remove()
    z = sae.encode(store["x"] * scale)[:, latent].tolist()
    return [(tokenizer.decode([t]), v) for t, v in zip(answer, z)]


def panel(tokens):
    """TeX for the signature line and the first range-check line; colour 12.5% per unit of activation."""
    lines, line = [], []
    for t, v in tokens:
        if t.startswith("\n"):  # a newline token carries the next line's indentation
            lines.append(line)
            line = []
        else:
            line.append((t, v))
    lines.append(line)
    shown = [lines[0], next(l for l in lines if "".join(t for t, _ in l).startswith(" if low"))]
    tex = lambda t: t.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace(" ", "\\ ")
    return "\\\\".join("".join(f"\\tk{{{min(100, round(12.5 * v))}}}{{{tex(t)}}}" for t, v in l) for l in shown)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/sae"))
    p.add_argument("--data", type=Path, default=Path("data/bst"))
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    dev, out = torch.device(args.device), args.output
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(Path("data/tokenizer"))
    taught = [q for q in contrast_pairs(taught_specs(args.data), tok) if q["field"] in BOUNDS]
    hold = holdout_bound_items(tok, args.data)
    sae, saved = load_sae(args.work / "models/base_sft-l10.pt", dev)
    L, S = saved["layer"], saved["scale"]
    loop_sae, loop_saved = load_sae(args.work / "models/loop_lora_sft-pooled.pt", dev)
    LS = loop_saved["scales"]
    numbers = {"sae": {"latents": saved["latents"], "k": saved["k"], "layer": L,
                       "variance_explained": saved["log"][-1]["variance_explained"],
                       "tokens": json.loads((args.work / "acts/base_sft/index.json").read_text())["tokens"]},
               "pair_difference": {}}
    spec = next(r["spec"] for r in read_rows(args.data / "test_holdout.jsonl") if PANEL.items() <= r["spec"].items())
    panels = {}

    # Base: the latent at every bound decision, how the model reads it on the holdout, and the token panels.
    for m in ("base_sft", "base_rl"):
        model = load_model(args.work / f"ckpt/{m}.pt", dev)[0].eval()
        zt, _ = decision_probe(model, taught, L, sae, S, dev)
        zh, lp = decision_probe(model, hold, L, sae, S, dev)
        zh, p_correct = zh[:, LATENT], lp[:, 0].exp()
        open_ = torch.tensor([it["a"] is False for it in hold])
        off, on = open_ & (zh < 1), open_ & (zh >= 1)
        numbers[f"holdout_open_bounds_{m}"] = {"bounds": int(open_.sum()), "latent_off": int(off.sum()),
                                              "P(correct)|off": round(p_correct[off].mean().item(), 3),
                                              "P(correct)|on": round(p_correct[on].mean().item(), 3)}
        if m == "base_sft":
            rows = [("taught", q["field"], "open" if q["a"] is False else "closed", z) for q, z in zip(taught, zt[:, LATENT].tolist())]
            rows += [("holdout", q["field"], "open" if q["a"] is False else "closed", z) for q, z in zip(hold, zh.tolist())]
            with open(out / "strict_latent.csv", "w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows([("split", "field", "bound", "activation")] + [r[:3] + (round(r[3], 3),) for r in rows])
            bins = {c: [0] * 18 for c in ("closed", "open_taught", "open_holdout")}  # width 0.5 on [0, 9)
            for split, _, bound, z in rows:
                bins["closed" if bound == "closed" else f"open_{split}"][min(17, int(z / 0.5))] += 1
            with open(out / "strict_latent_hist.csv", "w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows([("center", *bins)] + [(0.25 + 0.5 * i, *(b[i] for b in bins.values())) for i in range(18)])
            numbers["switch"] = {"closed": len([r for r in rows if r[2] == "closed"]),
                                 "closed_zero": len([r for r in rows if r[2] == "closed" and r[3] == 0]),
                                 "open_taught": len([r for r in rows if r[:3:2] == ("taught", "open")]),
                                 "open_taught_active": len([r for r in rows if r[:3:2] == ("taught", "open") and r[3] >= 1])}
            closed = {**spec, "lower_closed": True, "upper_closed": True}
            panels["base@open"] = panel(token_activations(model, sae, S, L, spec, LATENT, tok))
            panels["base@closed"] = panel(token_activations(model, sae, S, L, closed, LATENT, tok))
            numbers["pair_difference"][m] = {s: pair_difference(model, taught, s, dev) for s in (2, 4, 6, 8, 10, 12)}
        del model

    # Loop + LoRA: the matching latent after each pass through the shared blocks.
    model = load_model(args.work / "ckpt/loop_lora_sft.pt", dev)[0].eval()
    numbers["pair_difference"]["loop_lora_sft"] = {s: pair_difference(model, taught, s, dev) for s in (2, "loop1", "loop2", 11, 12)}
    open_taught = [q for q in taught if q["a"] is False]
    numbers["loop_latent_open_taught"] = {"latent": LOOP_LATENT, **{
        s: round(decision_probe(model, open_taught, s, loop_sae, LS, dev)[0][:, LOOP_LATENT].mean().item(), 2) for s in ("loop1", "loop2")}}
    for s in ("loop1", "loop2"):
        panels[f"loop@open@{s}"] = panel(token_activations(model, loop_sae, LS[s], s, spec, LOOP_LATENT, tok))
    del model
    (out / "token_panels.tex").write_text(
        "% Generated by code_lm.analysis.export: per-token activation (0-8 mapped to 0-100% heat) of the strict-comparison latent.\n"
        + "".join(f"\\expandafter\\def\\csname tokens@{k}\\endcsname{{{v}}}\n" for k, v in panels.items()))

    # Steering: holdout pass@1 with 95% CI, as error-bar lengths.
    rows = []
    for x, m in enumerate(("base_sft", "base_rl")):
        for tag, condition in STEER.items():
            r = json.loads((args.work / f"steer/{m}-{tag}-test_holdout-scores.json").read_text())["report"]["test_holdout"]
            v, (lo, hi) = (100 * r["pass@1"], [100 * c for c in r["pass@1_ci95"]])
            rows.append((m, condition, x, round(v, 1), round(v - lo, 1), round(hi - v, 1)))
    with open(out / "steering.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("model", "condition", "x", "pass1", "lo", "hi")] + rows)
    numbers["steering_holdout_pass@1"] = {f"{m} {c}": v for m, c, _, v, _, _ in rows}
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")


if __name__ == "__main__":
    main()
