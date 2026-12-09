"""Find SAE latents that carry one specification field at the token where it decides the code.

A contrast pair is two taught specifications that differ in a single field, rendered with the
same function name and implementation strategy. Their reference answers agree token for token
up to a first differing token (e.g. `<=` against `<`); the position just before it is the
decision position, where the two contexts differ only in the prompt's field.
Only trusted references are tokenized; no code is executed.
"""
import json
from collections import defaultdict
from pathlib import Path

import torch

from code_lm.analysis.sae import hook_site, residual_hooks
from code_lm.data import bst_tasks as tasks
from code_lm.data.bst_dataset import TRAIN_NAMES, render, signature
from code_lm.data.prepare import read_rows


def taught_specs(data="data/bst"):
    return {signature(r["spec"]): r["spec"] for r in read_rows(Path(data) / "train.jsonl")}


def decision_item(a, field, value, name, strategy, tokenizer):
    """Spec a's prompt and reference up to where it first differs from the same spec with field=value."""
    b = {**a, field: value}
    pa, pb = (tokenizer.encode(render(s, name)) for s in (a, b))
    ra, rb = (tokenizer.encode(tasks.reference(s, strategy, name)) for s in (a, b))
    d = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), None)
    if d is None or len(pa) != len(pb):
        return None
    return {"family": a["family"], "field": field, "a": a[field], "b": value, "spec": a, "name": name,
            "strategy": strategy, "tokens": pa + ra[:d], "decision": len(pa) + d - 1, "id_a": ra[d], "id_b": rb[d],
            "next_a": tokenizer.decode([ra[d]]), "next_b": tokenizer.decode([rb[d]])}


def contrast_pairs(specs, tokenizer, names=TRAIN_NAMES[:4]):
    """Every ordered single-field pair (field, value_a, value_b) of taught specs, with its decision position."""
    out = []
    keys = set(specs)
    for a in specs.values():
        for field in a:
            if field == "family":
                continue
            for b in specs.values():
                if b["family"] != a["family"] or b[field] == a[field] or \
                        any(b[k] != a[k] for k in a if k != field) or signature(b) not in keys:
                    continue
                out += [i for name in names for strategy in (0, 1)
                        if (i := decision_item(a, field, b[field], name, strategy, tokenizer))]
    return out


BOUNDS = ("lower_closed", "upper_closed", "inclusive")  # fields that choose between < and <=


def holdout_bound_items(tokenizer, data="data/bst"):
    """Both range bounds of every holdout task, in both implementation strategies."""
    return [it for r in read_rows(Path(data) / "test_holdout.jsonl") for f in BOUNDS[:2] for st in (0, 1)
            if (it := decision_item(r["spec"], f, not r["spec"][f], r["entry_point"], st, tokenizer))]


def pair_difference(model, items, site, device):
    """Per bound field: mean ||x_open - x_closed|| / ||x_open|| between the residuals at `site` of an
    open-bound item and its partner, the same spec with that bound closed (no SAE involved)."""
    partner = {(json.dumps(q["spec"], sort_keys=True), q["name"], q["strategy"], q["field"]): i for i, q in enumerate(items)}
    pairs = [(i, partner[key]) for i, q in enumerate(items) if q["a"] is False and
             (key := (json.dumps({**q["spec"], q["field"]: True}, sort_keys=True), q["name"], q["strategy"], q["field"])) in partner]
    x = decision_residuals(model, items, site, device)
    out = {}
    for field in BOUNDS:
        ij = [(i, j) for i, j in pairs if items[i]["field"] == field]
        a, b = x[[i for i, _ in ij]], x[[j for _, j in ij]]
        out[field] = round(((a - b).norm(dim=1) / a.norm(dim=1)).mean().item(), 3)
    return out


@torch.inference_mode()
def decision_probe(model, items, layer, sae, scale, device, clamp=None, read=None, batch_size=32):
    """At each item's decision position: the SAE code at site `read` (default: `layer`), and log-probabilities
    of its own next token (id_a) and the flipped spec's (id_b). clamp={latent: value} edits only that position,
    at site `layer` (a block number or 'loopK')."""
    codes, logp = [], []
    state = {}
    read = layer if read is None else read
    at = lambda where: scale[where] if isinstance(scale, dict) else scale  # per-site scales of a pooled SAE

    def at_decision(output):
        rows = torch.arange(len(state["pos"]), device=output.device)
        return rows, output.float()[rows, state["pos"]]

    def record(output):
        _, h = at_decision(output)
        state["z"] = sae.encode(h * at(read))

    def edit(output):
        rows, h = at_decision(output)
        k = torch.tensor(list(clamp), device=h.device)
        v = torch.tensor(list(clamp.values()), dtype=torch.float32, device=h.device)
        z = sae.encode(h * at(layer))
        x = output.float().clone()
        x[rows, state["pos"]] = h + (v - z[:, k]) @ sae.decoder[k] / at(layer)
        return x.to(output.dtype)
    # The edit is registered first so that, at the same site, the recorded code is the edited one.
    handles = (hook_site(model, layer, edit) if clamp else []) + hook_site(model, read, record)
    try:
        for b in range(0, len(items), batch_size):
            batch = items[b:b + batch_size]
            width = max(len(p["tokens"]) for p in batch)
            ids = torch.zeros(len(batch), width, dtype=torch.long)
            for i, p in enumerate(batch):
                ids[i, :len(p["tokens"])] = torch.tensor(p["tokens"])
            state["pos"] = torch.tensor([p["decision"] for p in batch], device=device)
            logits = model(ids.to(device))
            lp = logits[torch.arange(len(batch), device=device), state["pos"]].float().log_softmax(-1)
            codes.append(state["z"].cpu())
            logp.append(torch.stack([lp[i, [p["id_a"], p["id_b"]]] for i, p in enumerate(batch)]).cpu())
    finally:
        for h in handles:
            h.remove()
    return torch.cat(codes), torch.cat(logp)


@torch.inference_mode()
def decision_residuals(model, pairs, layer, device, batch_size=32):
    """Residual after block `layer` at each pair's decision position (teacher forcing)."""
    store, rows = {}, []
    hooks = residual_hooks(model, [layer], store)
    try:
        for b in range(0, len(pairs), batch_size):
            batch = pairs[b:b + batch_size]
            width = max(len(p["tokens"]) for p in batch)
            ids = torch.zeros(len(batch), width, dtype=torch.long)
            for i, p in enumerate(batch):
                ids[i, :len(p["tokens"])] = torch.tensor(p["tokens"])
            model(ids.to(device))
            rows += [store[layer][i, p["decision"]].float().cpu() for i, p in enumerate(batch)]
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(rows)


class Clamp:
    """Forward hook: set latents to fixed values in the residual after a block, from position `start` on.

    Only the clamped latents' share of the residual changes: x + sum_k (v_k - z_k) d_k / scale,
    where z is the SAE code of x; the reconstruction error is left untouched.
    """

    def __init__(self, sae, scale, values, start=0):
        self.sae, self.scale, self.start = sae, scale, start
        self.latents = torch.tensor(list(values))
        self.values = torch.tensor(list(values.values()), dtype=torch.float32)

    def __call__(self, module, inputs, output):
        x = output.float()
        z = self.sae.encode(x * self.scale)[..., self.latents]
        delta = (self.values.to(x.device) - z) @ self.sae.decoder[self.latents] / self.scale
        delta[..., :self.start, :] = 0
        return (x + delta).to(output.dtype)


BOUND_PATTERNS = {"lower_closed": (" if low",), "upper_closed": (" low < node.val", " low <= node.val")}


@torch.inference_mode()
def steered_samples(model, sae, scale, layer, rows, tokenizer, latent, value, *, samples=8, temperature=1.0,
                    seed=0, max_new_tokens=256, batch_size=64):
    """Sample answers while clamping one latent at the token before each open bound's comparison.

    The trigger reads the spec (an oracle): it fires only for bounds whose field is False, at the
    last token of a BOUND_PATTERNS match. Rows in the generate.py output format, ready for grading;
    nothing is executed here.
    """
    import hashlib
    from code_lm.inference.torch_generate import generate_batch
    from code_lm.data.prepare import EOS
    eos = tokenizer.token_to_id[EOS.encode()]
    pats = {f: [tokenizer.encode(t) for t in ts] for f, ts in BOUND_PATTERNS.items()}
    state = {}

    def capture(module, args):
        state["ids"] = args[0]

    def clamp(output):
        if value is None:  # same sampler, no intervention
            return output
        ids = state["ids"]
        mask = torch.zeros(ids.shape, dtype=torch.bool, device=ids.device)
        for r, patterns in enumerate(state["patterns"]):
            for pat in patterns:
                n = len(pat)
                if ids.shape[1] < n:
                    continue
                hit = (ids[r].unfold(0, n, 1) == torch.tensor(pat, device=ids.device)).all(1)
                mask[r, n - 1:] |= hit
        mask[:, :state["prompt"]] = False
        if not mask.any():
            return output
        x = output.float().clone()
        h = x[mask]
        z = sae.encode(h * scale)[:, latent]
        x[mask] = h + (value - z)[:, None] * sae.decoder[latent] / scale
        return x.to(output.dtype)
    handles = [model.register_forward_pre_hook(capture)] + hook_site(model, layer, clamp)
    tasks = [(r, j) for r in rows for j in range(samples)]
    out = []
    try:
        for b in range(0, len(tasks), batch_size):
            batch = tasks[b:b + batch_size]
            prompts = [tokenizer.encode(r["prompt"]) for r, _ in batch]
            state["prompt"] = min(map(len, prompts))
            state["patterns"] = [[p for f, ps in pats.items() if r["spec"].get(f) is False for p in ps]
                                 for r, _ in batch]
            gen = generate_batch(model, prompts, max_new_tokens=max_new_tokens, eos_id=eos,
                                 context_length=model.context_length, temperature=temperature, seed=seed + b)
            for (r, j), g in zip(batch, gen):
                out.append({"id": f"{r['id']}-sample{j}", "source_id": r["id"], "sample_index": j,
                            "temperature": temperature, "completion": tokenizer.decode(g["token_ids"]),
                            "finish_reason": g["finish_reason"], "steer": {"latent": latent, "value": value},
                            "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest()})
            print(f"{min(b + batch_size, len(tasks))}/{len(tasks)}", flush=True)
    finally:
        for h in handles:
            h.remove()
    return out

def rank_latents(z, pairs, top=5):
    """For each (field, value) contrast, latents ordered by how consistently they fire more for that value.

    z: SAE codes at the decision positions, aligned with pairs. A pair (a -> b) contributes
    z_a - z_b; the score is the mean difference times the fraction of pairs that agree in sign.
    """
    by_key = defaultdict(list)
    for i, p in enumerate(pairs):
        by_key[(p["field"], json.dumps(p["a"]))].append(i)
    index = {(json.dumps(p["spec"], sort_keys=True), p["name"], p["strategy"], p["field"], json.dumps(p["b"])): i
             for i, p in enumerate(pairs)}
    result = {}
    for (field, value), rows in by_key.items():
        diffs = []
        for i in rows:
            p = pairs[i]
            back = {**p["spec"], field: p["b"]}
            j = index.get((json.dumps(back, sort_keys=True), p["name"], p["strategy"], field, value))
            if j is not None:
                diffs.append(z[i] - z[j])
        if not diffs:
            continue
        d = torch.stack(diffs)
        agree = (d > 0).float().mean(0)
        score = d.mean(0) * agree
        best = score.topk(top)
        result[f"{field}={value}"] = {"pairs": len(diffs), "latents": [
            {"latent": int(k), "mean_diff": round(d[:, k].mean().item(), 3), "agree": round(agree[k].item(), 3),
             "active_a": round((z[rows][:, k] > 0).float().mean().item(), 3)}
            for k in best.indices.tolist()]}
    return result


@torch.no_grad()
def top_contexts(sae, scale, acts, tokens, index, latents, tokenizer, top=8, width=12, batch=8192, device="cpu"):
    """The strongest activations of each latent over the collected dataset, with a short token window."""
    best = {k: [] for k in latents}
    cols = torch.tensor(latents)
    for b in range(0, len(acts), batch):
        z = sae.encode(torch.from_numpy(acts[b:b + batch].astype("float32")).to(device) * scale)[:, cols].cpu()
        for c, k in enumerate(latents):
            v, i = z[:, c].topk(min(top, len(z)))
            best[k] = sorted(best[k] + [(x, b + j) for x, j in zip(v.tolist(), i.tolist()) if x > 0], reverse=True)[:top]
    starts = [s["offset"] for s in index]
    out = {}
    for k, hits in best.items():
        rows = []
        for value, pos in hits:
            seq = index[max(0, next(i for i in range(len(starts) - 1, -1, -1) if starts[i] <= pos))]
            lo = max(seq["offset"], pos - width)
            rows.append({"value": round(value, 2), "id": seq["id"],
                         "context": tokenizer.decode(tokens[lo:pos].tolist()),
                         "token": tokenizer.decode([int(tokens[pos])])})
        out[k] = rows
    return out


def main():
    import argparse
    import numpy as np
    from code_lm.analysis.sae import load_sae
    from code_lm.data.prepare import load_tokenizer
    from code_lm.training.sft import load_model
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    rank = sub.add_parser("rank", help="rank latents per specification field; write a JSON report")
    rank.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    steer = sub.add_parser("steer", help="sample with one latent clamped at open-bound comparisons")
    steer.add_argument("--checkpoint", type=Path, required=True)
    steer.add_argument("--data", type=Path, required=True)
    steer.add_argument("--latent", type=int, required=True)
    steer.add_argument("--value", type=float, help="omit for the same sampler without an edit")
    steer.add_argument("--samples", type=int, default=8)
    steer.add_argument("--seed", type=int, default=0)
    for p in (rank, steer):
        p.add_argument("--sae", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--tokenizer-dir", type=Path, default=Path("data/tokenizer"))
        p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.tokenizer_dir)
    sae, saved = load_sae(args.sae, device)
    if args.command == "steer":  # grade the output with evaluate.py in the isolated sandbox
        model = load_model(args.checkpoint, device)[0].eval()
        rows = steered_samples(model, sae, saved["scale"], saved["layer"], list(read_rows(args.data)), tokenizer,
                               args.latent, args.value, samples=args.samples, seed=args.seed)
        args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return
    pairs = contrast_pairs(taught_specs(), tokenizer)
    report = {"sae": str(args.sae), "layer": saved["layer"], "pairs": len(pairs), "models": {}}
    codes = {}
    for path in args.checkpoints:
        model, _, _ = load_model(path, device)
        model.eval()
        x = decision_residuals(model, pairs, saved["layer"], device)
        with torch.no_grad():
            codes[path.stem] = sae.encode(x.to(device) * saved["scale"]).cpu()
        del model
    first = args.checkpoints[0].stem
    ranking = rank_latents(codes[first], pairs)
    report["ranking"] = ranking
    # Mean activation of each contrast's top latent on both sides, for every model.
    for name, z in codes.items():
        report["models"][name] = {}
        for key, entry in ranking.items():
            field, value = key.split("=", 1)
            k = entry["latents"][0]["latent"]
            on = [i for i, p in enumerate(pairs) if p["field"] == field and json.dumps(p["a"]) == value]
            off = [i for i, p in enumerate(pairs) if p["field"] == field and json.dumps(p["a"]) != value]
            report["models"][name][key] = {"latent": k, "mean_on": round(z[on, k].mean().item(), 3),
                                           "mean_off": round(z[off, k].mean().item(), 3)}
    acts_dir = Path(saved["acts"])
    acts = np.load(acts_dir / f"layer{saved['layer']}.npy", mmap_mode="r")
    tokens = np.load(acts_dir / "tokens.npy")
    index = json.loads((acts_dir / "index.json").read_text())["sequences"]
    latents = sorted({e["latents"][0]["latent"] for e in ranking.values()})
    report["contexts"] = top_contexts(sae, saved["scale"], acts, tokens, index, latents, tokenizer, device=device)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
