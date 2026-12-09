"""TopK sparse autoencoder on the residual stream of a trained BST model.

    python -m code_lm.analysis.sae collect --checkpoint M.pt --rollouts DIR --output ACTS --layers 4 6 8
    python -m code_lm.analysis.sae train --acts ACTS --layer 6 --output sae-l6.pt

Activations come from feeding our references and saved model samples through the
model; generated code is only tokenized here, never executed.
The SAE follows Gao et al. (2024): x -> TopK(W_e(x - b)) -> W_d z + b, with unit-norm
decoder rows and an auxiliary loss that lets dead latents learn the residual error.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from code_lm.data.prepare import EOS, load_tokenizer, read_rows
from code_lm.training.sft import load_model


class TopKSAE(nn.Module):
    def __init__(self, width, latents, k):
        super().__init__()
        self.k = k
        self.bias = nn.Parameter(torch.zeros(width))
        self.encoder = nn.Linear(width, latents)
        self.decoder = nn.Parameter(F.normalize(self.encoder.weight.detach().clone(), dim=1))
        nn.init.zeros_(self.encoder.bias)

    def preacts(self, x):
        return self.encoder(x - self.bias)

    def encode(self, x, k=None):
        top = self.preacts(x).topk(k or self.k, dim=-1)
        return torch.zeros(*x.shape[:-1], self.decoder.shape[0], device=x.device).scatter_(
            -1, top.indices, top.values.relu())

    def decode(self, z):
        return z @ self.decoder + self.bias

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def site(text):
    """A residual-stream site: block number l (after block l, 1-based) or 'loopK' (after loop iteration K)."""
    return int(text) if str(text).isdigit() else str(text)


def hook_site(model, where, fn):
    """Call fn(output) on the residual after `where`; a non-None return replaces the output.

    'loopK' is the output of the last recurrent block on its K-th application in one forward pass.
    """
    if isinstance(where, int):
        return [model.layers[where - 1].register_forward_hook(lambda m, i, o: fn(o))]
    k, calls = int(where.removeprefix("loop")), [0]

    def reset(module, args):
        calls[0] = 0

    def step(module, inputs, output):
        calls[0] += 1
        return fn(output) if calls[0] == k else None
    last = model.layers[model.prelude_layers + model.recurrent_layers - 1]
    return [model.register_forward_pre_hook(reset), last.register_forward_hook(step)]


def residual_hooks(model, sites, store):
    """Record the residual stream at each site into store[site]."""
    return [h for s in sites for h in hook_site(model, s, lambda o, s=s: store.__setitem__(s, o.detach()))]


def sequences(data, rollouts, tokenizer):
    """(tokens, first kept position, source) for every reference and every saved sample.

    References keep everything after the preamble that all prompts share (identical
    activations). Samples keep only their answer, since 8 samples share one prompt.
    """
    eos = tokenizer.token_to_id[EOS.encode()]
    refs = [r for split in ("train", "validation", "rl") for r in read_rows(Path(data) / f"{split}.jsonl")]
    prompts = [tokenizer.encode(r["prompt"]) for r in refs]
    shared = min(next((i for i, (a, b) in enumerate(zip(p, prompts[0])) if a != b), len(p)) for p in prompts)
    out = [(p + tokenizer.encode(r["answer"]) + [eos], shared, r["id"]) for p, r in zip(prompts, refs)]
    for path in sorted(Path(rollouts).glob("*.jsonl")):
        for r in read_rows(path):
            p = r["prompt_token_ids"]
            tail = [eos] if r["finish_reason"] == "eos" else []
            out.append((p + tokenizer.encode(r["completion"]) + tail, len(p) - 1, r["id"]))
    return out


@torch.inference_mode()
def collect(args):
    device = torch.device(args.device)
    model, _, _ = load_model(args.checkpoint, device)
    model.eval()
    tokenizer = load_tokenizer(args.tokenizer_dir)
    seqs = sequences(args.data, args.rollouts, tokenizer)
    total = sum(len(t) - start for t, start, _ in seqs)
    args.output.mkdir(parents=True, exist_ok=True)
    acts = {l: np.lib.format.open_memmap(args.output / f"layer{l}.npy", "w+", np.float16, (total, model.ln_final.d_model))
            for l in args.layers}
    tokens, index, offset, store = np.zeros(total, np.uint16), [], 0, {}
    hooks = residual_hooks(model, args.layers, store)
    eos = tokenizer.token_to_id[EOS.encode()]
    for b in range(0, len(seqs), args.batch_size):
        batch = seqs[b:b + args.batch_size]
        width = max(len(t) for t, _, _ in batch)
        ids = torch.full((len(batch), width), eos, dtype=torch.long)
        for i, (t, _, _) in enumerate(batch):
            ids[i, :len(t)] = torch.tensor(t)
        model(ids.to(device))
        for i, (t, start, name) in enumerate(batch):
            n = len(t) - start
            for l in args.layers:
                acts[l][offset:offset + n] = store[l][i, start:len(t)].float().cpu().numpy()
            tokens[offset:offset + n] = t[start:]
            index.append({"id": name, "offset": offset, "start": start, "length": len(t)})
            offset += n
        print(f"{min(b + args.batch_size, len(seqs))}/{len(seqs)} sequences", flush=True)
    for h in hooks:
        h.remove()
    np.save(args.output / "tokens.npy", tokens)
    (args.output / "index.json").write_text(json.dumps({"checkpoint": str(args.checkpoint), "layers": args.layers,
                                                        "tokens": total, "sequences": index}))


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # Several sites are pooled into one SAE; every listed site (trained or not) is scored separately.
    load = lambda s: np.load(args.acts / f"layer{s}.npy", mmap_mode="r")
    data = torch.from_numpy(np.concatenate([load(s) for s in args.layer]))
    held = torch.randperm(len(data))[:args.held_out]
    starts = np.cumsum([0] + [len(load(s)) for s in args.layer])
    probes = {s: data[held[(held >= lo) & (held < hi)]] for s, lo, hi in zip(args.layer, starts, starts[1:])}
    for s in args.score_sites:  # never trained on, so any rows will do
        x = load(s)
        probes[s] = torch.from_numpy(np.array(x[np.sort(np.random.default_rng(0).choice(len(x), args.held_out, replace=False))]))
    # Each site is scaled so that E||x||^2 = width (residual norms grow with depth); the factors are
    # stored and applied at use time, so one dictionary describes sites of different norm.
    norm = lambda x: (x.shape[1] / x.float().pow(2).sum(1).mean()).sqrt().item()
    scales = {s: norm(data[lo:hi][torch.randperm(hi - lo)[:65536]]) for s, lo, hi in zip(args.layer, starts, starts[1:])}
    scales |= {s: norm(probes[s]) for s in args.score_sites}
    row_scale = torch.cat([torch.full((hi - lo,), scales[s]) for s, lo, hi in zip(args.layer, starts, starts[1:])])
    sample_rows = torch.randperm(len(data))[:65536]
    sample = data[sample_rows].float() * row_scale[sample_rows, None]
    scale = scales[args.layer[0]]
    sae = TopKSAE(data.shape[1], args.latents, args.k).to(device)
    with torch.no_grad():
        sae.bias.copy_(sample.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=args.learning_rate)
    steps_since_fired = torch.zeros(args.latents, device=device)
    mask = torch.ones(len(data), dtype=torch.bool)
    mask[held] = False
    train_rows = mask.nonzero().squeeze(1)
    log = []
    for epoch in range(args.epochs):
        for b, rows in enumerate(train_rows[torch.randperm(len(train_rows))].split(args.batch_size)):
            x = data[rows].to(device).float() * row_scale[rows, None].to(device)
            recon, z = sae(x)
            err = x - recon
            loss = err.pow(2).sum(1).mean() / x.var(0).sum()
            steps_since_fired += 1
            steps_since_fired[(z > 0).any(0)] = 0
            dead = steps_since_fired > args.dead_steps
            if dead.any():  # AuxK: the top dead latents reconstruct the main model's error
                pre = sae.preacts(x).masked_fill(~dead, float("-inf"))
                top = pre.topk(min(args.aux_k, int(dead.sum())), dim=-1)
                z_aux = torch.zeros_like(pre).scatter_(-1, top.indices, top.values.relu())
                aux = (err.detach() - z_aux @ sae.decoder).pow(2).sum(1).mean() / err.detach().pow(2).sum(1).mean()
                loss = loss + args.aux_coefficient * torch.nan_to_num(aux)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Keep decoder rows unit-norm; drop the gradient component that would change their norm.
            with torch.no_grad():
                d = sae.decoder
                d.grad -= (d.grad * d).sum(1, keepdim=True) * d
            opt.step()
            with torch.no_grad():
                sae.decoder.copy_(F.normalize(sae.decoder, dim=1))
        metrics = {"epoch": epoch + 1, **evaluate(sae, data[held], row_scale[held, None], device),
                   **{f"{s}{'' if s in args.layer else ' (not trained)'}": evaluate(sae, x, scales[s], device)
                      ["variance_explained"] for s, x in probes.items()},
                   "dead_fraction": round((steps_since_fired > args.dead_steps).float().mean().item(), 4)}
        log.append(metrics)
        print(json.dumps(metrics), flush=True)
    torch.save({"state": sae.state_dict(), "scale": scale, "scales": scales, "layer": args.layer[0], "sites": args.layer, "latents": args.latents,
                "k": args.k, "acts": str(args.acts), "log": log}, args.output)


@torch.no_grad()
def evaluate(sae, held, scale, device):
    x = held.to(device).float() * (scale.to(device) if torch.is_tensor(scale) else scale)
    recon, z = sae(x)
    explained = 1 - (x - recon).pow(2).sum() / (x - x.mean(0)).pow(2).sum()
    return {"variance_explained": round(explained.item(), 4), "l0": round((z > 0).sum(1).float().mean().item(), 1)}


def load_sae(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(saved["state"]["bias"].shape[0], saved["latents"], saved["k"])
    sae.load_state_dict(saved["state"])
    return sae.to(device).eval(), saved


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--rollouts", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--layers", type=site, nargs="+", default=[6])
    c.add_argument("--data", type=Path, default=Path("data/bst"))
    c.add_argument("--tokenizer-dir", type=Path, default=Path("data/tokenizer"))
    c.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    c.add_argument("--batch-size", type=int, default=16)
    t = sub.add_parser("train")
    t.add_argument("--acts", type=Path, required=True)
    t.add_argument("--layer", type=site, nargs="+", required=True)
    t.add_argument("--score-sites", type=site, nargs="*", default=[])
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--latents", type=int, default=6144)
    t.add_argument("--k", type=int, default=32)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch-size", type=int, default=2048)
    t.add_argument("--learning-rate", type=float, default=5e-4)
    t.add_argument("--dead-steps", type=int, default=500)
    t.add_argument("--aux-k", type=int, default=256)
    t.add_argument("--aux-coefficient", type=float, default=1 / 32)
    t.add_argument("--held-out", type=int, default=20000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    collect(args) if args.command == "collect" else train(args)


if __name__ == "__main__":
    main()
