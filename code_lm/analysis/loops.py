"""Loop models: where a decision feature appears across loop iterations, and whether iteration 2 repairs it.

    python -m code_lm.analysis.loops --sae POOLED.pt --checkpoints SFT.pt RL.pt --output OUT.json

Uses an SAE trained on the residuals after iterations 1 and 2 (sites loop1, loop2). Teacher forcing on
trusted references only; nothing is generated or executed.
"""
import argparse
import json
from pathlib import Path

import torch

from code_lm.analysis.features import (BOUNDS, contrast_pairs, decision_probe, holdout_bound_items, pair_difference,
                                       rank_latents, taught_specs)
from code_lm.analysis.sae import load_sae
from code_lm.data.prepare import load_tokenizer
from code_lm.training.sft import load_model


def summary(items, z1, z2, lp, side, K):
    idx = [i for i, it in enumerate(items) if (it['a'] is False) == side]
    if not idx:
        return None
    a, b = z1[idx, K], z2[idx, K]
    return {'n': len(idx), 'z_loop1': round(a.mean().item(), 2), 'z_loop2': round(b.mean().item(), 2),
            'off_loop1(z<1)': round((a < 1).float().mean().item(), 2), 'off_loop2(z<1)': round((b < 1).float().mean().item(), 2),
            'P(correct)': round(lp[idx, 0].exp().mean().item(), 3)}


@torch.no_grad()
def shared_latents(sae, scales, acts, device, tokens=50000, seed=0):
    """How often each latent fires after iteration 1 and after iteration 2, on the same random tokens."""
    import numpy as np
    x = {s: np.load(acts / f"layer{s}.npy", mmap_mode="r") for s in ("loop1", "loop2")}
    rows = np.sort(np.random.default_rng(seed).choice(len(x["loop1"]), tokens, replace=False))
    freq = {s: sum((sae.encode(torch.from_numpy(np.array(x[s][rows[b:b + 4096]])).to(device).float() * scales[s]) > 0)
                   .float().sum(0) for b in range(0, tokens, 4096)) / tokens for s in x}
    alive = lambda f: f > 1e-3  # fires on more than 1 token in 1,000
    one, two = alive(freq["loop1"]), alive(freq["loop2"])
    both = one & two
    ratio = (freq["loop1"][both] / freq["loop2"][both]).log2().abs()
    return both, {"alive_tokens": tokens, "loop1_only": int((one & ~two).sum()), "loop2_only": int((two & ~one).sum()),
            "both": int(both.sum()), "both_within_2x_frequency": int((ratio < 1).sum()),
            "share_of_codes_on_loop1_only_latents": round((freq["loop1"][one & ~two].sum() / freq["loop1"].sum()).item(), 3),
            "share_of_codes_on_loop2_only_latents": round((freq["loop2"][two & ~one].sum() / freq["loop2"].sum()).item(), 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sae", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/bst"))
    p.add_argument("--acts", type=Path, help="loop1/loop2 activations, for the shared-latent count")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    dev = torch.device(args.device)
    tok = load_tokenizer(Path("data/tokenizer"))
    sae, sv = load_sae(args.sae, dev)
    S = sv["scales"]
    pairs = contrast_pairs(taught_specs(), tok)
    taught = [q for q in pairs if q['field'] in BOUNDS]
    hold = holdout_bound_items(tok, args.data)
    models = {c.stem: load_model(c, dev)[0].eval() for c in args.checkpoints}
    report = {}
    if args.acts:  # Experiment 1: are the two iterations described by the same latents?
        both, report['shared_latents'] = shared_latents(sae, S, args.acts, dev)
        print('shared latents', report['shared_latents'], flush=True)

    # Experiment 2a: rank latents at loop2 on the SFT model, as for Base at layer 10.
    first = next(iter(models.values()))
    z2, _ = decision_probe(first, pairs, 'loop2', sae, S, dev)
    ranking = rank_latents(z2, pairs)
    report['ranking'] = {k: ranking[k] for k in ranking if k.split('=')[0] in BOUNDS}
    K = ranking['lower_closed=false']['latents'][0]['latent']
    V = z2[[i for i, q in enumerate(pairs) if q['field'] in BOUNDS and q['a'] is False], K].mean().item()  # typical 'on' value
    print('strict-comparison latent at loop2:', K, 'typical value', round(V, 2), flush=True)

    # Experiment 2b: the feature after each iteration, by model, split, bound and side.
    report['by_iteration'] = {}
    for m, model in models.items():
        for name, items in (('taught', taught), ('holdout', hold)):
            z1, _ = decision_probe(model, items, 'loop1', sae, S, dev)
            z2, lp = decision_probe(model, items, 'loop2', sae, S, dev)
            for field in BOUNDS:
                sub = [i for i, it in enumerate(items) if it['field'] == field]
                if not sub:
                    continue
                its = [items[i] for i in sub]
                for side in (True, False):
                    r = summary(its, z1[sub], z2[sub], lp[sub], side, K)
                    if r:
                        key = f'{m} {name} {field} {"strict" if side else "non-strict"}'
                        report['by_iteration'][key] = r
                        print(key, r, flush=True)

    # Experiment 3: edit after iteration 1 and read after iteration 2; edit after iteration 2 as the control.
    report['repair'] = {}
    for m, model in models.items():
        for name, items in (('taught', taught), ('holdout', hold)):
            strict = [it for it in items if it['a'] is False]
            non = [it for it in items if it['a'] is True]
            for tag, its, value in (('ablate on strict', strict, 0.0), ('inject on non-strict', non, V)):
                row = {}
                for where in ('none', 'loop1', 'loop2'):
                    z, lp = (decision_probe(model, its, 'loop2', sae, S, dev) if where == 'none' else
                             decision_probe(model, its, where, sae, S, dev, {K: value}, read='loop2'))
                    row[where] = {'z_loop2': round(z[:, K].mean().item(), 2), 'P(correct)': round(lp[:, 0].exp().mean().item(), 3)}
                key = f'{m} {name} {tag}'
                report['repair'][key] = row
                print(key, row, flush=True)
    # Check 1: does the residual after iteration 1 already differ between paired specs? (No SAE involved.)
    report['pair_difference'] = {}
    for m, model in models.items():
        for where in (2, 'loop1', 'loop2', 11, 12):
            row = report['pair_difference'][f'{m} {where}'] = pair_difference(model, taught, where, dev)
            print('pair difference', m, where, row, flush=True)

    # Check 2: how much of an injection after iteration 1 survives iteration 2, for K and for random latents
    # that fire after both iterations. Retention = (z after iteration 2 with injection - without) / injected value.
    if args.acts:
        non = [q for q in taught if q['a'] is True]
        candidates = [k for k in both.nonzero().squeeze(1).tolist() if k != K]
        chosen = [K] + [candidates[i] for i in torch.randperm(len(candidates), generator=torch.Generator().manual_seed(0))[:20]]
        report['retention'] = {}
        for m, model in models.items():
            base, _ = decision_probe(model, non, 'loop2', sae, S, dev)
            kept = {}
            for k in chosen:
                z, _ = decision_probe(model, non, 'loop1', sae, S, dev, {k: V}, read='loop2')
                kept[k] = round(((z[:, k] - base[:, k]).mean() / V).item(), 3)
            others = torch.tensor([v for k, v in kept.items() if k != K])
            report['retention'][m] = {'strict_latent': kept[K], 'random_mean': round(others.mean().item(), 3),
                                      'random_min': round(others.min().item(), 3), 'random_max': round(others.max().item(), 3),
                                      'random_below_strict': int((others < kept[K]).sum()), 'random': len(others), 'all': kept}
            print('retention', m, {k: v for k, v in report['retention'][m].items() if k != 'all'}, flush=True)
    report['latent'], report['inject_value'] = K, V
    args.output.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == "__main__":
    main()
