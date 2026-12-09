"""Attribute failed answers to one ignored specification field; model code runs only in the sandbox.

A failed answer that passes the complete tests of a neighbouring specification (same operation,
exactly one field changed) is attributed to that field: the model wrote the neighbour instead.
Failed answers on test_seen_renamed are also checked, as text, for the original parameter names.
Two phases, like evaluate.py:

    python -m code_lm.evaluation.diagnose --generations G --scores S --export-jobs jobs.json
    python -m code_lm.evaluation.diagnose --generations G --scores S --sandbox-results R --output O
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from code_lm.data import bst_tasks as tasks
from code_lm.data.bst_dataset import FIELD_NAMES, RENAMED, arguments, signature
from code_lm.data.prepare import read_rows
from code_lm.evaluation.grader import build_jobs, summarize

SEED = 360950  # neighbour suites use their own cases


def neighbours(spec, universe):
    """(field, neighbour spec) for every known spec that differs from spec in exactly one field."""
    for other in universe:
        changed = [k for k in spec if other.get(k) != spec[k]]
        if other['family'] == spec['family'] and len(changed) == 1:
            yield changed[0], other


def diagnostic_rows(data, generations, outcomes):
    """One grading row per (failed answer, neighbour spec), with a freshly generated neighbour suite."""
    rows = {r['id']: r for p in sorted(Path(data).glob('*.jsonl')) for r in read_rows(p)}
    universe = list({signature(r['spec']): r['spec'] for r in rows.values()}.values())
    found = {g['id']: g for g in generations}
    diag, gens, suites = [], [], {}
    for outcome in outcomes:
        if outcome['correct']:
            continue
        generated = found[outcome['id']]
        row = rows[generated.get('source_id', generated['id'])]
        for field, spec in neighbours(row['spec'], universe):
            test = tasks.test_source(spec, 'validation', row['entry_point'], SEED)
            suite_id = hashlib.sha256(test.encode()).hexdigest()
            suites[suite_id] = {'tests': test, 'expected_tests': len(tasks.cases(spec, 'validation', SEED))}
            key = f'{generated["id"]}|{field}={spec[field]!r}'
            diag.append({**row, 'id': key, 'source_id': generated['id'], 'suite_id': suite_id,
                         'answer': tasks.reference(spec, 0, row['entry_point']),
                         'diagnosis': {'field': FIELD_NAMES.get(field, field), 'stated': row['spec'][field],
                                       'written': spec[field]}})
            gens.append({**generated, 'id': key})
    return diag, gens, suites


def old_names(row, completion):
    """Original parameter names that a renamed task's answer still uses as identifiers."""
    return sorted(a for a in arguments(row['spec']).split(', ')
                  if RENAMED.get(a, a) != a and re.search(rf'\b{a}\b', completion))


def attribute(diag, outcomes, failed):
    """Summarize which field each failed answer ignored; several matches are counted for each field."""
    passed = {o['id'] for o in outcomes if o['correct']}
    matches = defaultdict(list)
    for row in diag:
        if row['id'] in passed:
            matches[row['source_id']].append(row)
    by_field, by_split = Counter(), defaultdict(Counter)
    for outcome in failed:
        found = matches.get(outcome['id'], [])
        by_split[outcome['split']]['explained' if found else 'unexplained'] += 1
        for row in found:
            d = row['diagnosis']
            by_field[f"{row['family']}: {d['field']} = {d['stated']!r} written as {d['written']!r}"] += 1
    return {'failed': len(failed), 'explained': sum(c['explained'] for c in by_split.values()),
            'by_split': {s: dict(c) for s, c in sorted(by_split.items())},
            'by_field': dict(by_field.most_common()),
            'answers': {o['id']: [r['diagnosis'] for r in matches.get(o['id'], [])] for o in failed}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path('data/bst'), help='Dataset directory (all splits)')
    parser.add_argument('--generations', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True, help='evaluate.py output for these generations')
    parser.add_argument('--output', type=Path, default=Path('runs/diagnosis.json'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--export-jobs', type=Path)
    mode.add_argument('--sandbox-results', type=Path)
    args = parser.parse_args()
    outcomes = json.loads(args.scores.read_text())['outcomes']
    diag, gens, suites = diagnostic_rows(args.data, list(read_rows(args.generations)), outcomes)
    if not diag:
        raise ValueError('No failed answers with a neighbouring specification')
    jobs, candidates = build_jobs(diag, suites, gens)
    if args.export_jobs:
        with args.export_jobs.open('x') as stream:
            json.dump(jobs, stream)
        print(f'Exported {len(jobs)} diagnostic jobs for {len({r["source_id"] for r in diag})} failed answers')
        return
    text = args.sandbox_results.read_text()
    results = json.loads(text) if text.lstrip().startswith('[') else [json.loads(line) for line in text.splitlines()]
    graded = summarize(jobs, candidates, results)['outcomes']
    failed = [o for o in outcomes if not o['correct']]
    summary = attribute(diag, graded, failed)
    rows = {r['id']: r for r in read_rows(args.data / 'test_seen_renamed.jsonl')}
    found = {g['id']: g for g in read_rows(args.generations)}
    renamed = [found[o['id']] for o in failed if o['split'] == 'test_seen_renamed']
    summary['renamed_failures'] = {'failed': len(renamed), 'old_parameter_names':
                                   sum(bool(old_names(rows[g['source_id']], g['completion'])) for g in renamed)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('failed', 'explained', 'by_split', 'renamed_failures')}, indent=2))


if __name__ == '__main__':
    main()
