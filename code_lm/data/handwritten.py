"""A small test set written by hand, outside the generator: classic BST exercises from LeetCode and
GeeksforGeeks, translated into our specification format with their own function and parameter names,
plus multi-condition variants of them.

    python -m code_lm.data.handwritten --output data/handwritten

Every expected value below was worked out by hand. The build checks it against the generator's
independent oracle (tasks.expected), runs each reference against its tests, and checks that a
function returning None fails. Only our own references are executed.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

from code_lm.data import bst_tasks as tasks
from code_lm.data.bst_dataset import passes, render, signature

SPLIT = 'test_handwritten'
A = [10, 5, 15, 3, 7, 18]                # LeetCode 938, example 1: [10,5,15,3,7,null,18]
B = [10, 5, 15, 3, 7, 13, 18, 1, 6]      # LeetCode 938, example 2: [10,5,15,3,7,13,18,1,null,6]
N = [-4, -9, 2, -1, 7, -6]               # negative keys
E, S = [], [4]                           # empty tree, single node
RANGE = {'family': None, 'lower_closed': True, 'upper_closed': True, 'parity': 'any'}

# (key, source, function name, parameters, spec, [(tree, args, expected)])
PROBLEMS = [
    ('C1', 'LeetCode 938 Range Sum of BST', 'rangeSumBST', 'root, low, high',
     {**RANGE, 'family': 'range_sum', 'transform': 'identity'},
     [(A, [7, 15], 32), (B, [6, 10], 23), (E, [0, 100], 0), (S, [4, 4], 4), (S, [5, 9], 0),
      (A, [16, 17], 0), (N, [-6, 2], -9), (B, [0, 100], 78)]),
    ('C2', 'LeetCode 701 Insert into a Binary Search Tree', 'insertIntoBST', 'root, val',
     {'family': 'insert', 'report_added': False},
     [(A, [4], None), (A, [20], None), (E, [5], None), (S, [1], None), (B, [11], None), (N, [0], None),
      (A, [7], None)]),
    ('C3', 'LeetCode 700 Search in a Binary Search Tree (returns a bool)', 'searchBST', 'root, val',
     {'family': 'search', 'present': True},
     [(A, [7], True), (A, [8], False), (E, [1], False), (S, [4], True), (B, [1], True), (N, [-6], True),
      (N, [6], False), (B, [19], False)]),
    ('C4', 'GeeksforGeeks Floor in BST', 'floorInBST', 'root, x',
     {'family': 'neighbor', 'direction': 'below', 'inclusive': True, 'missing': -1},
     [(A, [8], 7), (A, [10], 10), (A, [2], -1), (A, [100], 18), (E, [5], -1), (S, [4], 4), (S, [3], -1),
      (N, [-5], -6), (N, [0], -1)]),
    ('C5', 'GeeksforGeeks Ceil in BST', 'findCeil', 'root, x',
     {'family': 'neighbor', 'direction': 'above', 'inclusive': True, 'missing': -1},
     [(A, [8], 10), (A, [15], 15), (A, [19], -1), (A, [0], 3), (E, [1], -1), (S, [4], 4), (S, [5], -1),
      (N, [-5], -4), (N, [3], 7)]),
    ('C6', 'GeeksforGeeks Inorder Successor in BST', 'inorderSuccessor', 'root, x',
     {'family': 'neighbor', 'direction': 'above', 'inclusive': False, 'missing': -1},
     [(A, [7], 10), (A, [10], 15), (A, [18], -1), (A, [1], 3), (E, [0], -1), (S, [4], -1), (S, [3], 4),
      (B, [6], 7), (N, [-1], 2)]),
    ('C7', 'GeeksforGeeks Inorder Predecessor in BST', 'inorderPredecessor', 'root, x',
     {'family': 'neighbor', 'direction': 'below', 'inclusive': False, 'missing': -1},
     [(A, [7], 5), (A, [3], -1), (A, [11], 10), (A, [100], 18), (E, [0], -1), (S, [4], -1), (S, [5], 4),
      (B, [13], 10), (N, [-4], -6)]),
    ('C8', 'GeeksforGeeks Count BST nodes that lie in a given range', 'getCount', 'root, l, h',
     {**RANGE, 'family': 'range_count'},
     [(A, [5, 15], 4), (B, [6, 10], 3), (E, [1, 2], 0), (S, [4, 4], 1), (A, [11, 14], 0), (B, [0, 20], 9),
      (N, [-9, -1], 4), (N, [-5, 5], 3)]),
    ('C9', 'GeeksforGeeks Print BST elements in given range', 'printNearNodes', 'root, low, high',
     {**RANGE, 'family': 'range_values', 'descending': False},
     [(A, [5, 15], [5, 7, 10, 15]), (B, [2, 6], [3, 5, 6]), (E, [0, 9], []), (S, [4, 4], [4]), (A, [11, 14], []),
      (N, [-7, 3], [-6, -4, -1, 2]), (B, [18, 30], [18]), (B, [-5, 1], [1])]),
    ('C10', 'GeeksforGeeks Minimum element in BST', 'minValue', 'root',
     {'family': 'extreme', 'maximum': False, 'empty': -1},
     [(A, [], 3), (B, [], 1), (E, [], -1), (S, [], 4), (N, [], -9), ([5, 4, 3, 2, 1], [], 1), ([1, 2, 3], [], 1)]),
    ('V1', 'LeetCode 938, odd keys strictly inside', 'oddRangeSum', 'root, low, high',
     {**RANGE, 'family': 'range_sum', 'lower_closed': False, 'upper_closed': False, 'parity': 'odd',
      'transform': 'identity'},
     [(A, [3, 15], 12), (B, [1, 13], 15), (E, [0, 10], 0), (S, [3, 5], 0), (A, [5, 7], 0), (N, [-10, 10], -3),
      (N, [-9, 7], -1), (B, [0, 100], 44)]),
    ('V2', 'LeetCode 938, squares of even keys in [low, high)', 'evenSquareSum', 'root, low, high',
     {**RANGE, 'family': 'range_sum', 'upper_closed': False, 'parity': 'even', 'transform': 'square'},
     [(A, [5, 18], 100), (B, [6, 18], 136), (E, [0, 5], 0), (S, [4, 5], 16), (S, [3, 4], 0), (N, [-6, 2], 52),
      (A, [10, 10], 0), (B, [0, 100], 460)]),
    ('V3', 'LeetCode 938, absolute values of even keys', 'evenAbsSum', 'root, low, high',
     {**RANGE, 'family': 'range_sum', 'parity': 'even', 'transform': 'absolute'},
     [(N, [-9, 7], 12), (N, [-4, -4], 4), (A, [5, 10], 10), (B, [6, 18], 34), (E, [1, 3], 0), (S, [4, 4], 4),
      (S, [0, 3], 0), (N, [0, 7], 2)]),
    ('V4', 'GeeksforGeeks range count, odd keys in [l, h)', 'countOdd', 'root, l, h',
     {**RANGE, 'family': 'range_count', 'upper_closed': False, 'parity': 'odd'},
     [(A, [3, 7], 2), (A, [7, 7], 0), (B, [1, 15], 5), (E, [0, 5], 0), (S, [4, 5], 0), (N, [-9, -1], 1),
      (N, [-10, 10], 3), (B, [16, 100], 0)]),
    ('V5', 'GeeksforGeeks range count, even keys strictly inside', 'countEvenStrict', 'root, l, h',
     {**RANGE, 'family': 'range_count', 'lower_closed': False, 'upper_closed': False, 'parity': 'even'},
     [(A, [5, 15], 1), (B, [5, 18], 2), (E, [0, 1], 0), (S, [3, 5], 1), (S, [4, 4], 0), (N, [-9, 7], 3),
      (A, [9, 11], 1), (B, [6, 10], 0)]),
    ('V6', 'GeeksforGeeks range keys, strictly inside', 'keysStrictlyBetween', 'root, low, high',
     {**RANGE, 'family': 'range_values', 'lower_closed': False, 'upper_closed': False, 'descending': False},
     [(A, [5, 15], [7, 10]), (B, [1, 7], [3, 5, 6]), (E, [0, 10], []), (S, [3, 5], [4]), (S, [4, 9], []),
      (N, [-9, 2], [-6, -4, -1]), (A, [3, 18], [5, 7, 10, 15]), (B, [10, 13], [])]),
    ('V7', 'GeeksforGeeks range keys, odd keys in descending order', 'oddKeysDescending', 'root, low, high',
     {**RANGE, 'family': 'range_values', 'parity': 'odd', 'descending': True},
     [(A, [3, 15], [15, 7, 5, 3]), (B, [1, 7], [7, 5, 3, 1]), (E, [0, 9], []), (S, [4, 4], []),
      (N, [-9, 7], [7, -1, -9]), (A, [10, 10], []), (B, [13, 13], [13]), (N, [-1, -1], [-1])]),
    ('V8', 'LeetCode 701, insert a list in sorted order and count the new keys', 'insertAllSorted', 'root, vals',
     {'family': 'insert_many', 'order': 'sorted', 'report_added': True},
     [(A, [[4, 1, 20]], 3), (A, [[7, 7, 8]], 1), (E, [[3, 1, 2]], 3), (E, [[]], 0), (S, [[4]], 0),
      (B, [[0, 19, 6]], 2), (N, [[-2, -2, 3]], 2), (S, [[5, 3]], 2)]),
]


def renamed(code, spec, params):
    """Swap the generator's parameter names for the problem's own, as whole words."""
    for old, new in zip(tasks.ARGS[spec['family']].split(', '), params.split(', ')):
        code = re.sub(rf'\b{old}\b', new, code)
    return code


def build(output):
    rows, suites, checks = [], {}, []
    for key, source, name, params, spec, written in PROBLEMS:
        cases = []
        for values, args, value in written:
            oracle = tasks.expected(spec, values, args)
            if spec['family'] in ('insert', 'insert_many'):  # tree shapes from the oracle, counts by hand
                if value is not None and value != oracle['added']:
                    raise ValueError(f'{key} {values} {args}: wrote {value}, oracle says {oracle["added"]}')
            elif value != oracle:
                raise ValueError(f'{key} {values} {args}: wrote {value!r}, oracle says {oracle!r}')
            cases.append({'values': values, 'args': args, 'expected': oracle})
        tests = tasks.test_source(spec, 'validation', name, explicit_cases=cases)  # calls positionally
        suite_id = hashlib.sha256(tests.encode()).hexdigest()
        suites[suite_id] = {'tests': tests, 'expected_tests': len(cases)}
        answer = renamed(tasks.reference(spec, 0, name), spec, params)
        prompt = render(spec, name).replace(f'def {name}({tasks.ARGS[spec["family"]]}):', f'def {name}({params}):')
        assert f'def {name}({params}):' in prompt
        negative = f'def {name}({params}):\n    return None\n'
        if not passes(answer, tests) or passes(negative, tests):
            raise ValueError(f'{key}: the reference must pass and the negative control must fail')
        spec_id = hashlib.sha256(signature(spec).encode()).hexdigest()[:16]
        rows.append({'id': f'{SPLIT}-{key}', 'group_id': f'{SPLIT}:{key}', 'split': SPLIT, 'family': spec['family'],
                     'basic_contract': key, 'spec_id': spec_id, 'spec': spec, 'entry_point': name, 'source': source,
                     'prompt': prompt, 'answer': answer, 'suite_id': suite_id})
        checks.append(len(cases))
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{SPLIT}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (output / 'suites.json').write_text(json.dumps(suites, indent=1) + '\n')
    print(f'{len(rows)} tasks, {sum(checks)} hand-checked cases; every reference passes and every negative control fails')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('data/handwritten'))
    build(p.parse_args().output)


if __name__ == '__main__':
    main()
