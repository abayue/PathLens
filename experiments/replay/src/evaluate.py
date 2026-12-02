"""Evaluate the five methods and three perturbation families in the manuscript."""
from array import array
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
from _pathlens_robustness import StressEngine, Tree

ROOT = Path(__file__).resolve().parents[1]
from pathlens_inputs import DATA, resolve
OLD = DATA / 'pathtree-supplement-5cases-20261029'
NATIVE_BASELINES = Path(__file__).resolve().parent
sys.path.insert(0, str(NATIVE_BASELINES))
from comparison_vf import VF

CASE_NAMES = ('as7713_20260407', 'dqe_verizon_20190624', 'newreal_20200331',
              'uztelecom_20240926', 'viettel_20200405')
HARD = ('AS-Rank', 'ProbLink', 'TopoScope')
SEEDS = (1729, 2718, 3141)
LEVELS = tuple(range(0, 51, 10))
SCORE_LEVELS = tuple(range(0, 26, 5))
DISPLAY = {'full': 'PathLens'}
CONFIG_ORDER = ('initial_threshold', 'missing_compensation_strength', 'missing_compensation_cap',
                'compensation_min_known', 'compensation_known_fraction', 'direct_threshold',
                'long_direct_threshold', 'long_min_connections', 'keep_tree_threshold')
EMPTY = np.empty(0, np.int32)
MASK64 = (1 << 64) - 1
METRICS = ('accuracy', 'false_positive_rate', 'false_negative_rate')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_cohort(case, cap):
    folder = OLD / 'cohorts' / case
    manifest = json.loads((folder / 'manifest.json').read_text())
    path_file = folder / 'paths.jsonl.gz'
    assert sha(path_file) == manifest['cohort_sha256'], case
    paths, offsets, asns = [], array('q', [0]), array('I')
    with gzip.open(path_file, 'rt') as stream:
        for line in stream:
            path = tuple(json.loads(line)['path'])
            paths.append(path)
            asns.extend(path)
            offsets.append(len(asns))
            if cap and len(paths) >= cap:
                break
    assert len(paths) == min(cap or manifest['unique_paths'], manifest['unique_paths']), case
    with np.load(folder / 'weights.npz') as w:
        positives = w['positive'][:len(paths)].astype(np.int64)
        negatives = w['negative'][:len(paths)].astype(np.int64)
    assert len(positives) == len(negatives) == len(paths)
    if not cap:
        assert int(positives.sum()) == manifest['positive_records']
        assert int(negatives.sum()) == manifest['negative_records']
    return folder, manifest, paths, np.asarray(asns), np.asarray(offsets), positives, negatives


def read_relations(file, method):
    rows = []
    with file.open() as stream:
        for line in stream:
            if not line.strip() or line.startswith('#'):
                continue
            a, b, rel = map(int, line.split('|')[:3])
            if rel == -1:
                code = 2
            elif rel == 0:
                code = 0
            elif rel == 1 and method in ('ProbLink', 'TopoScope'):
                code = 3
            else:
                raise ValueError(f'Unexpected relationship code in {method}: {rel}')
            rows.append((a, b, code))
    return np.asarray(rows, dtype=np.uint64)


def mix(x):
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9 & MASK64
    x = (x ^ (x >> 27)) * 0x94d049bb133111eb & MASK64
    return x ^ (x >> 31)


def deletion_ranks(rows, seed):
    a, b = rows[:,0], rows[:,1]
    x = (np.minimum(a,b) << np.uint64(32)) | np.maximum(a,b)
    x ^= np.uint64(mix(seed + 0x9e3779b97f4a7c15))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return x ^ (x >> np.uint64(31))


def metrics(flags, positive, negative):
    alert = np.asarray(flags, dtype=bool)
    tp, fp = int(positive[alert].sum()), int(negative[alert].sum())
    pn, nn = int(positive.sum()), int(negative.sum())
    fn, tn = pn-tp, nn-fp
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, accuracy=(tp+tn)/(pn+nn),
                false_positive_rate=fp/nn if nn else None, false_negative_rate=fn/pn if pn else None)


def legacy_metrics(case):
    previous = {}
    for file in (OLD/'runs/robustness').glob(case+'__*.json'):
        row = json.loads(file.read_text())
        key = ('PathLens' if row['method']=='PathTree' else row['method'],
               int(row['seed']), round(100*float(row['deletion_fraction'])))
        previous[key] = {k: row[k] for k in ('tp', 'fn', 'fp', 'tn')}
    return previous


def evaluate_case(case, cap=0):
    folder, manifest, paths, asns, offsets, positive, negative = read_cohort(case, cap)
    input_records = manifest['input_artifacts']
    input_files = {}
    for name, row in input_records.items():
        file = resolve(row['file'])
        assert sha(file) == row['sha256'], file
        input_files[name] = file
    gates_dict = json.loads((ROOT / 'results/joint_config.json').read_text())['thresholds']
    gates = [gates_dict[name] for name in CONFIG_ORDER]
    trees = [Tree(json.loads((ROOT/'models/full.json').read_text()))]
    frozen_probability = StressEngine(str(input_files['PathTree']))
    comparator_probability = StressEngine(str(input_files['PathProb']))
    relations = {name: read_relations(input_files[name], name) for name in HARD}
    source_flags = {name: VF(relations[name].tolist()).predict(paths) for name in HARD}
    source_flags['PathProb'], _ = comparator_probability.pathprob(asns, offsets, EMPTY, 0.)
    original, states = frozen_probability.evaluate(asns, offsets, gates, trees)
    source_flags['PathTree'] = original[:, 0]
    for name, flags in source_flags.items():
        prior = np.fromfile(folder/(name+'.baseline.flags'), dtype=np.uint8, count=len(paths))
        differing = np.flatnonzero(prior != flags)
        assert not differing.size, (case, name, 'baseline flag mismatch', differing[:10].tolist())
    print(case, 'all five baseline predictions match', len(paths), flush=True)

    rows = []
    parity_checks = 0
    legacy = legacy_metrics(case) if not cap else {}
    records = {}
    selections = {'candidate_states': states}
    chosen_summary = {}
    candidates = int((states==2).sum())

    def record(family, scope, level, seed, name, flags, mode='evaluated',
               applied=None, actual_delete_fraction=None):
        key = (family, scope, level, seed, name)
        assert key not in records, (case, key)
        result = dict(case=case, family=family, scope=scope, level=level/100, level_int=level,
                      seed=seed, method=DISPLAY.get(name, name), mode=mode, paths=len(paths),
                      applied_paths=applied, achieved_deleted_fraction=actual_delete_fraction,
                      **metrics(flags, positive, negative))
        records[key] = result
        rows.append(result)
        return result

    def zero(family):
        record(family, 'comparison', 0, 0, 'full', original[:, 0], 'unperturbed')
        for name in ('PathProb', *HARD):
            record(family, 'comparison', 0, 0, name, source_flags[name], 'unperturbed')

    levels = LEVELS[1:2] if cap else LEVELS[1:]
    seeds = SEEDS[:1] if cap else SEEDS
    score_levels = SCORE_LEVELS[1:2] if cap else SCORE_LEVELS[1:]

    for family, sharper in (('probability_toward', False), ('probability_away', True)):
        zero(family)
        for level in levels:
            lens = frozen_probability.mixed(level/100, sharper)
            pp = comparator_probability.mixed(level/100, sharper)
            all_flags, _ = lens.evaluate(asns, offsets, gates, trees)
            record(family, 'comparison', level, 0, 'full', all_flags[:,0])
            flags, _ = pp.pathprob(asns, offsets, EMPTY, 0.)
            record(family, 'comparison', level, 0, 'PathProb', flags)
            for name in HARD:
                record(family, 'comparison', level, 0, name, source_flags[name], 'fixed_hard_relationship_reference')
        print(case, family, 'complete', flush=True)

    zero('deletion')
    for seed in seeds:
        ranks = {name: deletion_ranks(relations[name], seed) for name in HARD}
        for level in levels:
            fraction = level/100
            lens, lens_deleted = frozen_probability.deleted(seed, fraction)
            pp, pp_deleted = comparator_probability.deleted(seed, fraction)
            all_flags, _ = lens.evaluate(asns, offsets, gates, trees)
            compared = [record('deletion', 'comparison', level, seed, 'full', all_flags[:,0],
                               actual_delete_fraction=lens_deleted)]
            flags, _ = pp.pathprob(asns, offsets, EMPTY, 0.)
            compared.append(record('deletion', 'comparison', level, seed, 'PathProb', flags,
                                   actual_delete_fraction=pp_deleted))
            limit = int(fraction * (1 << 64))
            for name in HARD:
                keep = ranks[name] >= np.uint64(limit)
                flags = VF(relations[name][keep].tolist()).predict(paths)
                compared.append(record('deletion', 'comparison', level, seed, name, flags,
                                       actual_delete_fraction=float((~keep).mean())))
            if legacy and level in (10, 30, 50):
                for row in compared:
                    expected = legacy[(row['method'], seed, level)]
                    assert {k:row[k] for k in expected} == expected, (case, row['method'], seed, level)
                    parity_checks += 1
        print(case, 'deletion seed', seed, 'complete', flush=True)

    for family in ('score_down','score_up'):
        zero(family)
    for seed in seeds:
        shared = frozen_probability.choose_triplets(asns, offsets, states, seed, comparator_probability)
        shared_count = int(np.count_nonzero(shared>=0))
        selections[f'shared_{seed}'] = shared
        chosen_summary[seed] = dict(candidates=candidates, jointly_evaluable=shared_count)
        zero_shift = frozen_probability.shifted(asns, offsets, states, shared, 0., gates[8], trees)
        assert np.array_equal(zero_shift[:, 0], original[:, 0])
        flags, applied = comparator_probability.pathprob(asns, offsets, shared, 0.)
        assert applied == shared_count and np.array_equal(flags,source_flags['PathProb'])
        for family, sign in (('score_down',-1),('score_up',1)):
            for level in score_levels:
                delta = sign*level/100
                lens = frozen_probability.shifted(asns, offsets, states, shared, delta, gates[8], trees)[:, 0]
                pp, applied = comparator_probability.pathprob(asns, offsets, shared, delta)
                assert applied == shared_count
                record(family, 'comparison', level, seed, 'full', lens, applied=shared_count)
                record(family, 'comparison', level, seed, 'PathProb', pp, applied=shared_count)
                for name in HARD:
                    record(family, 'comparison', level, seed, name, source_flags[name], 'fixed_no_score_reference')
        print(case, 'both local-score directions seed', seed, 'complete', flush=True)

    if not cap:
        assert parity_checks == 45, (case, parity_checks)
        np.savez_compressed(ROOT/'results'/f'{case}_triplet_selection.npz', **selections)
        dump(ROOT/'results'/f'{case}.json',
             dict(case=case, baseline_parity=True, prior_deletion_parity_conditions=parity_checks,
                  path_sha256=manifest['cohort_sha256'], weight_sha256=sha(folder/'weights.npz'),
                  input_hashes={k:v['sha256'] for k,v in input_records.items()},
                  score_selection=chosen_summary, rows=rows))
    print(case, 'finished', len(rows), 'rows, candidate selection', chosen_summary, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.smoke:
        evaluate_case(CASE_NAMES[0], 10000)
        return
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups = list(pool.map(evaluate_case, CASE_NAMES))
    results = [row for group in groups for row in group]
    assert len(results) == len({(r['case'], r['family'], r['scope'], r['level'], r['seed'], r['method']) for r in results})
    assert len(results) == 5 * (2*6*5 + 3*(1+5*3)*5)
    with (ROOT/'results/per_seed.csv').open('w', newline='', encoding='utf-8-sig') as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    dump(ROOT/'results/evaluation_complete.json',
         dict(cases=CASE_NAMES, rows=len(results), deletion_and_position_seeds=SEEDS,
              relationship_levels=LEVELS, score_levels=SCORE_LEVELS, model_thresholds_fixed=True,
              case_weighting='observation counts within each case, equal weight across cases',
              probability_hard_models='argmax of transformed one-hot relationships yields identical labels',
              score_hard_models='fixed categorical reference, no local-score input',
              score_selection='PathLens candidates fixed; compare scoring methods at jointly evaluable triplets'))
    print('ALL EVALUATIONS COMPLETE', len(results), flush=True)


if __name__ == '__main__':
    main()
