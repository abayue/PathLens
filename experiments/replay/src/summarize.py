"""Aggregate the five experiment events with the paper weighting rule."""
from collections import defaultdict
import csv
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
METRICS = ('accuracy', 'false_positive_rate', 'false_negative_rate')

def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(row, values, seeds):
    base = {k: row[k] for k in ('case','family','scope','level','method','mode')}
    base['n_seeds'] = len(seeds)
    for metric in METRICS:
        x = [float(v[metric]) for v in values]
        base[metric] = statistics.mean(x)
        base[metric+'_min'] = min(x)
        base[metric+'_max'] = max(x)
    return base


def summarize():
    with (RESULTS/'per_seed.csv').open(encoding='utf-8-sig') as stream:
        seed_rows = list(csv.DictReader(stream))
    by_case = defaultdict(list)
    for row in seed_rows:
        row['level'] = float(row['level'])
        row['seed'] = int(row['seed'])
        by_case[(row['case'],row['family'],row['scope'],row['level'],row['method'])].append(row)
    event = [summary(rows[0], rows, {r['seed'] for r in rows}) for rows in by_case.values()]

    # Aggregate the five case means and build seed-wise ranges with paired seeds.
    by_condition = defaultdict(list)
    for row in event:
        by_condition[(row['family'],row['scope'],row['level'],row['method'])].append(row)
    macro = []
    for key, case_rows in by_condition.items():
        assert len(case_rows) == 5
        rows = [r for c in case_rows for r in by_case[(c['case'], *key)]]
        by_seed = defaultdict(list)
        for row in rows:
            by_seed[row['seed']].append(row)
        assert all(len(group)==5 for group in by_seed.values())
        seed_means = [{m:statistics.mean(float(r[m]) for r in group) for m in METRICS}
                      for group in by_seed.values()]
        base = summary({**case_rows[0], 'case':'macro'}, seed_means, set(by_seed))
        for metric in METRICS:
            assert abs(base[metric]-statistics.mean(r[metric] for r in case_rows)) < 1e-12
        macro.append(base)

    def add_deltas(rows):
        lookup = {(r['case'],r['family'],r['scope'],r['method']):r for r in rows if r['level']==0}
        for row in rows:
            base = lookup[(row['case'],row['family'],row['scope'],row['method'])]
            for metric in METRICS:
                row['delta_'+metric+'_pp'] = (row[metric]-base[metric])*100

    add_deltas(event)
    add_deltas(macro)
    assert len(event) == 5*150 and len(macro) == 150
    save_csv(RESULTS/'per_case.csv', event)
    save_csv(RESULTS/'macro.csv', macro)
    return event + macro



if __name__ == '__main__':
    summarize()
