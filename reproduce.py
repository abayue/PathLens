"""Run the artifact for PathLens: BGP Route Leak Detection Using Path Features."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parent
EXP = ROOT/'experiments'
REFERENCE = ROOT/'data/stats'
sys.path.insert(0, str(EXP))
from fetch_data import digest, prepare

CASES = ('dqe_verizon_20190624', 'newreal_20200331', 'viettel_20200405',
         'uztelecom_20240926', 'as7713_20260407')
METHODS = ('PathLens', 'PathProb', 'AS-Rank', 'ProbLink', 'TopoScope')
METRICS = ('accuracy', 'false_positive_rate', 'false_negative_rate')
FIGURES = {'E1': (7, 8), 'E2': (9,), 'E3': (3, 5),
           'E4': (11,), 'E5': (12,), 'E6': (13,), 'E7': (10,)}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def csv_rows(path):
    with path.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def tables(output, stats):
    target = output/'tables'
    target.mkdir(exist_ok=True)
    for number in (1, 2):
        name = f'table{number}.csv'
        shutil.copyfile(REFERENCE/name, target/name)
    baseline = {(r['case'], r['method']): r for r in csv_rows(stats/'per_case.csv')
                if r['family']=='deletion' and r['scope']=='comparison' and float(r['level'])==0}
    table3 = target/'table3.csv'
    with table3.open('w', encoding='utf-8', newline='') as table:
        writer = csv.writer(table)
        writer.writerow(['method', *(f'{c}:{m}' for c in CASES for m in METRICS)])
        for method in METHODS:
            writer.writerow([method, *(f'{100*float(baseline[c,method][m]):.2f}%'
                                       for c in CASES for m in METRICS)])
    if csv_rows(table3) != csv_rows(REFERENCE/'table3_verified.csv'):
        raise RuntimeError('Table 3 values differ from the manuscript')


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def draw(output, stats, thresholds=None, numbers=range(1, 14), analysis=None):
    plots = output/'figures'
    plots.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='.draw-', dir=output) as temp:
        command = [sys.executable, ROOT/'plots/render.py', '--out', temp, '--stats', stats]
        if thresholds is not None:
            command += ['--thresholds', thresholds]
        if analysis is not None:
            command += ['--analysis', analysis]
        run(*command)
        for number in numbers:
            file = f'figure{number:02}.pdf'
            shutil.copyfile(Path(temp)/file, plots/file)


class Experiment:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.work = self.out/'work'
        self.engine = self.work/'detector'
        self.results = self.work/'results'
        shutil.copytree(EXP/'replay', self.work, dirs_exist_ok=True)
        shutil.copytree(ROOT/'plots/data', self.work/'plot_source/data', dirs_exist_ok=True)
        shutil.copytree(EXP/'frozen/pathlens-release-20261030', self.engine, dirs_exist_ok=True)
        self.results.mkdir(exist_ok=True)
        (self.work/'models').mkdir(exist_ok=True)
        os.environ.update(PATHLENS_INPUTS=str(args.data_dir.resolve()),
                          PATHLENS_ENGINE=str(self.engine), PYTHONPATH=str(EXP),
                          PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                          OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        fingerprint = (ROOT/'reference/manuscript.sha256').read_text(encoding='utf-8').split()[0]
        self.report = {'paper_sha256': fingerprint, 'source': args.source, 'experiments': {}}
        self.trained = self.evaluated = self.built_detector = False

    def build_detector(self):
        if not self.built_detector:
            run(sys.executable, self.engine/'build.py')
            self.built_detector = True

    def train(self):
        if not self.trained:
            self.build_detector()
            run(sys.executable, self.work/'src/train.py')
            self.trained = True

    def verify(self, mode):
        run(sys.executable, self.work/'verify_frozen_inputs.py', mode)
        return json.loads((self.results/(mode+'.json')).read_text(encoding='utf-8'))

    def evaluate(self):
        if self.evaluated:
            return
        self.train()
        if 'E1' not in self.report['experiments']:
            self.verify('thresholds')
        run(sys.executable, self.work/'src/build.py')
        code = EXP/'frozen/pathtree-new-tests-20261028/frozen/comparison_vf.cpp'
        run(sys.executable, EXP/'build_baseline.py', code, self.work/'src')
        run(sys.executable, self.work/'src/evaluate.py', '--workers', self.args.workers)
        run(sys.executable, self.work/'src/summarize.py')
        for name in ('per_seed.csv', 'per_case.csv', 'macro.csv'):
            if csv_rows(self.results/name) != csv_rows(REFERENCE/name):
                raise RuntimeError(f'Recomputed metrics differ from the paper: {name}')
        self.evaluated = True

    def measure_load(self):
        load = self.out/'e7'
        command = [sys.executable, EXP/'load/run_repeats.py',
                   '--data-dir', self.args.data_dir, '--out', load]
        if self.args.load_cpus is not None:
            command += ['--cpus', *self.args.load_cpus]
        run(*command)
        state = json.loads((load/'state.json').read_text(encoding='utf-8'))
        if state['state'] != 'complete' or state['completed'] != 45:
            raise RuntimeError('The controlled Viettel run must complete all 45 trials')
        trials = load/'results/trials.csv'
        run(sys.executable, ROOT/'plots/load_figure.py',
            '--trials', trials, '--out', load/'figures/figure10.pdf')
        return {'trials': state['completed'], 'trials_sha256': digest(trials),
                'archived_figure': 'figures/figure10.pdf', 'measured_figure': 'e7/figures/figure10.pdf'}

    def step(self, name):
        started = monotonic()
        print('Running', name, flush=True)
        if name == 'E1':
            self.train()
            outcome = self.verify('thresholds')
            training = json.loads((self.work/'models/training_receipt.json').read_text(encoding='utf-8'))
            outcome.update(tree_nodes=training['models']['full']['nodes'],
                           training_rows=training['n'], training_positives=training['positive'])
        elif name == 'E3':
            self.build_detector()
            outcome = self.verify('validation')
        elif name == 'E7':
            outcome = self.measure_load()
        else:
            self.evaluate()
            families = {'E2': ('deletion',), 'E4': ('probability_toward', 'probability_away'),
                        'E5': ('score_down', 'score_up'), 'E6': ('deletion',)}[name]
            rows = [row for row in csv_rows(self.results/'per_seed.csv') if row['family'] in families]
            if name == 'E2':
                rows = [row for row in rows if row['level_int'] == '0']
            outcome = {'stats_sha256': digest(self.results/'per_seed.csv'), 'rows': len(rows)}
        self.report['experiments'][name] = {'elapsed_seconds': round(monotonic()-started, 2),
                                            'result': outcome}
        write_json(self.out/'verification.json', self.report)

    def run(self):
        mode = self.args.mode
        groups = {'relationships', 'development', 'evaluation'}
        if mode in ('E1', 'E3'):
            groups = {'relationships', 'development'}
        elif mode == 'E7':
            groups = {'relationships', 'evaluation', 'load'}
        elif mode == 'full':
            groups.add('load')
        prepare(self.args.data_dir, self.args.source, groups)
        for experiment in FIGURES if mode == 'full' else (mode,):
            self.step(experiment)
        stats = self.results if self.evaluated else REFERENCE
        if mode == 'full' or FIGURES[mode]:
            thresholds = self.results if (self.results/'joint_selection.json').is_file() else None
            numbers = range(1, 14) if mode == 'full' else FIGURES[mode]
            draw(self.out, stats, thresholds, numbers, self.work/'plot_source/data')
        if mode in ('full', 'E2'):
            tables(self.out, stats)
            self.report['table3_values_matching'] = 75
        write_json(self.out/'verification.json', self.report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['quick', 'full', *FIGURES])
    parser.add_argument('--out', type=Path, default=ROOT/'out')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'inputs')
    parser.add_argument('--source', choices=['release', 'local'], default='release')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--load-cpus', type=int, nargs=2, metavar=('DETECTOR', 'PRODUCER'),
                        help='bind E7 to two available logical CPUs on separate physical cores')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'quick':
        start = monotonic()
        draw(args.out, REFERENCE)
        tables(args.out, REFERENCE)
        write_json(args.out/'verification.json', {
            'mode': 'quick', 'figures': 13, 'tables': 3, 'table3_values_matching': 75,
            'figure10_archived_trials': 45,
            'seconds': round(monotonic()-start, 2)})
    else:
        Experiment(args).run()


if __name__ == '__main__':
    main()
