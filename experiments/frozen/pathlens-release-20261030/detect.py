"""PathLens: low-score direct alerts and tree review of preliminary alerts."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pathtree_engine import FlatEngine

PARAMETER_ORDER = (
    'initial_threshold', 'missing_compensation_strength',
    'missing_compensation_cap', 'compensation_min_known',
    'compensation_known_fraction', 'direct_threshold',
    'long_direct_threshold', 'long_min_connections', 'keep_tree_threshold',
)


class Detector:
    def __init__(self, probabilities, model=None, config=None):
        self.config_path = Path(config) if config else ROOT / 'config.json'
        self.model_path = Path(model) if model else ROOT / 'model.json'
        settings = json.loads(self.config_path.read_text(encoding='utf-8'))
        self.version = 'PathLens-' + settings['version']
        self.config = [settings['thresholds'][name] for name in PARAMETER_ORDER]
        tree = json.loads(self.model_path.read_text(encoding='utf-8'))
        self.engine = FlatEngine(str(probabilities))
        self.engine.set_tree(tree['left'], tree['right'], tree['feature'],
                             tree['threshold'], tree['value'])

    def predict(self, paths, early=True):
        return self.engine.predict(paths, self.config, early)

    def features(self, paths):
        return self.engine.features(paths)


def main():
    parser = argparse.ArgumentParser(description='PathLens：输入已清洗的AS路径JSONL')
    parser.add_argument('input', help='每行JSON，path为ASN数组')
    parser.add_argument('output')
    parser.add_argument('--probabilities', required=True)
    parser.add_argument('--model', default=str(ROOT / 'model.json'))
    parser.add_argument('--config', default=str(ROOT / 'config.json'))
    args = parser.parse_args()
    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error('输入文件和输出文件不能相同')
    detector = Detector(args.probabilities, args.model, args.config)
    with open(args.input, encoding='utf-8') as source, open(args.output, 'w', encoding='utf-8') as output:
        batch = []

        def flush():
            if not batch:
                return
            paths = [tuple(map(int, row['path'])) for row in batch]
            predicted = detector.predict(paths)
            for row, flag in zip(batch, predicted):
                row.update(leak=bool(flag), version=detector.version)
                output.write(json.dumps(row, ensure_ascii=False) + '\n')
            batch.clear()

        for line in source:
            if line.strip():
                batch.append(json.loads(line))
                if len(batch) >= 15000:
                    flush()
        flush()


if __name__ == '__main__':
    main()
