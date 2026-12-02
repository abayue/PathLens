"""Retrain the feature tree used in the manuscript."""
import hashlib
import json
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
from pathlens_inputs import DATA, FROZEN_SRC, resolve
from feature_inputs import compute_features
SEED = 20261020


def sha(file):
    with Path(file).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()


def save(file, value):
    temp = file.with_suffix(file.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(file)


def training_data():
    manifest = json.loads((FROZEN_SRC / 'gaptree-full-study-20261023/model_provenance.json').read_text())
    inputs = DATA / 'pathprob-n10-recall-20261020/data'
    features, labels, weights, groups = [], [], [], []
    for name in ('june_20250616', 'june_20250617', 'upx2025_fixed', 'upx2025_pre_event'):
        path = inputs / (name + '.npz')
        expected = {resolve(name): digest for name, digest in manifest['training_inputs'].items()}
        assert sha(path) == expected[path], path
        with np.load(path) as data:
            if name.startswith('june'):
                features.append(compute_features(name, data))
                labels.append(data['y'])
                weights.append(data['w'].copy())
                groups.extend(data['groups'].tolist())
            else:
                positive = data['positive'] > 0
                features.append(compute_features(name, data, positive))
                labels.append(np.ones(positive.sum(), np.uint8))
                weights.append(data['positive'][positive].astype(float))
                groups.extend(['UPX_confirmed'] * int(positive.sum()))
    x = np.vstack(features).astype(np.float32)
    y, w, g = np.concatenate(labels), np.concatenate(weights), np.asarray(groups)
    original = np.where(y == 1, w, 0.)
    original /= original.sum()
    for group in sorted(set(g[y == 1])):
        ix = (g == group) & (y == 1)
        w[ix] /= w[ix].sum()
    w[y == 0] /= w[y == 0].sum()
    w[y == 1] /= w[y == 1].sum()
    w[y == 1] = .5 * w[y == 1] + .5 * original[y == 1]
    w *= len(w) / 2
    assert len(y) == manifest['training_rows'] and int(y.sum()) == manifest['positive_rows']
    return x, y, w, manifest['training_inputs']


def fit(x, y, w, columns):
    clf = DecisionTreeClassifier(max_depth=10, min_samples_leaf=128, random_state=SEED)
    clf.fit(x[:, columns], y, sample_weight=w)
    t = clf.tree_
    counts = t.value[:, 0, :]
    return dict(left=t.children_left.tolist(), right=t.children_right.tolist(),
                feature=[columns[i] if i >= 0 else int(i) for i in t.feature],
                threshold=t.threshold.tolist(), value=(counts[:, 1] / counts.sum(axis=1)).tolist(),
                depth=int(t.max_depth), node_count=int(t.node_count), input_features=columns)


def main():
    x, y, w, inputs = training_data()
    source = FROZEN_SRC / 'pathlens-release-20261030/model.json'
    assert sha(source) == '3b88ff96d565c57c35104f0ef1e9ffccfd6c4f174abf2ba8050b7d42bea94938'
    frozen = json.loads(source.read_text())
    models = ROOT / 'models'
    assert x.shape[1] == 15
    columns = list(range(15))
    model = fit(x, y, w, columns)
    for key in ('left', 'right', 'feature', 'threshold'):
        assert model[key] == frozen[key], f'frozen training parity failed for {key}'
    assert np.max(np.abs(np.asarray(model['value']) - np.asarray(frozen['value']))) < 1e-12
    path = models / 'full.json'
    fields = ('left', 'right', 'feature', 'threshold', 'value')
    save(path, {**frozen, **{key: model[key] for key in fields}})
    receipt = dict(paper_features=list(range(1, 16)), engine_columns=columns,
                   nodes=model['node_count'], sha256=sha(path))
    print('full', model['node_count'], 'nodes', flush=True)
    save(models / 'training_receipt.json',
         dict(seed=SEED, max_depth=10, min_samples_leaf=128,
              n=len(y), positive=int(y.sum()), inputs=inputs, frozen_retrain_parity=True, models={'full': receipt}))


if __name__ == '__main__':
    main()
