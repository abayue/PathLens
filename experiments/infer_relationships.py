"""Rebuild the three PathLens relationship tables from the archived AS paths."""
import json
import random
import shutil
import sys
from time import monotonic

from fetch_data import digest
from pathlens_inputs import HERE, resolve


DATASETS = {
    'main': (None, 0, 'pathprob-improve-20261019/data/author_probabilities'),
    'upx': ('pathprob-generalize-20261019/data/models_original_behavior/upx2025/pre_event_paths.txt',
            20261019, 'pathprob-generalize-20261019/data/models_original_behavior/upx2025/probabilities.txt'),
    'as7713': ('pathtree-event-study-20261028/events/as7713_20260407/data/models_original_behavior/'
               'as7713_20260407/pre_event_paths.txt', 20261019,
               'pathtree-event-study-20261028/events/as7713_20260407/data/models_original_behavior/'
               'as7713_20260407/probabilities.txt'),
}


def records(path):
    result = {}
    with path.open(encoding='utf-8') as source:
        for line in source:
            a, b, *probs = line.strip().split('|')
            p = tuple(map(float, probs))
            key = int(a), int(b)
            if key[0] > key[1]:
                key, p = key[::-1], p[::-1]
            if len(p) != 3 or key in result and result[key] != p:
                raise ValueError(f'Unexpected relation record in {path}: {key}')
            result[key] = p
    return result


def rebuild(group, output):
    import numpy as np

    sys.path.insert(0, str(HERE / 'pathprob'))
    from asrel_prob import ASRelProb
    import asrel_solver

    source, seed, expected = DATASETS[group]
    if source is None:
        manifest = json.loads((HERE / 'inference-inputs.json').read_text(encoding='utf-8'))
        inputs = [resolve(filename) for filename in manifest['main_inference_file_order']]
    else:
        inputs = [resolve(source)]
    random.seed(seed)
    np.random.seed(seed)
    started = monotonic()
    output.mkdir(parents=True)
    (output / 'solver').mkdir()
    observation = []
    optimize = asrel_solver._Solver.optimize

    def checked(solver):
        answer = optimize(solver)
        status = str(solver.m.getStatus())
        solutions = solver.m.getNSols()
        observation.append({'status': status, 'solutions': solutions, 'gap': solver.m.getGap()})
        if not solutions:
            raise RuntimeError(f'SCIP produced no feasible solution: {status}')
        return answer

    asrel_solver._Solver.optimize = checked
    core = output / 'pathprob_core_link.txt'
    edge = output / 'pathprob_edge_link.txt'
    model = ASRelProb([str(p) for p in inputs], str(core), str(edge), str(output / 'solver'),
                     solver_type='scip')
    model.get_core_path(str(output / 'corepaths.txt'))
    model.infer_core_links()
    model.infer_edge_link(str(output / 'propagated.txt'), str(output / 'reserved.txt'), .8)
    table = output / 'probabilities.txt'
    with table.open('wb') as stream:
        for part in (core, edge):
            with part.open('rb') as data:
                shutil.copyfileobj(data, stream)
    old, new = records(resolve(expected)), records(table)
    same = sum(old.get(key) == values for key, values in new.items())
    summary = {'group': group, 'seconds': monotonic()-started, 'seed': seed,
               'solver': observation, 'result_sha256': digest(table),
               'reference_sha256': digest(resolve(expected)), 'matching_relationships': same,
               'computed_relationships': len(new), 'reference_relationships': len(old),
               'same_probabilities': same == len(old) == len(new)}
    (output / 'verification.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)
    if not summary['same_probabilities']:
        raise RuntimeError(f'{group}: rebuilt probabilities differ from the paper inputs')
