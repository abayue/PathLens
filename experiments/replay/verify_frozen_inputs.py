"""Verify paper validation data, training, tree branch, and threshold sweep on the data disk."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np


ROOT=Path(__file__).resolve().parent
from pathlens_inputs import DATA as BASE, ENGINE, FROZEN_SRC, resolve
from feature_inputs import compute_features
FIGURES=ROOT/'plot_source/data'
INPUTS=BASE/'pathprob-n10-recall-20261020/data'
RESULTS=ROOT/'results'
RELEASE=ENGINE
PAPER_DATA=FROZEN_SRC.parent.parent/'data'/'thresholds'
JUNE_SAMPLES = ('june_20250616', 'june_20250617', 'june_20250618')
EVENT_CHECKS = ('upx2025_fixed', 'upx2025_pre_event', 'vox2025_fixed', 'vox2025_pre_event')
PARAMETER_ORDER = ('initial_threshold', 'missing_compensation_strength', 'missing_compensation_cap',
                   'compensation_min_known', 'compensation_known_fraction', 'direct_threshold',
                   'long_direct_threshold', 'long_min_connections', 'keep_tree_threshold')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def tree_review_scores(model, features):
    left, right = np.asarray(model['left']), np.asarray(model['right'])
    split_feature = np.asarray(model['feature'])
    split_threshold = np.asarray(model['threshold'])
    features = features.astype(np.float32)
    nodes = np.zeros(len(features), dtype=np.int32)
    for _ in range(model['depth'] + 1):
        rows = np.flatnonzero(left[nodes] >= 0)
        if not len(rows):
            break
        current = nodes[rows]
        go_left = features[rows, split_feature[current]] <= split_threshold[current]
        nodes[rows] = np.where(go_left, left[current], right[current])
    assert np.all(left[nodes] < 0)
    return np.asarray(model['value'])[nodes]


def threshold_metrics(data, parameters):
    screen, strength, cap, min_known, min_fraction, short, long, cutoff, review = parameters
    q, n, known, missing = (data[key] for key in ('q', 'n', 'k', 'z'))
    direct = q < np.where((cutoff > 0) & (n >= cutoff), max(short, long), short)
    compensated = q * np.exp(-strength * np.minimum(missing, cap) * (1 - q))
    covered = (missing > 0) & (known >= min_known) & (known >= min_fraction * n)
    candidate = (q < screen) | (covered & (compensated < screen))
    alerts = direct | (candidate & (data['scores'] >= review))
    if data['labelled']:
        labels = data['y']
        tp = int(np.count_nonzero(alerts & labels))
        fn = int(np.count_nonzero(~alerts & labels))
        fp = int(np.count_nonzero(alerts & ~labels))
        tn = int(np.count_nonzero(~alerts & ~labels))
        return dict(tp=tp, fn=fn, fp=fp, tn=tn, records=len(labels), accuracy=(tp+tn)/len(labels),
                    false_negative_rate=fn/(tp+fn), false_positive_rate=fp/(fp+tn))
    positive = data['positive']
    tp, total = int(positive[alerts].sum()), int(positive.sum())
    return dict(tp=tp, fn=total-tp, confirmed_positive=total, false_negative_rate=(total-tp)/total,
                label_scope='Confirmed positives only; remaining event announcements are not assumed normal')


def rebuild_branch(model):
    expected=read(FIGURES/'实际判定树分支.json')
    conditions=[]
    node=0
    for condition in expected['conditions']:
        operator=condition['operator']
        actual={'node':node,'feature':model['feature'][node],
                'threshold':model['threshold'][node],'operator':operator}
        assert actual==condition
        conditions.append(actual)
        node=model['left' if operator=='≤' else 'right'][node]
    score=model['value'][node]
    assert node==expected['leaf'] and math.isclose(score,expected['score'],rel_tol=0,abs_tol=1e-12)
    branch={'leaf':node,'score':score,'conditions':conditions}
    (FIGURES/'图7_判定树实际分支.json').write_text(json.dumps(branch,ensure_ascii=False)+'\n',encoding='utf-8')
    return branch


def validation_and_branch():
    sys.path.insert(0,str(RELEASE))
    from detect import Detector
    detector=Detector(resolve('pathprob-improve-20261019/data/author_probabilities'))
    with np.load(INPUTS/'june_20250618.npz') as source:
        x=source['X']
        y=source['y'].astype(bool)
        paths=[tuple(map(int,str(p).split('|'))) for p in source['paths']]
    assert (len(y),int(y.sum()))==(271166,6271)
    live=np.asarray(detector.features(paths))
    assert np.array_equal(live,x)
    x=live
    print('Validation features regenerated for 271166 records.',flush=True)
    labels={'全部记录':np.ones(len(y),dtype=bool),'已标记泄露':y,'未标记泄露':~y}
    coverage_path=FIGURES/'figure3_counts.csv'
    with coverage_path.open(encoding='utf-8-sig') as file:
        coverage=list(csv.DictReader(file))
    assert len(coverage)==24
    for r in coverage:
        threshold=int(r['缺失比例阈值（%）'])
        group=labels[r['分组']]
        total=int(group.sum())
        count=int(np.count_nonzero(group & (100*x[:,4]>threshold*x[:,2])))
        percentage=f'{100*count/total:.8f}'
        assert (total,count)==(int(r['组内记录数']),int(r['超过阈值的记录数']))
        assert float(percentage)==float(r['组内占比（%）'])
        r.update({'组内记录数':total,'超过阈值的记录数':count,'组内占比（%）':percentage})
    with coverage_path.open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=coverage[0])
        writer.writeheader()
        writer.writerows(coverage)
    points=0
    for name in ['分布差异较明显.json','分布重叠较多.json']:
        path=FIGURES/name
        rows=read(path)
        for r in rows:
            values=np.sort(x[(y if r['label'] else ~y),r['feature']])
            indices=np.unique(np.linspace(0,len(values)-1,min(401,len(values))).astype(int))
            axis,cdf=values[indices].tolist(),((indices+1)/len(values)).tolist()
            assert (axis,cdf)==(r['x'],r['cdf']),r['paper_id']
            r.update(x=axis,cdf=cdf)
            points+=1
        path.write_text(json.dumps(rows,ensure_ascii=False)+'\n',encoding='utf-8')
    assert points==30
    trained=ROOT/'models/full.json'
    branch=rebuild_branch(read(trained if trained.is_file() else RELEASE/'model.json'))
    print('Figures 3, 5, 8: counts, 30 CDF curves, and tree branch match.',flush=True)
    return {'validation_rows':len(y),'validation_positives':int(y.sum()),'coverage_points':len(coverage),
            'distributions':points,'leaf_node':branch['leaf'],'leaf_score':branch['score']}


def train_tree():
    sys.path.insert(0,str(ROOT/'src'))
    from train import SEED, fit, training_data
    x,y,w,inputs=training_data()
    model=fit(x,y,w,list(range(15)))
    archived=read(RELEASE/'model.json')
    for key in ('left','right','feature','threshold'):
        assert model[key]==archived[key],key
    error=float(np.max(np.abs(np.asarray(model['value'])-np.asarray(archived['value']))))
    assert error<1e-12
    print('Tree retrained with the original parameters, seed, and samples.',flush=True)
    return {'rows':len(y),'positives':int(y.sum()),'seed':SEED,'nodes':model['node_count'],
            'max_leaf_score_error':error,'training_input_sha256':inputs}


def thresholds():
    selection=read(PAPER_DATA/'joint_selection.json')
    rows=read(PAPER_DATA/'joint_candidates.json')
    model=read(ROOT/'models/full.json')
    data={}
    for name in (*JUNE_SAMPLES, *EVENT_CHECKS):
        with np.load(INPUTS/(name+'.npz')) as f:
            labelled='y' in f.files
            if labelled:
                y=f['y'].astype(bool)
                pos=None
                x=compute_features(name, f)
            else:
                all_pos=f['positive'].astype(np.int64)
                selected=all_pos>0
                x=compute_features(name, f, selected)
                pos=all_pos[selected]
                y=None
            data[name]={'q':x[:,0],'n':x[:,2],'k':x[:,3],'z':x[:,4],
                        'scores':tree_review_scores(model,x),'labelled':labelled,'y':y,'positive':pos}
    assert len(rows)==2278 and len(data)==7
    baseline=selection['baseline']
    days=JUNE_SAMPLES
    selected_fp=selection['selected']['metrics']['june_20250618']['fp']
    baseline_average=sum(baseline[d]['false_positive_rate'] for d in days)/3
    stages=[0,0,0]
    lower=[0,0,0]
    recomputed=[]
    for index,row in enumerate(rows,1):
        result={key:threshold_metrics(arrays,row['params']) for key,arrays in data.items()}
        for day,metrics in result.items():
            for key,value in metrics.items():
                old=row['metrics'][day][key]
                assert (math.isclose(value,old,abs_tol=1e-14) if isinstance(value,float) else value==old), (index,day,key)
        mean=statistics.mean(result[d]['false_positive_rate'] for d in days)
        valid_for_selection=all(result[d]['fn']<=baseline[d]['fn'] for d in data)
        recomputed.append({**row, 'metrics':result, 'mean_june_fpr':mean,
                           'feasible':valid_for_selection and mean<=baseline_average+1e-15})
        june=result[days[-1]]
        if june['fn']==1:
            stages[0]+=1
            lower[0]+=june['fp']<selected_fp
            valid=all(result[day]['fn']<=baseline[day]['fn'] for day in days)
            valid &= sum(result[d]['false_positive_rate'] for d in days)/3<=baseline_average+1e-15
            if valid:
                stages[1]+=1
                lower[1]+=june['fp']<selected_fp
                if all(result[e]['fn']<=baseline[e]['fn'] for e in data.keys()-set(days)):
                    stages[2]+=1
                    lower[2]+=june['fp']<selected_fp
        if index%250==0:
            print(f'Threshold grid {index}/{len(rows)}',flush=True)
    assert stages==[849,150,50] and lower==[356,74,0]
    choice=min((r for r in recomputed if r['feasible']),key=lambda r: (
        r['metrics'][days[-1]]['fp'],r['mean_june_fpr'],r['changed_parameters'],
        r['normalized_distance'],tuple(r['params'])))
    assert choice['params']==selection['selected']['params']
    settings=read(ENGINE/'config.json')
    settings['thresholds']=dict(zip(PARAMETER_ORDER, choice['params']))
    for name, item in [('joint_config.json', settings), ('joint_candidates.json', recomputed),
                       ('joint_selection.json', {**selection, 'selected':choice})]:
        (RESULTS/name).write_text(json.dumps(item, ensure_ascii=False)+'\n',encoding='utf-8')
    rebuild_branch(model)
    print('Figure 7: all 2278 threshold combinations match.',flush=True)
    return {'combinations':len(rows),'datasets':len(data),'stages':stages,'fewer_false_positives':lower,
            'selected_parameters':selection['selected']['params']}


def main():
    functions={'validation':validation_and_branch,'training':train_tree,'thresholds':thresholds}
    name=sys.argv[1]
    result=functions[name]()
    (RESULTS/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
