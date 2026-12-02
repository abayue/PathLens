import re
from pathlib import Path

CHINESE = re.compile(r'[\u3400-\u9fff]')

LABELS = {
    'A—B—C 的联合概率': 'Joint probabilities for A–B–C',
    'B—C—D 的联合概率': 'Joint probabilities for B–C–D',
    '局部路径评分': 'Local path score',
    '路径最低分': 'Minimum path score',
    '全部记录': 'All records',
    '发生泄露组': 'Leak group',
    '未发生泄露组': 'Non-leak group',
    '路径关系缺失比例': 'Fraction of missing relationships',
    '组内记录占比': 'Share of records in group',
    '（a）缺失位于末端：3条已知，1条缺失': '(a) Missing at the end: 3 known, 1 missing',
    '（b）缺失位于内部：3条已知，1条缺失': '(b) Missing in the middle: 3 known, 1 missing',
    '个可评估三元组': 'evaluable triplets',
    '关系已知': 'Known relationship',
    '关系缺失': 'Missing relationship',
    '可评估AS三元组': 'Evaluable AS triplet',
    '最低关系置信度': 'Min. relationship confidence',
    '平均关系置信度': 'Mean relationship confidence',
    '低置信度比例': 'Fraction of low-confidence links',
    '最低分相对位置': 'Relative position of min. score',
    '三元组最低分': 'Minimum AS triplet score',
    '三元组平均违规分': 'Mean triplet violation score',
    '低分三元组比例': 'Fraction of low-scoring triplets',
    '整路径无谷分': 'Whole-path valley-free score',
    '链路总数': 'Total links',
    '已知关系链路数': 'Links with known relationships',
    '缺失关系链路数': 'Links with missing relationships',
    '可评估三元组比例': 'Fraction of evaluable triplets',
    '首链路关系已知': 'Known relationship on first link',
    '末链路关系已知': 'Known relationship on last link',
    '特征取值': 'Feature value',
    '累计比例': 'Cumulative proportion',
    '离线准备': 'Offline preparation',
    '在线检测': 'Online detection',
    '关系概率推断': 'Infer relationship probabilities',
    '特征树训练': 'Train the feature tree',
    '检测阈值选定': 'Detection threshold selection',
    '历史 BGP 路径': 'Historical BGP paths',
    'AS 概率关系表': 'Probabilistic AS relationship table',
    '带标记的 AS 路径': 'Labeled AS paths',
    '计算 15 项路径特征，训练特征树': 'Compute 15 path features and train the tree',
    '检查漏报数和平均误报率': 'Check false negative count and mean false positive rate',
    '固定检测阈值': 'Fix detection thresholds',
    '查询 AS 概率关系表': 'Look up relationship table',
    '使用已训练的特征树': 'Use the trained feature tree',
    '路径提取清洗': 'Extract and clean path',
    '直接告警判定': 'Check for a direct alert',
    '待审路径筛选': 'Screen candidate paths',
    '候选路径审核': 'Review candidates',
    '检测结果输出': 'Output detection result',
    'BGP 更新（MRT）\n提取并清洗 AS 路径': 'BGP update (MRT)\nExtract and clean AS path',
    '查表评分，记录关系缺失\n更新路径最低分\n按链路总数选择阈值': 'Score links and track missing relationships\nUpdate the minimum path score\nSelect threshold by link count',
    '结合最低分和关系缺失\n原始最低分或补偿分数\n低于 0.275 时入选': 'Use the minimum score and missing links\nSelect if the original minimum or\ncompensated score is below 0.275',
    '特征树综合三类特征\n审核候选路径': 'Use all three feature groups to\nreview candidates with the tree',
    '未直接告警': 'No direct alert',
    '候选路径': 'Candidate paths',
    '告警': 'Alert',
    '未告警': 'No alert',
    '路径级泄露判定': 'Path-level leak decision',
    '记录检测版本\n供管理者复核告警': 'Record the detection version\nfor operator review',
    '审核分数 ≥ 0.80': 'Review score ≥ 0.80',
    '审核分数 < 0.80': 'Review score < 0.80',
    '最低分低于适用阈值，提前结束扫描': 'Stop scanning early if the minimum score is below the threshold',
    '未进入候选集合': 'Path fails candidate screening',
    '（a）全部参数组合（2,278 组）': '(a) All parameter sets (2,278)',
    '（b）漏报 1 条的参数组合筛选过程': '(b) Screening sets with one false negative',
    '2025 年 6 月 18 日验证集误报率（%）': 'Validation false positive rate (%)',
    '2025 年 6 月 18 日验证集漏报率（%）': 'Validation false negative rate (%)',
    '验证集漏报 1 条\n849 组': 'One false negative\non the validation set\n849 sets',
    '训练与验证数据检查后\n150 组': 'After training and\nvalidation checks\n150 sets',
    '加查两个事件后\n50 组': 'After checks on\ntwo events\n50 sets',
    '误报率低于红星\n的组合数': 'Sets with FPR\nbelow the star',
    '每格组合数（组）': 'Sets per cell',
    '空白格为 0 组': 'No sets in blank cells',
    '★  选定的参数组合（误报率 2.56%，漏报率 0.016%）':
        '★  Selected parameter set (false positive rate 2.56%, false negative rate 0.016%)',
    '误报率按 0.05 个百分点分组。图（a）的漏报率按实际取值等距排列。\n图（b）右侧按逐组记录统计。':
        'False positive rates are grouped in 0.05-percentage-point bins. In (a), the observed false negative rates are evenly spaced.\n'
        'The right side of (b) counts individual sets. Training and validation checks use the June 16–17, 2025 training samples\n'
        'and the June 18, 2025 validation set.',
    '其余分支': 'Other branches',
    '告警叶节点': 'Alert leaf',
    '审核分数': 'Review score',
    '准确率（%）': 'Accuracy (%)',
    '误报率（%）': 'False positive rate (%)',
    '漏报率（%）': 'False negative rate (%)',
    '准确率': 'Accuracy',
    '误报率': 'False positive rate',
    '漏报率': 'False negative rate',
    '向最可能关系类型集中': 'Toward the most likely relationship',
    '向均匀分布靠近': 'Toward the uniform distribution',
    '混合权重': 'Mixing weight',
    '上调一处局部评分': 'Increase one local score',
    '下调一处局部评分': 'Decrease one local score',
    '评分改变量': 'Change in local score',
    '关系删除比例': 'Fraction of relationships removed',
}

FRAGMENTS = sorted(LABELS, key=len, reverse=True)
REPLACE = re.compile('|'.join(re.escape(s) for s in FRAGMENTS))
ASSET_NUMBER = re.compile(r'(?:figure|图)(\d+)')


def translate(label):
    if label in LABELS:
        return LABELS[label]
    english = REPLACE.sub(lambda term: LABELS[term[0]], label)
    english = re.sub(r'(\d+) 组', r'\1 sets', english)
    if CHINESE.search(english):
        raise ValueError(f'Untranslated figure label: {label!r} → {english!r}')
    return english


def localize(fig, number):
    from matplotlib.text import Text

    if number == 7:
        stages = fig.axes[1]
        stages.set_yticks(stages.get_yticks(), [translate(t.get_text()) for t in stages.get_yticklabels()])
    for obj in fig.findobj(match=Text):
        original = obj.get_text()
        if not CHINESE.search(original):
            continue
        text = translate(original)
        if number == 4 and original == '个可评估三元组' and obj.get_position()[1] < 2.5:
            text = 'evaluable triplet'
        if number == 5 and re.match(r'^\([a-o]\) F\d\d', text):
            obj.set_fontsize(10.2)
        if number == 6:
            if original in ('关系概率推断', '检测阈值选定'):
                obj.set_fontsize(12.5)
            elif original in ('检查漏报数和平均误报率', '计算 15 项路径特征，训练特征树'):
                obj.set_fontsize(9.2)
            elif original in ('查表评分，记录关系缺失\n更新路径最低分\n按链路总数选择阈值',
                              '结合最低分和关系缺失\n原始最低分或补偿分数\n低于 0.275 时入选'):
                obj.set_fontsize(8.6)
        if number == 7:
            if original.startswith('误报率按'):
                obj.set_position((.5, .040))
                obj.set_fontsize(7.8)
            if original.startswith('★'):
                obj.set_position((.5, .129))
        if number == 8 and original.startswith('F'):
            text = {'F06': 'F06 Minimum\nAS triplet score',
                    'F04': 'F04 Relative position\nof minimum score',
                    'F12': 'F12 Links with\nmissing relationships',
                    'F13': 'F13 Fraction of\nevaluable triplets'}[text[:3]]
            obj.set_verticalalignment('center')
            obj.set_fontsize(10.4)
        obj.set_text(text)
    fig._pathlens_english = True


def savefig(original, fig, path, *args, **kwargs):
    if not getattr(fig, '_pathlens_english', False):
        stem = Path(path).stem
        number = int(ASSET_NUMBER.search(stem)[1])
        if stem.startswith('图3_'):
            number = 4
        if number != 1:
            localize(fig, number)
    return original(fig, path, *args, **kwargs)
