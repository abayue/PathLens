# PathLens 论文复现

[English README](README.md)

本仓库对应 16 页的 TDSC 投稿稿件 *PathLens: BGP Route Leak Detection Using Path Features*。稿件 SHA-256 见 [reference/manuscript.sha256](reference/manuscript.sha256)。

## 重画论文图表

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quick.txt
bash reproduce.sh quick --out out/quick
```

脚本重画 13 幅图和 3 张表，核对表 3 的 75 个数值。图 10 的中位数和最小–最大范围从 45 次原始试验记录重新计算。[reference/figures](reference/figures) 保存本稿的 LaTeX 图件，便于对照。

## 重跑论文实验

实验使用 Linux x86-64、Python 3.10、C++17 编译器和 Linux 的 taskset 命令。程序从[论文对应的 Release](https://github.com/abayue/PathLens/releases/tag/draft9-reproduction-v1)下载四个数据包，按 [data/data-manifest.json](data/data-manifest.json) 校验压缩包和解压文件。离线运行时，把压缩包放到 `inputs/.downloads/` 并加上 `--source local`。若用 `--data-dir PATH` 指定数据目录，压缩包放在 `PATH/.downloads/`，已解压的数据放在 `PATH`。

```bash
python -m pip install -r requirements.txt
bash reproduce.sh full --out out/full
bash reproduce.sh E7 --out out/E7 --load-cpus 2 3
```

| 实验 | 论文位置与复现内容 |
| --- | --- |
| E1 特征树训练与阈值选取 | 第 4.2.2–4.2.3 节、图 7–8。重算训练特征，训练加权 CART 模型，核对四个阈值。 |
| E2 五起事件的检测对比 | 第 5.1–5.2 节、图 9、表 3。核对逐路径判定、按原公告次数统计的事件指标，以及五起事件的等权平均。 |
| E3 验证集特征分析 | 第 2.3 节和第 3 节、图 3 和图 5。用 271,166 条验证记录重算特征分布。 |
| E4 AS 关系概率扰动 | 第 5.4.1 节、图 11。使概率趋向均匀分布或最可能的关系。 |
| E5 局部路径分数扰动 | 第 5.4.2 节、图 12。固定 PathLens 原候选集，扰动两种评分方法都能计算的同一个三元组。 |
| E6 删除 AS 关系 | 第 5.4.3 节、图 13。对五种方法采用相同的关系删除规则。 |
| E7 Viettel 三档负载测试 | 第 5.3 节、图 10。重跑五种方法，记录吞吐量、P95 告警时延、CPU 占用和常驻内存。 |

E5 和 E6 使用种子 1729、2718、3141。按种子、按事件和跨事件汇总的结果写入 `work/results/`。

### 图 10 的测量口径

E7 选择 UTC `2020-04-05 13:37:25` 开始的连续 60 秒，共 1,180,799 条解码公告。五种方法在每秒 1,071、66,187、132,374 条三档下使用同一序列，每档每种方法运行三次，每次 60 秒。输入数量超过序列长度时从头继续投递，测量结束后排空容量为 65,536 条的队列。该事件所用的 16 个 RIPE RIS 文件见 [input-sources.json](data/stats/load-237/input-sources.json)。

吞吐量按窗口内完成的公告数计算。P95 只统计窗口内发出的、对应已标记泄露公告的告警，时间从公告进入队列前算到写入告警。CPU 和常驻内存约每秒采样一次。脚本核对检测判定和接收、丢弃、完成计数。

E7 在两个不同物理核心上各用一个逻辑 CPU。可通过 `--load-cpus` 指定，也可让脚本选取。45 个正式测量窗口合计 45 分钟，另需编译、试跑、准备输入和排空队列的时间。

`figures/figure10.pdf` 由 237 机原始记录重画。重跑的结果和资源采样写入 `e7/results/`，图写入 `e7/figures/figure10.pdf`，性能结果应与实际运行环境一起解读。

## E0 AS 关系概率推断

论文的检测实验使用冻结关系表。推断代码及依赖版本在 `experiments/infer_relationships.py`、`experiments/pathprob/` 和 `requirements-inference.txt`，输入顺序见 [inference-inputs.json](experiments/inference-inputs.json)，从原实验数据核对的校验值见 [verification/e0-inputs.json](verification/e0-inputs.json)。主关系表基于 [PathProb v1.2](https://github.com/hyq8868/PathProb/releases/tag/v1.2) 和其[归档材料](https://doi.org/10.5281/zenodo.17920056)。两张补充表使用历史 [RIPE RIS](https://www.ris.ripe.net/docs/mrt/) 观测。限时求解可能得到不同的可行解，复现包保留了论文实验实际使用的关系表。
