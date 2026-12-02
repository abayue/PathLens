# PathLens Reproduction Artifact

[中文版](README中文版.md)

This artifact accompanies the 16-page TDSC manuscript *PathLens: BGP Route Leak Detection Using Path Features*. See [reference/manuscript.sha256](reference/manuscript.sha256) for the exact manuscript hash.

## Redraw the paper figures and tables

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quick.txt
bash reproduce.sh quick --out out/quick
```

The command regenerates 13 figures and three tables and checks all 75 values in Table 3. Figure 10 uses the median and min–max range recomputed from the 45 original trials. The matching LaTeX figure assets are in [reference/figures](reference/figures).

## Rerun the experiments

Use Linux x86-64, Python 3.10, a C++17 compiler, and the Linux taskset command. The program downloads four archives from the [manuscript release](https://github.com/abayue/PathLens/releases/tag/draft9-reproduction-v1) and verifies both the archives and the extracted files against [data/data-manifest.json](data/data-manifest.json). To run offline, put the archives in `inputs/.downloads/` and pass `--source local`. With `--data-dir PATH`, use `PATH/.downloads/` for archives or `PATH` for the extracted files.

```bash
python -m pip install -r requirements.txt
bash reproduce.sh full --out out/full
bash reproduce.sh E7 --out out/E7 --load-cpus 2 3
```

| Experiment | Manuscript sections and outputs |
| --- | --- |
| E1 Feature tree and threshold selection | Sections 4.2.2–4.2.3, Figures 7–8. Recompute training features, fit the weighted CART tree, and verify the four selected thresholds. |
| E2 Detection on five events | Sections 5.1–5.2, Figure 9 and Table 3. Check per-path decisions, announcement-weighted event metrics, and equal-weight averages. |
| E3 Validation-set features | Sections 2.3 and 3, Figures 3 and 5. Recompute the distributions from 271,166 validation records. |
| E4 Relationship probability perturbation | Section 5.4.1 and Figure 11. Mix probabilities toward uniform or toward the most likely relationship type. |
| E5 Local score perturbation | Section 5.4.2 and Figure 12. Fix the PathLens candidates and perturb the same jointly evaluable triplet for both scoring methods. |
| E6 Relationship deletion | Section 5.4.3 and Figure 13. Apply the same deletion rule across all five methods. |
| E7 Controlled Viettel load | Section 5.3 and Figure 10. Rerun the five methods at three input rates and report throughput, P95 alert latency, CPU utilization, and resident memory. |

E5 and E6 use seeds 1729, 2718, and 3141. Per-seed, per-event, and across-event results are written to `work/results/`.

### Figure 10 measurement

E7 selects the verified 60-second Viettel window beginning at `2020-04-05 13:37:25 UTC`, containing 1,180,799 decoded announcements. All five methods use that sequence at 1,071, 66,187, and 132,374 announcements/s, with three 60-second trials per method and rate. The driver cycles through the input when needed and drains the 65,536-entry queue after the measurement window. The 16 RIPE RIS files used to prepare the event are listed in [input-sources.json](data/stats/load-237/input-sources.json).

Throughput counts records completed during the window. P95 uses alerts issued within the window for announcements labeled as leaks. The clock starts immediately before enqueueing and ends at alert output. CPU and resident memory are sampled about once per second. The driver verifies detections and the counts of accepted, dropped, and completed records.

Use two available logical CPUs on different physical cores. Set `--load-cpus` or let the runner select them. The 45 measurement windows total 45 minutes. Compilation, pilot checks, input preparation, and queue draining take additional time.

`figures/figure10.pdf` is redrawn from the original 237-machine trials. New measurements and resource samples are written to `e7/results/` and plotted in `e7/figures/figure10.pdf`. Report the hardware and runtime environment with the new measurements.

## E0 AS relationship inference

All reported detection experiments use the frozen relationship tables. The inference source and dependency versions are in `experiments/infer_relationships.py`, `experiments/pathprob/`, and `requirements-inference.txt`. See [inference-inputs.json](experiments/inference-inputs.json) for input order and [verification/e0-inputs.json](verification/e0-inputs.json) for the checksums verified on the original experiment storage. The main table and inference code are based on [PathProb v1.2](https://github.com/hyq8868/PathProb/releases/tag/v1.2) and its [archived artifact](https://doi.org/10.5281/zenodo.17920056). The supplemental tables use historical [RIPE RIS](https://www.ris.ripe.net/docs/mrt/) observations. A solver under a time limit can return a different feasible solution, so this artifact provides the tables used for the paper's reported results.
