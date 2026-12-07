# EFTMA for permutation problems
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24939409.svg)](https://doi.org/10.5281/zenodo.24939409)

Code, data and results for the paper

> Z. T. Allawi, *An Enhanced Fine-Tuning Meta-heuristic Algorithm for Permutation Problems: Encoding, Local Search and the Effect of the Time Budget* (submitted).

The repository contains:

- **EFTMA**, the Enhanced Fine-Tuning Meta-heuristic Algorithm. It extends FTMA (Allawi et al., *Processes* 7:657, 2019) with:
  - an overshooting step;
  - difference-based exploration;
  - a p-best guide;
  - binomial crossover;
  - scout solutions;
  - linear population size reduction.
- **A random-key decoding layer** for the permutation flow shop scheduling problem (PFSP) and the quadratic assignment problem (QAP), with:
  - insertion local search (PFSP), 2-swap local search, or short robust tabu search runs (QAP);
  - Lamarckian write-back.
- **The compared methods**, all implemented in Python with numba:
  - FTMA, DE, PSO, L-SHADE and BRKGA, which all use the same decoder and local search as EFTMA;
  - iterated greedy (IG) for the PFSP;
  - robust tabu search (RoTS) for the QAP.
- **All raw results and analysis scripts** behind every table and figure in the paper.

## Installation

Python 3.10 or newer.

```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The cloud runs used Python 3.13.18, numpy 2.5.3, numba 0.68.1, scipy 1.18.1, pandas 3.0.5 and opfunu 1.0.1.

## Repository layout

| Folder | Content |
|---|---|
| `src/` | `ftma2.py` (EFTMA; `eftma_config` gives the configuration used in the paper), `algos_batch.py` (FTMA, DE, PSO, L-SHADE), `pfsp.py` (makespan, NEH with Taillard acceleration, insertion local search, IG), `qap.py` (cost, swap deltas, RoTS), `combi_eftma.py` (decoders, local search hooks, CPU-time evaluator), `engines.py` (all continuous engines and BRKGA on permutation problems) |
| `cec2017/` | Vectorised CEC2017 suite (`cec17v.py`, mirrors opfunu 1.0.1 with two bug fixes), the comparison and sensitivity scripts, and the analysis script |
| `experiments/` | Design experiments C01 to C06: IG and RoTS validation, encodings, local search and Lamarckian learning, short-RoTS hybrids on the QAP |
| `final/` | Final experiments F1 (PFSP), F1L (large VRF) and F2 (QAP, time-budget hypothesis), and the pre-registered analysis |
| `figures/` | Script for the F2 figure |
| `data/` | Taillard and VRF instances, best-known solutions, QAPLIB reference values (see `data/README.md`) |
| `results/` | Raw results of every experiment (one row per run) |
| `tests/` | Checks of the makespan, NEH, QAP deltas, RoTS and the decoders |
| `PREREG.md` | Pre-registration of the final experiments, including the log of deviations |

## Reproducing the paper

The analysis scripts read only the files in `results/` and `data/`. They do not need the QAPLIB instance files.

| Paper | Command |
|---|---|
| Table 2 (CEC2017) | `python cec2017/analyse_cec.py 10` (also `30`, `50`) |
| Table 3 (design experiments) | `python experiments/c03_analyse.py`, `python experiments/c04_analyse.py` |
| IG and RoTS validation | `python experiments/c01_analyse.py`, `python experiments/c02_analyse.py` |
| Short RoTS hybrids | `python experiments/c05_analyse.py`, `python experiments/c06_analyse.py` |
| Tables 4 to 6, H3 to H5 | `python final/analyse_final.py` (writes `results/analysis/report.md`) |
| Figure 1 | `python figures/plot_f2.py` |

The PFSP experiments can be re-run directly. The QAP experiments need the QAPLIB files (see `data/README.md`):

```
python final/run_final.py --smoke --workers 2       # quick check, about one minute
python final/run_final.py --estimate --workers 16   # CPU-time estimate
python final/run_final.py --only F2 --workers 16    # or F1, F1L; finished tasks are skipped on restart
python cec2017/run_cec.py 10 30                     # D = 10, 30 runs
python cec2017/run_sensitivity.py 10 10
```

The time budget of each run is measured as the CPU time of its own process (`time.process_time`). The numba functions are compiled before the timing starts. Because the budget is CPU time, results on another computer will differ slightly from the published ones, but the comparison between algorithms stays fair.

The test scripts are plain Python scripts, for example `python tests/test_qap.py`.

## Naming

During development the final algorithm was called **EFTMA-3**, and this name appears in `PREREG.md`, which is kept unchanged as it was registered. In the paper, the code and the result files, the algorithm is called **EFTMA**.

## Data sources

- **Taillard (1993) instances:** regenerated from the published seeds (`scripts/taillard_instances.py`).
- **Best-known solutions for Taillard and VRF:** O. Brunner, *Permutation Flow-shop: Taillard and VFR benchmarks best known solutions*, Zenodo, https://zenodo.org/records/18514248, version 13 files, CC BY 4.0.
- **VRF instances (Vallada, Ruiz and Framinan, 2015):** taken from https://github.com/jangmys/pbb (BSD 3-Clause License, see `data/LICENSE-pbb-BSD3.txt`) and stored in `data/vrf_small.npz` and `data/vrf_large.npz`.
- **QAPLIB instances:** taken from the copy in the R package qap (https://github.com/mhahsler/qap). The reference value of tai100a was updated from the QAPLIB site (last updated 27 May 2018).

The QAPLIB files are not redistributed here. `data/README.md` explains how to obtain and convert them.

## License

The code is released under the MIT License (see `LICENSE`). The data files keep the licenses of their sources.

## Citation

If you use this code, please cite the paper above (the full reference will be added after publication; see also `CITATION.cff`) and the original FTMA paper:

Z. T. Allawi, I. K. Ibraheem and A. J. Humaidi, "Fine-tuning meta-heuristic algorithm for global optimization", *Processes*, 7(10):657, 2019.
