"""CEC2017 comparison: EFTMA, FTMA, DE, PSO and L-SHADE (29 functions, opfunu numbering).

Budget 10000*D evaluations, bounds [-100, 100]; every algorithm uses the same seed in a run.
Usage: python cec2017/run_cec.py D RUNS [WORKERS]     e.g.  python cec2017/run_cec.py 10 30 8
Writes results/cec2017_runs_D<D>.csv (final error and best-so-far error at checkpoints).
"""
import csv, os, sys, time, warnings
from multiprocessing import Pool
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))]
warnings.simplefilter("ignore")
from cec17v import CEC17
from algos_batch import ALGOS, Evaluator

CP = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def task(args):
    D, fid, run = args
    warnings.simplefilter("ignore")
    f = CEC17(fid, D)
    rows = []
    for name, alg in ALGOS.items():
        seed = 1_000_000 * D + 1000 * fid + run
        ev = Evaluator(f, 10000 * D, CP)
        t0 = time.perf_counter()
        alg(ev, D, -100.0, 100.0, np.random.default_rng(seed))
        rows.append([D, fid, run, name, seed, ev.best, time.perf_counter() - t0, ev.nfe] + list(ev.curve))
    return rows


if __name__ == "__main__":
    D, RUNS = int(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    out = os.path.join(ROOT, "results", f"cec2017_runs_D{D}.csv")
    tasks = [(D, fid, r) for fid in range(1, 30) for r in range(RUNS)]
    with open(out, "w", newline="") as fh, Pool(workers) as pool:
        w = csv.writer(fh)
        w.writerow(["D", "fid", "run", "alg", "seed", "error", "time_s", "nfe"] + [f"cp{c}" for c in CP])
        for k, rows in enumerate(pool.imap_unordered(task, tasks)):
            w.writerows(rows); fh.flush()
            if k % 29 == 0:
                print(f"{k + 1}/{len(tasks)} tasks", flush=True)
    print("saved", out)
