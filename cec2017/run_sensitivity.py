"""One-at-a-time sensitivity of EFTMA on CEC2017 (p, r and the scout limit), same seeds as run_cec.py.
Usage: python cec2017/run_sensitivity.py D RUNS [WORKERS]  -> results/cec2017_sensitivity_D<D>.csv
"""
import csv, os, sys, time, warnings
from multiprocessing import Pool
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))]
warnings.simplefilter("ignore")
from cec17v import CEC17
from algos_batch import Evaluator
from ftma2 import ftma2, SENSITIVITY

CP = [0.1, 0.25, 0.5, 0.75, 1.0]


def task(args):
    D, fid, run = args
    warnings.simplefilter("ignore")
    rows = []
    for name, cfg in SENSITIVITY.items():
        ev = Evaluator(CEC17(fid, D), 10000 * D, CP)
        t0 = time.perf_counter()
        ftma2(ev, D, -100.0, 100.0, np.random.default_rng(1_000_000 * D + 1000 * fid + run), **cfg(D))
        rows.append([D, fid, run, name, ev.best, time.perf_counter() - t0] + list(ev.curve))
    return rows


if __name__ == "__main__":
    D, RUNS = int(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    out = os.path.join(ROOT, "results", f"cec2017_sensitivity_D{D}.csv")
    with open(out, "w", newline="") as fh, Pool(workers) as pool:
        w = csv.writer(fh)
        w.writerow(["D", "fid", "run", "variant", "error", "time_s"] + [f"cp{c}" for c in CP])
        for rows in pool.imap_unordered(task, [(D, f, r) for f in range(1, 30) for r in range(RUNS)]):
            w.writerows(rows); fh.flush()
    print("saved", out)
