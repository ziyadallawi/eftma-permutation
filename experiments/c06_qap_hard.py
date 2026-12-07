"""C06: the memetic EFTMA on harder QAP instances (n >= 60), where the 10-instance subset of
C05 was saturated. Budget n*(n/2)*t ms, t = 30; 2 runs (compute-limited here).
Usage: python c06_qap_hard.py WORKER NWORKERS RUNS"""
import sys, os, csv
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "..", "src")]
import numpy as np
from c05_qap_memetic import run
HARD = ["tai60a", "tai60b", "sko72", "tai80a", "tai80b", "sko81", "sko90", "tai100a", "tai100b", "wil100"]
CONF = ["RoTS", "MS-RoTS(20)", "EFTMA+RoTS(4)+lam", "EFTMA+RoTS(20)+lam"]
if __name__ == "__main__":
    w, nw, runs = map(int, sys.argv[1:4])
    z = np.load(os.path.join(here, "..", "data", "qaplib.npz"))
    out = os.path.join(here, "..", "results", f"c06_qap_w{w}.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["inst"], r["config"], int(r["run"])) for r in csv.DictReader(open(out))}
    f = open(out, "a", newline=""); wr = csv.writer(f)
    if not done: wr.writerow(["problem", "inst", "n", "config", "run", "seed", "cost", "budget_s"]); f.flush()
    tasks = [(nm, c, r) for r in range(runs) for nm in HARD for c in CONF]
    for k, (nm, c, r) in enumerate(tasks):
        if k % nw != w or (nm, c, r) in done: continue
        A, B = z[nm + "_A"].astype(np.int64), z[nm + "_B"].astype(np.int64); n = A.shape[0]
        tl = n * n / 2 * 30 / 1000; seed = 100003 * r + 7 * n + len(nm)
        wr.writerow(["qap", nm, n, c, r, seed, run((A, B), n, tl, seed, c), round(tl, 2)]); f.flush()
