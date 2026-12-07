"""C05 (option 1): EFTMA with short robust tabu search as local search on the QAP.
Same 10-instance subset and budget as C03/C04 (n*(n/2)*t ms, t = 30), 3 runs.
Configs:
  RoTS           one long Ro-TS run for the whole budget
  MS-RoTS(k)     restarts of k*n-iteration Ro-TS runs from random permutations (control:
                 shows whether EFTMA adds anything beyond restarting)
  EFTMA+RoTS(k)     EFTMA, random keys, short Ro-TS of k*n iterations after decoding
  EFTMA+RoTS(k)+lam the same with Lamarckian write-back
Usage: python c05_qap_memetic.py WORKER NWORKERS RUNS"""
import sys, os, csv, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "..", "src"), os.path.join(here, "..", "scripts")]
import numpy as np
from c03_rq1_decoders import jobs
from combi_eftma import eftma_perm
from qap import rots

def ms_rots(A, B, tl, seed, k):
    rng = np.random.default_rng(seed); n = A.shape[0]; t0 = time.process_time(); best = None
    while time.process_time() - t0 < tl:
        _, c, _ = rots(A, B, int(rng.integers(2**31 - 1)), max_iter=int(k * n))
        best = c if best is None else min(best, c)
    return best

CONF = ["RoTS", "MS-RoTS(4)", "EFTMA+RoTS(4)", "EFTMA+RoTS(4)+lam", "MS-RoTS(20)", "EFTMA+RoTS(20)+lam"]

def run(data, n, tl, seed, cfg):
    A, B = data
    if cfg == "RoTS":
        return rots(A, B, seed, time_limit_s=tl)[1]
    k = int(cfg.split("(")[1].split(")")[0])
    if cfg.startswith("MS"):
        return ms_rots(A, B, tl, seed, k)
    return eftma_perm("qap", data, n, tl, seed, decoder="rk", ls=f"rots:{k}", lamarck=cfg.endswith("+lam"))[1]

if __name__ == "__main__":
    w, nw, runs = map(int, sys.argv[1:4])
    out = os.path.join(here, "..", "results", f"c05_qap_w{w}.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["inst"], r["config"], int(r["run"])) for r in csv.DictReader(open(out))}
    f = open(out, "a", newline=""); wr = csv.writer(f)
    if not done: wr.writerow(["problem", "inst", "n", "config", "run", "seed", "cost", "budget_s"]); f.flush()
    tasks = [(nm, n, d, tl, c, r) for r in range(runs) for p, nm, n, d, tl in jobs() if p == "qap" for c in CONF]
    for k, (nm, n, d, tl, c, r) in enumerate(tasks):
        if k % nw != w or (nm, c, r) in done: continue
        seed = 100003 * r + 7 * n + len(nm)
        wr.writerow(["qap", nm, n, c, r, seed, run(d, n, tl, seed, c), round(tl, 2)]); f.flush()
