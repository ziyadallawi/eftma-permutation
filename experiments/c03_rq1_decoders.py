"""C03 (RQ1): EFTMA encodings without local search, on a representative subset.
PFSP: 2 Taillard instances per size group (24) + 1 VRF-small instance per (n, m) with n>=20 (20).
QAP:  10 QAPLIB instances. Budget: PFSP n*(m/2)*t ms; QAP n*(n/2)*t ms; t = 30. 5 runs.
Usage: python c03_rq1_decoders.py WORKER NWORKERS RUNS"""
import sys, os, csv, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "src"), os.path.join(here, "..", "scripts")]
import numpy as np
import taillard_instances as TI
from combi_eftma import eftma_perm
T = 30
QAP_SET = ["nug30", "kra30a", "tai30a", "ste36a", "tai35b", "tai40a", "sko49", "tai50a", "tai50b", "tai60b"]

def jobs():
    J = []
    tai = list(TI.instances())
    for g in range(12):
        for nm, n, m, P in tai[10 * g: 10 * g + 2]:
            J.append(("pfsp", nm, n, P, n * m / 2 * T / 1000))
    vrf = np.load(os.path.join(here, "..", "data", "vrf_small.npz"))
    for n in (20, 30, 40, 50, 60):
        for m in (5, 10, 15, 20):
            nm = f"VFR{n}_{m}_1"; P = vrf[nm]
            J.append(("pfsp", nm, n, P, n * m / 2 * T / 1000))
    q = np.load(os.path.join(here, "..", "data", "qaplib.npz"))
    for nm in QAP_SET:
        A, B = q[nm + "_A"], q[nm + "_B"]; n = A.shape[0]
        J.append(("qap", nm, n, (A.astype(np.int64), B.astype(np.int64)), n * n / 2 * T / 1000))
    return J

if __name__ == "__main__":
    w, nw, runs = map(int, sys.argv[1:4])
    out = os.path.join(here, "..", "results", f"c03_rq1_w{w}.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["inst"], r["decoder"], int(r["run"])) for r in csv.DictReader(open(out))}
    f = open(out, "a", newline=""); wr = csv.writer(f)
    if not done: wr.writerow(["problem", "inst", "n", "decoder", "run", "seed", "cost", "budget_s"]); f.flush()
    tasks = []
    for r in range(runs):
        for prob, nm, n, data, tl in jobs():
            for dec in (("rk", "lehmer", "neh") if prob == "pfsp" else ("rk", "lehmer")):
                tasks.append((prob, nm, n, data, tl, dec, r))
    for k, (prob, nm, n, data, tl, dec, r) in enumerate(tasks):
        if k % nw != w or (nm, dec, r) in done: continue
        seed = 100003 * r + 7 * n + len(nm)
        _, c = eftma_perm(prob, data, n, tl, seed, decoder=dec)
        wr.writerow([prob, nm, n, dec, r, seed, c, round(tl, 2)]); f.flush()
