"""C04 (RQ2, RQ3): EFTMA with local search, with and without Lamarckian write-back,
on the same subset and budget as C03 (t = 30, 5 runs). Also IG_RS_LS / RoTS on the same budget
as a reference point (not the final comparison).
Usage: python c04_rq23_ls_lamarck.py WORKER NWORKERS RUNS"""
import sys, os, csv
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "..", "src"), os.path.join(here, "..", "scripts")]
from c03_rq1_decoders import jobs
from combi_eftma import eftma_perm
from pfsp import iterated_greedy
from qap import rots
CONF = {"pfsp": ["rk+ls", "rk+ls+lam", "neh+ls", "neh+ls+lam", "IG"],
        "qap": ["rk+ls", "rk+ls+lam", "RoTS"]}

def run(prob, data, n, tl, seed, cfg):
    if cfg == "IG":
        return iterated_greedy(data, tl, seed)[1]
    if cfg == "RoTS":
        return rots(data[0], data[1], seed, time_limit_s=tl)[1]
    dec = cfg.split("+")[0]
    return eftma_perm(prob, data, n, tl, seed, decoder=dec, ls=True, lamarck=cfg.endswith("+lam"))[1]

if __name__ == "__main__":
    w, nw, runs = map(int, sys.argv[1:4])
    out = os.path.join(here, "..", "results", f"c04_rq23_w{w}.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["inst"], r["config"], int(r["run"])) for r in csv.DictReader(open(out))}
    f = open(out, "a", newline=""); wr = csv.writer(f)
    if not done: wr.writerow(["problem", "inst", "n", "config", "run", "seed", "cost", "budget_s"]); f.flush()
    tasks = [(p, nm, n, d, tl, c, r) for r in range(runs) for p, nm, n, d, tl in jobs() for c in CONF[p]]
    for k, (p, nm, n, d, tl, c, r) in enumerate(tasks):
        if k % nw != w or (nm, c, r) in done: continue
        seed = 100003 * r + 7 * n + len(nm)
        wr.writerow([p, nm, n, c, r, seed, run(p, d, n, tl, seed, c), round(tl, 2)]); f.flush()
