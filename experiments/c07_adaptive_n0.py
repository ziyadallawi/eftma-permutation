"""C07: cost-aware initial population for EFTMA (see c07_PLAN.md).
Usage: python experiments/c07_adaptive_n0.py WORKERS RUNS"""
import sys, os, csv, time
from multiprocessing import get_context
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "..", "src"), os.path.join(here, "..", "scripts")]

PFSP_CONF = ["EFTMA", "EFTMA-A(0.02)", "EFTMA-A(0.05)", "EFTMA-A(0.10)", "FTMA", "BRKGA"]
QAP_CONF = ["EFTMA", "EFTMA-A(0.05)", "BRKGA"]


def _register():
    import engines
    from ftma2 import ftma2, eftma_a_config
    for f in (0.02, 0.05, 0.10):
        engines.ENGINES[f"EFTMA-A({f:.2f})"] = (lambda f: lambda ev, D, lb, ub, rng:
                                                 ftma2(ev, D, lb, ub, rng, **eftma_a_config(D, f)))(f)
    return engines


def warmup():
    import numpy as np
    eng = _register()
    P = np.random.default_rng(0).integers(1, 100, (5, 6)).astype(np.int64)
    eng.solve("EFTMA-A(0.05)", "pfsp", P, 6, 0.05, 0)
    A = np.random.default_rng(1).integers(0, 9, (6, 6)).astype(np.int64)
    eng.solve("EFTMA", "qap", (A, A.T.copy()), 6, 0.05, 0, ls="rots:2")


def task(t):
    import numpy as np
    from combi_eftma import TimeEvaluator
    eng = _register()
    p, nm, n, data, tl, cfg, r = t
    seed = 100003 * r + 7 * n + len(nm)
    t0 = time.process_time()
    ls = True if p == "pfsp" else "rots:4"
    # same as engines.solve, but keeps the evaluator to read the chosen N0
    eng._seed_pfsp(seed); eng._seed_qap(seed); np.random.seed(seed % (2**32 - 1))
    ev = TimeEvaluator(eng.make_cost(p, data, "rk", ls, True), tl)
    eng.ENGINES[cfg](ev, n, 0.0, 1.0, np.random.default_rng(seed))
    return [p, nm, n, cfg, r, seed, int(ev.best_cost), round(tl, 2),
            getattr(ev, "n0", ""), round(time.process_time() - t0, 2)]


if __name__ == "__main__":
    from c03_rq1_decoders import jobs
    workers, runs = int(sys.argv[1]), int(sys.argv[2])
    out = os.path.join(here, "..", "results", "c07_adaptive_n0.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["inst"], r["config"], int(r["run"])) for r in csv.DictReader(open(out))}
    tasks = [(p, nm, n, d, tl, c, r) for r in range(runs) for p, nm, n, d, tl in jobs()
             for c in (PFSP_CONF if p == "pfsp" else QAP_CONF) if (nm, c, r) not in done]
    tasks.sort(key=lambda t: -t[4])                 # long tasks first
    new = not done
    with open(out, "a", newline="") as fh, get_context("spawn").Pool(workers, initializer=warmup) as pool:
        w = csv.writer(fh)
        if new:
            w.writerow(["problem", "inst", "n", "config", "run", "seed", "cost", "budget_s", "n0", "cpu_s"])
        for k, row in enumerate(pool.imap_unordered(task, tasks)):
            w.writerow(row); fh.flush()
            if k % 20 == 0:
                print(f"{k + 1}/{len(tasks)}", flush=True)
    print("done", out)
