"""Final experiments of the EFTMA combinatorial study (pre-registered in PREREG.md).

Runs every (experiment, instance, algorithm, t, run) task in parallel worker processes,
one task per process at a time, and appends one row per finished task to
results/<experiment>.csv. Re-running the same command resumes: finished tasks are skipped.

Usage (from the package root):
    python final/run_final.py --estimate                 # CPU-time estimate only
    python final/run_final.py --workers 16               # everything
    python final/run_final.py --workers 16 --only F2     # one experiment
    python final/run_final.py --workers 2 --smoke        # 2-minute check, tiny budgets

Budgets are CPU seconds per run (time.process_time), so runs are not disturbed by other
processes; keep --workers <= the number of physical cores so that each run has a core.
"""
import argparse, csv, os, sys, time
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
RUNS = 10
# F1L reduced to an exploratory run (deviation logged in PREREG.md, 2026-12-07):
# instances k = 1, 2 of each (n, m) group of VRF-large (48 instances), 3 runs.
F1L_K = (1, 2)
F1L_RUNS = 3

# ------------------------------------------------------------------ experiment design
PFSP_ENGINES = ["EFTMA", "BRKGA", "L-SHADE", "DE", "PSO", "FTMA"]      # all: rk + insertion LS + Lamarckian
PFSP_LARGE = ["EFTMA", "BRKGA", "L-SHADE", "IG"]
QAP_SET = ["tai20a", "tai25a", "tai30a", "tai35a", "tai40a", "tai50a", "tai60a", "tai80a", "tai100a",
           "nug30", "sko42", "sko49", "sko56", "sko64", "sko72", "sko81", "sko90", "sko100a", "wil100",
           "bur26a", "bur26b", "bur26c", "bur26d", "bur26e", "bur26f", "bur26g", "bur26h",
           "kra30a", "kra30b", "ste36a", "ste36b",
           "tai20b", "tai25b", "tai30b", "tai35b", "tai40b", "tai50b", "tai60b", "tai80b", "tai100b"]
QAP_CONF = ["RoTS", "MS-RoTS(20)", "EFTMA+RoTS(4)", "EFTMA+RoTS(20)", "BRKGA+RoTS(4)", "L-SHADE+RoTS(4)"]


def task_list(smoke=False):
    import numpy as np
    import taillard_instances as TI
    D = os.path.join(ROOT, "data")
    T = []                                    # (exp, problem, inst, n, m, algo, t, run, budget_s)
    tai = [(nm, n, m) for nm, n, m, _ in TI.instances()]
    vs = np.load(os.path.join(D, "vrf_small.npz")); vl = np.load(os.path.join(D, "vrf_large.npz"))
    small = tai + [(k, vs[k].shape[1], vs[k].shape[0]) for k in vs.files]
    large = [(k, vl[k].shape[1], vl[k].shape[0]) for k in vl.files if int(k.split('_')[-1]) in F1L_K]
    qf = os.path.join(D, "qaplib.npz")
    q = np.load(qf) if os.path.exists(qf) else None
    if q is None:
        print("data/qaplib.npz not found: F2 (QAP) tasks are skipped, see data/README.md")
    for r in range(RUNS):
        for t in (30, 60):
            for nm, n, m in small:
                for a in PFSP_ENGINES + ["IG"]:
                    T.append(("F1", "pfsp", nm, n, m, a, t, r, n * m / 2 * t / 1000))
        for nm, n, m in (large if r < F1L_RUNS else []):
            for a in PFSP_LARGE:
                T.append(("F1L", "pfsp", nm, n, m, a, 30, r, n * m / 2 * 30 / 1000))
        for t in ((30, 60, 120) if q is not None else ()):
            for nm in QAP_SET:
                n = q[nm + "_A"].shape[0]
                for a in QAP_CONF:
                    T.append(("F2", "qap", nm, n, n, a, t, r, n * n / 2 * t / 1000))
    if smoke:
        pick = {}
        for x in T:
            pick.setdefault((x[0], x[5]), x)
        T = [x[:8] + (1.0,) for x in pick.values()]
    return T


# ------------------------------------------------------------------ one task
_DATA = {}


def _load(problem, inst):
    import numpy as np
    key = (problem, inst)
    if key not in _DATA:
        D = os.path.join(ROOT, "data")
        if problem == "pfsp":
            if inst.startswith("Ta"):
                import taillard_instances as TI
                _DATA.update({("pfsp", nm): P for nm, _, _, P in TI.instances()})
            else:
                f = "vrf_small.npz" if int(inst.split("_")[0][3:]) < 100 else "vrf_large.npz"
                _DATA[key] = np.load(os.path.join(D, f))[inst].astype(np.int64)
        else:
            q = np.load(os.path.join(D, "qaplib.npz"))
            _DATA[key] = (q[inst + "_A"].astype(np.int64), q[inst + "_B"].astype(np.int64))
    return _DATA[key]


def run_task(task):
    exp, problem, inst, n, m, algo, t, r, budget = task
    import numpy as np
    from engines import solve
    from pfsp import iterated_greedy, makespan
    from qap import rots, qap_cost
    data = _load(problem, inst)
    seed = 1_000_003 * r + 10_007 * t + sum(map(ord, inst)) * 31 + len(algo)
    c0 = time.process_time()
    if algo == "IG":
        perm, cost, _ = iterated_greedy(data, budget, seed)
    elif algo == "RoTS":
        perm, cost, _ = rots(data[0], data[1], seed, time_limit_s=budget)
    elif algo.startswith("MS-RoTS"):
        k = int(algo.split("(")[1][:-1]); rng = np.random.default_rng(seed); cost = None
        while time.process_time() - c0 < budget:
            p, c, _ = rots(data[0], data[1], int(rng.integers(2**31 - 1)), max_iter=k * n)
            if cost is None or c < cost:
                perm, cost = p, c
    elif problem == "qap":
        eng, k = algo.split("+RoTS(")
        perm, cost = solve(eng, "qap", data, n, budget, seed, ls=f"rots:{int(k[:-1])}", lamarck=True)
    else:
        perm, cost = solve(algo, "pfsp", data, n, budget, seed, ls=True, lamarck=True)
    check = makespan(data, perm) if problem == "pfsp" else qap_cost(data[0], data[1], perm)
    assert int(check) == int(cost), (task, check, cost)          # every reported value is re-verified
    return task[:8] + (round(budget, 3), int(cost), round(time.process_time() - c0, 2), seed)


def warmup():
    """Compile every numba kernel once per worker, before any timed run, so that JIT
    compilation (or cache loading) is never charged to an algorithm's CPU budget."""
    import numpy as np
    from engines import solve
    from pfsp import iterated_greedy
    from qap import rots
    rng = np.random.default_rng(0)
    P = rng.integers(1, 100, (3, 6)).astype(np.int64)
    A = rng.integers(0, 9, (6, 6)).astype(np.int64); B = rng.integers(0, 9, (6, 6)).astype(np.int64)
    iterated_greedy(P, 0.05, 0)
    rots(A, B, 0, max_iter=30)
    solve("EFTMA", "pfsp", P, 6, 0.05, 0)
    solve("EFTMA", "qap", (A, B), 6, 0.05, 0, ls="rots:2")


# ------------------------------------------------------------------ driver
HEAD = ["exp", "problem", "inst", "n", "m", "algo", "t", "run", "budget_s", "cost", "cpu_s", "seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--only", choices=["F1", "F1L", "F2"])
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    T = [x for x in task_list(a.smoke) if a.only is None or x[0] == a.only]
    outdir = os.path.join(ROOT, "results" + ("_smoke" if a.smoke else ""))
    os.makedirs(outdir, exist_ok=True)
    done = set()
    for e in ("F1", "F1L", "F2"):
        f = os.path.join(outdir, f"{e}.csv")
        if os.path.exists(f):
            done |= {(row["exp"], row["inst"], row["algo"], int(row["t"]), int(row["run"])) for row in csv.DictReader(open(f))}
    todo = [x for x in T if (x[0], x[2], x[5], x[6], x[7]) not in done]
    cpu = sum(x[8] for x in todo)
    print(f"{len(T)} tasks, {len(done)} done, {len(todo)} to run; CPU {cpu/3600:.1f} h "
          f"-> about {cpu/3600/a.workers:.1f} h wall on {a.workers} workers")
    for e in ("F1", "F1L", "F2"):
        c = sum(x[8] for x in todo if x[0] == e)
        print(f"  {e}: {c/3600:.1f} CPU h")
    if a.estimate or not todo:
        return
    todo.sort(key=lambda x: -x[8])            # longest first: better load balance
    files = {}
    with get_context("spawn").Pool(a.workers, initializer=warmup, maxtasksperchild=50) as pool:
        t0, k = time.time(), 0
        for row in pool.imap_unordered(run_task, todo):
            e = row[0]
            if e not in files:
                f = os.path.join(outdir, f"{e}.csv"); new = not os.path.exists(f)
                files[e] = open(f, "a", newline="")
                if new:
                    csv.writer(files[e]).writerow(HEAD)
            csv.writer(files[e]).writerow(row); files[e].flush()
            k += 1
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} tasks, {(time.time()-t0)/3600:.2f} h elapsed", flush=True)


if __name__ == "__main__":
    main()
