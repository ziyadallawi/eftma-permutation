"""Confirmation run for EFTMA with a small initial population (EFTMA-50L), see PREREG_v2.md.

Adds one engine to the finished experiments F1, F1L and F2. The task design, seeds, budgets and
the per-task code are those of final/run_final.py; only the engine list changes. Results go to
results/F1v2.csv, results/F1Lv2.csv and results/F2v2.csv, next to the existing files.

Usage (from the package root, with the same environment as run_final.py):
    python final/run_v2.py --smoke --workers 2      # quick check
    python final/run_v2.py --estimate --workers 16
    python final/run_v2.py --workers 16             # resumes if stopped
"""
import argparse, csv, os, sys, time
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import run_final as RF                                   # noqa: E402  (also sets sys.path)

NEW = "EFTMA-50L"


def register():
    """EFTMA-50L is defined in src/engines.py; kept for compatibility with the run package."""
    import engines  # noqa: F401


def warmup():
    register()
    RF.warmup()


def run_task(task):
    register()
    return RF.run_task(task)


def task_list(smoke=False):
    import numpy as np
    import taillard_instances as TI
    D = os.path.join(RF.ROOT, "data")
    T = []
    tai = [(nm, n, m) for nm, n, m, _ in TI.instances()]
    vs = np.load(os.path.join(D, "vrf_small.npz")); vl = np.load(os.path.join(D, "vrf_large.npz"))
    small = tai + [(k, vs[k].shape[1], vs[k].shape[0]) for k in vs.files]
    large = [(k, vl[k].shape[1], vl[k].shape[0]) for k in vl.files if int(k.split('_')[-1]) in RF.F1L_K]
    q = np.load(os.path.join(D, "qaplib.npz"))
    for r in range(RF.RUNS):
        for t in (30, 60):
            for nm, n, m in small:
                T.append(("F1v2", "pfsp", nm, n, m, NEW, t, r, n * m / 2 * t / 1000))
        for nm, n, m in (large if r < RF.F1L_RUNS else []):
            T.append(("F1Lv2", "pfsp", nm, n, m, NEW, 30, r, n * m / 2 * 30 / 1000))
        for t in (30, 60, 120):
            for nm in RF.QAP_SET:
                n = q[nm + "_A"].shape[0]
                T.append(("F2v2", "qap", nm, n, n, NEW + "+RoTS(4)", t, r, n * n / 2 * t / 1000))
    if smoke:
        pick = {}
        for x in T:
            pick.setdefault(x[0], x)
        T = [x[:8] + (1.0,) for x in pick.values()]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--only", choices=["F1v2", "F1Lv2", "F2v2"])
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    T = [x for x in task_list(a.smoke) if a.only is None or x[0] == a.only]
    outdir = os.path.join(RF.ROOT, "results" + ("_smoke" if a.smoke else ""))
    os.makedirs(outdir, exist_ok=True)
    done = set()
    for e in ("F1v2", "F1Lv2", "F2v2"):
        f = os.path.join(outdir, f"{e}.csv")
        if os.path.exists(f):
            done |= {(r["exp"], r["inst"], r["algo"], int(r["t"]), int(r["run"])) for r in csv.DictReader(open(f))}
    todo = [x for x in T if (x[0], x[2], x[5], x[6], x[7]) not in done]
    cpu = sum(x[8] for x in todo)
    print(f"{len(T)} tasks, {len(done)} done, {len(todo)} to run; CPU {cpu/3600:.1f} h "
          f"-> about {cpu/3600/a.workers:.1f} h wall on {a.workers} workers")
    for e in ("F1v2", "F1Lv2", "F2v2"):
        print(f"  {e}: {sum(x[8] for x in todo if x[0] == e)/3600:.1f} CPU h")
    if a.estimate or not todo:
        return
    todo.sort(key=lambda x: -x[8])
    files = {}
    with get_context("spawn").Pool(a.workers, initializer=warmup, maxtasksperchild=50) as pool:
        t0 = time.time()
        for k, row in enumerate(pool.imap_unordered(run_task, todo), 1):
            e = row[0]
            if e not in files:
                f = os.path.join(outdir, f"{e}.csv"); new = not os.path.exists(f)
                files[e] = open(f, "a", newline="")
                if new:
                    csv.writer(files[e]).writerow(RF.HEAD)
            csv.writer(files[e]).writerow(row); files[e].flush()
            if k % 50 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"{k}/{len(todo)} tasks, {el/3600:.2f} h elapsed", flush=True)
    for fh in files.values():
        fh.close()
    print("finished:", ", ".join(sorted(files)))


if __name__ == "__main__":
    main()
