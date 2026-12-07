"""C01: validate the rebuilt IG_RS_LS on the 120 Taillard instances (gate 2).
Protocol of Ruiz & Stützle (2007): CPU time n*(m/2)*t ms, t = 60.
Usage: python c01_ig_validation.py WORKER NWORKERS RUNS T"""
import sys, os, csv, time
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "src"), os.path.join(os.path.dirname(__file__), "..", "scripts")]
import taillard_instances as TI
from pfsp import iterated_greedy
w, nw, runs, t = map(int, sys.argv[1:5])
out = os.path.join(os.path.dirname(__file__), "..", "results", f"c01_ig_t{t}_w{w}.csv")
done = set()
if os.path.exists(out):
    done = {(r["inst"], int(r["run"])) for r in csv.DictReader(open(out))}
f = open(out, "a", newline=""); wr = csv.writer(f)
if not done: wr.writerow(["inst", "n", "m", "run", "seed", "cmax", "iters", "cpu_s"]); f.flush()
jobs = [(nm, n, m, P, r) for r in range(runs) for nm, n, m, P in TI.instances()]
for k, (nm, n, m, P, r) in enumerate(jobs):
    if k % nw != w or (nm, r) in done: continue
    seed = 1000 * int(nm[2:]) + r
    c0 = time.process_time()
    _, c, it = iterated_greedy(P, n * m / 2 * t / 1000.0, seed)
    wr.writerow([nm, n, m, r, seed, c, it, round(time.process_time() - c0, 2)]); f.flush()
