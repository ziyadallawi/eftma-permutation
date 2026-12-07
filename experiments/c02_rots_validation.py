"""C02: validate the rebuilt RoTS against Stützle & Hoos (2000), Tables 10-11:
Ro-TS stopped after 1000*n iterations, 10 independent runs, average % excess over BKS.
Usage: python c02_rots_validation.py RUNS"""
import sys, os, csv
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "src")]
import numpy as np
from qap import rots
REF = {  # Ro-TS average % excess as printed in Stützle & Hoos (2000), FGCS 16, Tables 10-11
 "tai20a": .108, "tai25a": .274, "tai30a": .426, "tai35a": .589, "tai40a": .990, "tai50a": 1.125,
 "tai60a": 1.203, "tai80a": .900, "nug30": .013, "sko42": .025, "sko49": .076, "sko56": .088,
 "sko64": .071, "sko72": .146, "sko81": .136, "sko90": .128, "bur26a-h": .002, "kra30a": .268,
 "kra30b": .023, "ste36a": .155, "ste36b": .081, "tai20b": 0.0, "tai25b": 0.0, "tai30b": .107,
 "tai35b": .064, "tai40b": .531, "tai50b": .342, "tai60b": .417, "tai80b": 1.031, "tai100b": .512}
if __name__ == "__main__":
    runs = int(sys.argv[1])
    here = os.path.dirname(__file__)
    z = np.load(os.path.join(here, "..", "data", "qaplib.npz"))
    out = os.path.join(here, "..", "results", "c02_rots.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["inst"], int(r["run"])) for r in csv.DictReader(open(out))}
    f = open(out, "a", newline=""); wr = csv.writer(f)
    if not done: wr.writerow(["group", "inst", "n", "run", "seed", "cost", "iters"]); f.flush()
    insts = []
    for g in REF:
        names = [f"bur26{c}" for c in "abcdefgh"] if g == "bur26a-h" else [g]
        insts += [(g, nm) for nm in names]
    for r in range(runs):
        for g, nm in insts:
            if (nm, r) in done: continue
            A, B = z[nm + "_A"], z[nm + "_B"]; n = A.shape[0]
            _, c, it = rots(A, B, seed=7919 * r + n, max_iter=1000 * n)
            wr.writerow([g, nm, n, r, 7919 * r + n, c, it]); f.flush()
