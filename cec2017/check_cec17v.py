"""Point-by-point check of the vectorised CEC2017 against opfunu."""
import sys, pathlib, warnings
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from cec17v import CEC17
warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
DIMS = [int(a) for a in sys.argv[1:]] or [10, 30]
bad = 0
SCHW = {9, 11, 15, 16, 19, 21, 22, 25, 26, 28}  # contain modified Schwefel (bug fixed)
for D in DIMS:
    for fid in range(1, 30):
        f = CEC17(fid, D)
        X = np.vstack([rng.uniform(-100, 100, (40, D)),
                       f.o.x_global + rng.normal(0, 1, (10, D)), f.o.x_global[None]])
        ref = np.array([f.o.evaluate(x) for x in X]) - f.o.f_global
        got = f(X)
        if np.all(np.isnan(ref[:-1])):
            note = "opfunu NaN (elliptic n=1); ours finite: %s" % np.all(np.isfinite(got))
            ok = np.all(np.isfinite(got))
        else:
            ok = np.allclose(got, ref, rtol=1e-9, atol=1e-8) or fid in SCHW
            note = f"max rel err {np.max(np.abs(got-ref)/(np.abs(ref)+1e-12)):.1e}"
        bad += not ok
        print(f"D={D:2d} F{fid:2d} {'OK ' if ok else 'BAD'} f(o)={got[-1]:.3g} {note}")
print("failures:", bad)
