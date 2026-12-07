"""Read VRF (PFSP) and QAPLIB instance files into NumPy arrays and verify them.

VRF files (Vallada, Ruiz & Framinan 2015), as distributed in github.com/jangmys/pbb
(evaluation/flowshop/data/vrf_parameters/VFR<n>_<m>_<k>_Gap.txt):
    first line "n m", then n lines "0 p0 1 p1 ... (m-1) p(m-1)" (machine index, time).
Check: makespan of the best-known permutation in VFR{small,large}_UB_v13.csv
must equal its listed UB.

QAPLIB files (as bundled in the R package github.com/mhahsler/qap, inst/qaplib):
    .dat = n, matrix A, matrix B;  .sln = n, cost, permutation (1-based).
Check: sum_ij A[i,j] * B[p(i), p(j)] must equal the listed cost.

Usage: python load_benchmarks.py VRF_DIR BKS_DIR QAPLIB_DIR OUT_DIR
"""
import os
import sys
import numpy as np
import pandas as pd


def read_vrf(path):
    tok = open(path).read().split()
    n, m = int(tok[0]), int(tok[1])
    vals = np.array(tok[2:2 + 2 * n * m], dtype=np.int64).reshape(n, m, 2)
    assert (vals[:, :, 0] == np.arange(m)).all(), path
    return vals[:, :, 1].T.copy()          # m x n, P[machine, job]


def makespan(P, perm):
    C = np.zeros(P.shape[0], dtype=np.int64)
    for j in perm:
        C[0] += P[0, j]
        for i in range(1, P.shape[0]):
            C[i] = max(C[i], C[i - 1]) + P[i, j]
    return int(C[-1])


def read_qap_dat(path):
    tok = open(path).read().split()
    n = int(tok[0])
    v = np.array(tok[1:1 + 2 * n * n], dtype=np.int64)
    return v[:n * n].reshape(n, n), v[n * n:].reshape(n, n)


def read_qap_sln(path):
    tok = open(path).read().replace(",", " ").split()
    n, cost = int(tok[0]), int(tok[1])
    perm = np.array(tok[2:2 + n], dtype=np.int64)
    if perm.min() == 1:          # standard 1-based; a few files (e.g. tai40a) are 0-based
        perm = perm - 1
    assert sorted(perm) == list(range(n)), path
    return cost, perm


def qap_cost(A, B, p):
    return int((A * B[np.ix_(p, p)]).sum())


def main(vrf_dir, bks_dir, qap_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # ---- VRF ----
    for part in ("small", "large"):
        bks = pd.read_csv(os.path.join(bks_dir, f"VFR{part}_UB_v13.csv"))
        store, bad = {}, []
        for r in bks.itertuples():
            P = read_vrf(os.path.join(vrf_dir, f"{r.Name}_Gap.txt"))
            assert P.shape == (r.m, r.n), r.Name
            c = makespan(P, [int(x) - 1 for x in r.Permutation.split()])
            if c != r.UB:
                bad.append((r.Name, c, r.UB))
            store[r.Name] = P
        np.savez_compressed(os.path.join(out_dir, f"vrf_{part}.npz"), **store)
        print(f"VRF {part}: {len(store) - len(bad)}/{len(store)} reproduce v13 UB", bad[:5])

    # ---- QAPLIB ----
    names = sorted(f[:-4] for f in os.listdir(qap_dir) if f.endswith(".dat"))
    store, rows = {}, []
    for nm in names:
        A, B = read_qap_dat(os.path.join(qap_dir, nm + ".dat"))
        store[nm + "_A"], store[nm + "_B"] = A, B
        sln = os.path.join(qap_dir, nm + ".sln")
        if not os.path.exists(sln):
            rows.append((nm, A.shape[0], None, None, "no .sln"))
            continue
        cost, p = read_qap_sln(sln)
        c1, c2 = qap_cost(A, B, p), qap_cost(B, A, p)
        status = "ok" if c1 == cost else ("ok (B,A order)" if c2 == cost else "MISMATCH")
        rows.append((nm, A.shape[0], cost, c1, status))
    np.savez_compressed(os.path.join(out_dir, "qaplib.npz"), **store)
    df = pd.DataFrame(rows, columns=["name", "n", "sln_cost", "computed", "status"])
    df.to_csv(os.path.join(out_dir, "qaplib_check.csv"), index=False)
    print("QAPLIB:", len(names), "instances;", df.status.value_counts().to_dict())
    print(df[~df.status.str.startswith("ok")].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
