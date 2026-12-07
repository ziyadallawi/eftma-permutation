"""Taillard (1993) PFSP instances Ta001-Ta120, regenerated from the published time seeds.

Generator: Taillard, E. (1993). Benchmarks for basic scheduling problems. EJOR 64, 278-285.
Processing times p[i, j] (machine i, job j) are U[1, 99] from Taillard's LCG.

Verification (2026-12-04): for all 120 instances, the makespan of the best-known
permutation in Taillard_UB_Schedules_v13.csv equals its listed UB exactly.
Seeds Ta001-Ta090 and Ta101-Ta120 were taken from the R package jmsallan/combheuristics
(its stored matrices also match this generator exactly); seeds Ta091-Ta100 were read from
the Taillard (1993) paper and confirmed by the same UB check.

Usage:  python taillard_instances.py [path/to/Taillard_UB_Schedules_v13.csv]
"""
import sys
import numpy as np

SIZES = [(20, 5), (20, 10), (20, 20), (50, 5), (50, 10), (50, 20),
         (100, 5), (100, 10), (100, 20), (200, 10), (200, 20), (500, 20)]

SEEDS = [
    873654221, 379008056, 1866992158, 216771124, 495070989, 402959317, 1369363414, 2021925980, 573109518, 88325120,
    587595453, 1401007982, 873136276, 268827376, 1634173168, 691823909, 73807235, 1273398721, 2065119309, 1672900551,
    479340445, 268827376, 1958948863, 918272953, 555010963, 2010851491, 1519833303, 1748670931, 1923497586, 1829909967,
    1328042058, 200382020, 496319842, 1203030903, 1730708564, 450926852, 1303135678, 1273398721, 587288402, 248421594,
    1958948863, 575633267, 655816003, 1977864101, 93805469, 1803345551, 49612559, 1899802599, 2013025619, 578962478,
    1539989115, 691823909, 655816003, 1315102446, 1949668355, 1923497586, 1805594913, 1861070898, 715643788, 464843328,
    896678084, 1179439976, 1122278347, 416756875, 267829958, 1835213917, 1328833962, 1418570761, 161033112, 304212574,
    1539989115, 655816003, 960914243, 1915696806, 2013025619, 1168140026, 1923497586, 167698528, 1528387973, 993794175,
    450926852, 1462772409, 1021685265, 83696007, 508154254, 1861070898, 26482542, 444956424, 2115448041, 118254244,
    471503978, 1215892992, 135346136, 1602504050, 160037322, 551454346, 519485142, 383947510, 1968171878, 540872513,
    2013025619, 475051709, 914834335, 810642687, 1019331795, 2056065863, 1342855162, 1325809384, 1988803007, 765656702,
    1368624604, 450181436, 1927888393, 1759567256, 606425239, 19268348, 1298201670, 2041736264, 379756761, 28837162,
]


def generate(seed, n, m):
    """Return the m x n processing-time matrix for one Taillard instance."""
    a, b, c, M = 16807, 127773, 2836, 2**31 - 1
    P = np.zeros((m, n), dtype=np.int64)
    s = seed
    for i in range(m):
        for j in range(n):
            k = s // b
            s = a * (s % b) - k * c
            if s < 0:
                s += M
            P[i, j] = 1 + int(np.floor(s / M * 99))
    return P


def instances():
    """Yield (name, n, m, P) for Ta001..Ta120."""
    for idx, seed in enumerate(SEEDS):
        n, m = SIZES[idx // 10]
        yield f"Ta{idx + 1:03d}", n, m, generate(seed, n, m)


def makespan(P, perm):
    C = np.zeros(P.shape[0])
    for j in perm:
        C[0] += P[0, j]
        for i in range(1, P.shape[0]):
            C[i] = max(C[i], C[i - 1]) + P[i, j]
    return int(C[-1])


if __name__ == "__main__":
    import pandas as pd
    bks = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "Taillard_UB_Schedules_v13.csv").set_index("Name")
    bad = 0
    for name, n, m, P in instances():
        r = bks.loc[name]
        assert (r.n, r.m) == (n, m), name
        c = makespan(P, [int(x) - 1 for x in r.Permutation.split()])
        if c != r.UB:
            bad += 1
            print("MISMATCH", name, c, r.UB)
    print(f"{120 - bad}/120 instances reproduce the v13 best-known makespan")
