# Data

## Included

| File | Content |
|---|---|
| `taillard.npz` | The 120 Taillard (1993) PFSP instances, regenerated from the published seeds |
| `taillard_seeds.csv` | The seeds used by `scripts/taillard_instances.py` |
| `bks/*_UB_v13.csv` | Best-known solutions for the Taillard and VRF instances, version 13, from O. Brunner, Zenodo record 18514248 (CC BY 4.0) |
| `vrf_small.npz`, `vrf_large.npz` | The 480 VRF instances of Vallada, Ruiz and Framinan (2015), converted from https://github.com/jangmys/pbb (BSD 3-Clause License, see `LICENSE-pbb-BSD3.txt`); every best-known permutation reproduces its listed makespan |
| `qaplib_check.csv` | The QAPLIB instances used, with the reference values (`sln_cost`) and the cost recomputed from the solution files (`computed`) |

## Not included (download them before re-running the QAP experiments)

1. **QAPLIB instances.** Clone https://github.com/mhahsler/qap. The `.dat` and `.sln` files are in `inst/qaplib/`.
2. **Convert and verify** (VRF_DIR is the folder `evaluation/flowshop/data/vrf_parameters/` of https://github.com/jangmys/pbb; the best-known solutions are already in `data/bks`):

   ```
   python scripts/load_benchmarks.py VRF_DIR data/bks QAPLIB_DIR data
   ```

   This writes `data/qaplib.npz` (and rewrites the two VRF files). It also checks that:
   - every best-known VRF permutation reproduces its listed makespan;
   - every QAPLIB solution reproduces its listed cost.

The reference value of tai100a in `qaplib_check.csv` (21044752) was taken from the QAPLIB website, last updated 27 May 2018. The copy in the R package has an older value.
