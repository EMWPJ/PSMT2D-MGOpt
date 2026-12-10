#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Reference SimPEG 2D MT benchmark script reproducing the exact SimPEG mesh and solver
configurations documented in Section 5.1 and ESM Table S7 for M1, M2, M3, M4, and COPROD2.

Requires: simpeg>=0.25, discretize>=0.12, pymatsolver>=0.4 (MUMPS or SolverLU), numpy, scipy.

Usage:
  # Verify exact Table S7 mesh dimensions across all 5 cases without running inversions
  python3 scripts/run_simpeg_benchmarks.py --verify-meshes

  # Run a specific benchmark
  python3 scripts/run_simpeg_benchmarks.py --case m1_commemi2d1 --out-dir /tmp/simpeg_m1
  python3 scripts/run_simpeg_benchmarks.py --case coprod2 --out-dir /tmp/simpeg_coprod2
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

REPO = pathlib.Path(__file__).resolve().parent.parent

# Exact mesh, iteration-cap, and stopping settings matching ESM Table S7.
CASE_CONFIGS = {
    "m1_commemi2d1": {
        "builder": "m1_m2",
        "rho0": 100.0, "max_iter": 30, "plateau": False, "seed": 20261118,
        "expected_shape": (148, 61), "expected_active": 7252,
    },
    "m2_threeblock": {
        "builder": "m1_m2",
        "rho0": 100.0, "max_iter": 30, "plateau": False, "seed": 20261118,
        "expected_shape": (198, 84), "expected_active": 13266,
    },
    "m3_dipping": {
        "builder": "m3_m4",
        "rho0": 100.0, "max_iter": 30, "plateau": False, "seed": 20261204,
        "expected_shape": (118, 60), "expected_active": 5428,
    },
    "m4_continuous": {
        "builder": "m3_m4",
        "rho0": 100.0, "max_iter": 30, "plateau": False, "seed": 20261205,
        "expected_shape": (118, 60), "expected_active": 5428,
    },
    "coprod2": {
        "builder": "coprod2",
        "rho0": 4.9, "max_iter": 100, "plateau": True, "seed": 20261205,
        "expected_shape": (178, 69), "expected_active": 9790,
    },
}


def parse_modem_obs(obs_path: pathlib.Path):
    rows = []
    for line in obs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith((">", "#")):
            continue
        p = line.split()
        rows.append((round(1.0 / float(p[0]), 8), round(float(p[4]), 3), p[7], float(p[8]), float(p[9])))
    freqs = np.array(sorted({r[0] for r in rows}))
    stats = np.array(sorted({r[1] for r in rows}))
    return rows, freqs, stats


def build_tensor_mesh(stats: np.ndarray, freqs: np.ndarray, cfg: dict):
    import discretize

    builder = cfg["builder"]
    if builder == "m1_m2":
        spacing = float(np.median(np.diff(stats)))
        profile = float(np.ptp(stats))
        dx = spacing / 2.0
        halfwidth = float(np.ceil((profile / 2.0 + profile / 6.0) / dx) * dx)
        dz = min(dx, (503.3 / 4.0) * np.sqrt(10.0 / float(freqs.max())))
        earth, z = [], 0.0
        while z < profile / 3.0:
            earth.append(dz)
            z += dz
            dz = min(dx, 1.25 * dz)
        skin = 503.3 * np.sqrt(100.0 / float(freqs.min()))
        pad_n = int(np.ceil(np.log1p((0.4 * 12.0 * skin) / dx) / np.log(1.4)))
        pad = dx * 1.4 ** np.arange(1, pad_n + 1)
        air_n = int(np.ceil(np.log1p((0.4 * profile / 2.0) / earth[0]) / np.log(1.4)))
        air = earth[0] * 1.4 ** np.arange(air_n)
        hx = np.r_[pad[::-1], np.full(round(2.0 * halfwidth / dx), dx), pad]
        ground = np.r_[pad[::-1], earth[::-1]]
        hz = np.r_[ground, air]
        x0 = [-halfwidth - pad.sum(), -ground.sum()]
    elif builder == "m3_m4":
        dx, halfwidth, dz = 400.0, 16000.0, 100.0
        earth, z = [], 0.0
        while z < 9000.0:
            earth.append(dz)
            z += dz
            dz = min(dx, 1.18 * dz)
        skin = 503.3 * np.sqrt(100.0 / float(freqs.min()))
        pad_n = int(np.ceil(np.log1p((0.4 * 6.0 * skin) / dx) / np.log(1.4)))
        pad = dx * 1.4 ** np.arange(1, pad_n + 1)
        air_n = int(np.ceil(np.log1p((0.4 * 20000.0) / earth[0]) / np.log(1.4)))
        air = earth[0] * 1.4 ** np.arange(air_n)
        hx = np.r_[pad[::-1], np.full(round(2.0 * halfwidth / dx), dx), pad]
        ground = np.r_[pad[::-1], earth[::-1]]
        hz = np.r_[ground, air]
        x0 = [-halfwidth - pad.sum(), -ground.sum()]
    elif builder == "coprod2":
        dx = 3200.0
        xmin, xmax = float(stats.min()) - 40000.0, float(stats.max()) + 40000.0
        nx_core = int(round((xmax - xmin) / dx))
        dx = (xmax - xmin) / nx_core
        dz = 350.0
        earth, z = [], 0.0
        while z < 100000.0:
            earth.append(dz)
            z += dz
            dz = min(dx * 1.1, 1.12 * dz)
        skin = 503.3 * np.sqrt(100.0 / float(freqs.min()))
        pad_n = int(np.ceil(np.log1p((0.4 * 4.0 * skin) / dx) / np.log(1.45)))
        pad = dx * 1.45 ** np.arange(1, pad_n + 1)
        air = earth[0] * 1.5 ** np.arange(14)
        hx = np.r_[pad[::-1], np.full(nx_core, dx), pad]
        ground = np.r_[pad[::-1], earth[::-1]]
        hz = np.r_[ground, air]
        x0 = [xmin - pad.sum(), -ground.sum()]
    else:
        raise ValueError(f"Unknown mesh builder: {builder}")

    mesh = discretize.TensorMesh([hx, hz], x0=x0)
    active = mesh.cell_centers[:, 1] < 0.0
    assert tuple(mesh.shape_cells) == cfg["expected_shape"], (
        f"mesh shape mismatch: got {tuple(mesh.shape_cells)} vs expected {cfg['expected_shape']}"
    )
    assert int(active.sum()) == cfg["expected_active"], (
        f"active cell mismatch: got {int(active.sum())} vs expected {cfg['expected_active']}"
    )
    return mesh, active


def verify_all_meshes() -> None:
    for case, cfg in CASE_CONFIGS.items():
        obs = REPO / "examples" / case / "obs.dat"
        _, freqs, stats = parse_modem_obs(obs)
        mesh, active = build_tensor_mesh(stats, freqs, cfg)
        print(f"[OK] {case:14s}: shape={tuple(mesh.shape_cells)}, active={int(active.sum())}, "
              f"max_iter={cfg['max_iter']}, plateau={cfg['plateau']}")


def run_case(case: str, obs_path: pathlib.Path, out_dir: pathlib.Path, plateau: bool,
             max_iter: int | None = None) -> dict:
    from pymatsolver import SolverLU
    _BaseMumps = None
    try:
        import mumps as _mumps_pkg  # noqa: F401
        from pymatsolver import Mumps as _BaseMumps
    except Exception:
        _BaseMumps = None

    if _BaseMumps is not None:
        class RobustMumps(_BaseMumps):
            """MUMPS wrapper with automatic runtime fallback to SolverLU on RuntimeError/ImportError."""
            def __init__(self, A, **kwargs):
                try:
                    super().__init__(A, **kwargs)
                    self._fb = None
                except (RuntimeError, ImportError):
                    self._fb = SolverLU(A, **kwargs)

            def _solve_multiple(self, rhs):
                if self._fb is not None:
                    return self._fb.solve(rhs)
                return super()._solve_multiple(rhs)

            _solve_single = _solve_multiple

        SolverCls = RobustMumps
    else:
        SolverCls = SolverLU

    from simpeg import data, data_misfit, directives, inversion, inverse_problem, maps, optimization, regularization
    from simpeg.electromagnetics import natural_source as nsem

    class LogRho(nsem.receivers.Impedance):
        def eval(self, src, mesh, f):
            return np.log(super().eval(src, mesh, f))

        def evalDeriv(self, src, mesh, f, du_dm_v=None, v=None, adjoint=False):
            rho = super().eval(src, mesh, f)
            if adjoint:
                return super().evalDeriv(src, mesh, f, du_dm_v=du_dm_v, v=v / rho, adjoint=True)
            return super().evalDeriv(src, mesh, f, du_dm_v=du_dm_v, v=v, adjoint=False) / rho

    class Phase180(nsem.receivers.Impedance):
        def eval(self, src, mesh, f):
            return super().eval(src, mesh, f) % 180.0

    class NoiseFloorPlateau(directives.InversionDirective):
        def __init__(self, ndata: int, rms_target: float = 1.0):
            super().__init__()
            self.ndata = ndata
            self.rms_target = rms_target
            self.beta0 = None
            self.prev_rms = None
            self.plateau_steps = 0

        def initialize(self):
            self.beta0 = float(self.invProb.beta)

        def endIter(self):
            rms = float(np.sqrt(float(self.invProb.phi_d) / self.ndata))
            beta = float(self.invProb.beta)
            if self.beta0 is None:
                self.beta0 = beta
            if self.prev_rms is not None and rms > self.rms_target:
                rel_drop = (self.prev_rms - rms) / max(self.prev_rms, 1e-12)
                reg_dom = beta * float(self.invProb.phi_m) >= 0.25 * float(self.invProb.phi_d)
                if (beta <= 0.1 * self.beta0) and (not reg_dom) and (rel_drop < 0.005):
                    self.plateau_steps += 1
                else:
                    self.plateau_steps = 0
                if self.plateau_steps >= 3:
                    self.opt.stopNextIteration = True
            self.prev_rms = rms

    cfg = CASE_CONFIGS[case]
    rows, freqs, stats = parse_modem_obs(obs_path)
    ndata = len(rows)
    mesh, active = build_tensor_mesh(stats, freqs, cfg)
    m0 = np.full(int(active.sum()), np.log(1.0 / cfg["rho0"]))
    print(f"[SimPEG {case}] shape={mesh.shape_cells} active={int(active.sum())} "
          f"freqs={len(freqs)} stats={len(stats)} ndata={ndata} solver={SolverCls.__name__}", flush=True)

    by_mode = {"TE": {}, "TM": {}}
    for f, x, comp, val, err in rows:
        mode = "TE" if comp.endswith("XY") else "TM"
        by_mode[mode].setdefault(f, []).append((x, comp, val, err))

    t0 = time.monotonic()
    sigma_map = maps.ExpMap(mesh) * maps.InjectActiveCells(mesh, active, np.log(1e-8))
    misfit = None
    for mode, orient, cls in [("TM", "xy", nsem.Simulation2DElectricField), ("TE", "yx", nsem.Simulation2DMagneticField)]:
        src_list, dobs_list, std_list = [], [], []
        for f in freqs:
            items = by_mode[mode].get(f, [])
            if not items:
                continue
            rx_list = []
            rho_items = [(x, v, e) for x, c, v, e in items if c.startswith("RHO")]
            phs_items = [(x, v, e) for x, c, v, e in items if c.startswith("PHS")]
            if rho_items:
                coords_r = np.c_[[t[0] for t in rho_items], np.zeros(len(rho_items))]
                rx_list.append(LogRho(coords_r, orientation=orient, component="apparent_resistivity", storeProjections=True))
                dobs_list.extend([np.log(t[1]) for t in rho_items])
                std_list.extend([t[2] / t[1] for t in rho_items])
            if phs_items:
                coords_p = np.c_[[t[0] for t in phs_items], np.zeros(len(phs_items))]
                rx_list.append(Phase180(coords_p, orientation=orient, component="phase", storeProjections=True))
                dobs_list.extend([t[1] % 180.0 for t in phs_items])
                std_list.extend([t[2] for t in phs_items])
            src_list.append(nsem.sources.Planewave(rx_list, frequency=f))
        survey = nsem.Survey(src_list)
        sim = cls(mesh, survey=survey, sigmaMap=sigma_map, solver=SolverCls)
        d_obj = data.Data(survey, dobs=np.array(dobs_list), standard_deviation=np.array(std_list))
        dm = data_misfit.L2DataMisfit(data=d_obj, simulation=sim)
        misfit = dm if misfit is None else misfit + dm

    reg = regularization.WeightedLeastSquares(
        mesh, active_cells=active, reference_model=m0.copy(),
        alpha_s=1.0 / float(np.ptp(stats)) ** 2, alpha_x=1.0, alpha_y=1.0,
    )
    eff_max_iter = max_iter if max_iter is not None else (100 if plateau else cfg["max_iter"])
    opt = optimization.ProjectedGNCG(
        maxIter=eff_max_iter, lower=-5.0 * np.log(10.0), upper=2.0 * np.log(10.0),
        cg_maxiter=10, cg_rtol=0.1, tolF=1e-6, tolX=1e-6, tolG=1e-5,
    )
    prob = inverse_problem.BaseInvProblem(misfit, reg, opt)

    records = []

    class Rec(directives.InversionDirective):
        def endIter(self):
            phi = float(self.invProb.phi_d)
            records.append({
                "iteration": int(self.opt.iter),
                "rms": float(np.sqrt(phi / ndata)),
                "phi_d": phi,
                "phi_m_ln": float(self.invProb.phi_m),
                "phi_m_log10": float(self.invProb.phi_m) / (np.log(10.0) ** 2),
                "beta": float(self.invProb.beta),
                "elapsed_s": float(time.monotonic() - t0),
            })

    dlist = [
        directives.BetaEstimate_ByEig(beta0_ratio=1.0, random_seed=cfg["seed"]),
        directives.BetaSchedule(coolingFactor=2.0, coolingRate=1),
        directives.TargetMisfit(chifact=1.0),
        Rec(),
    ]
    if plateau:
        dlist.append(NoiseFloorPlateau(ndata, rms_target=1.0))

    inv = inversion.BaseInversion(prob, directiveList=dlist)
    mrec = inv.run(m0.copy())
    wall_s = float(time.monotonic() - t0)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "simpeg_model.npy", mrec)
    # Match compute_coprod2_conductance.py keys: hx, hz, origin, active
    np.savez(out_dir / "simpeg_mesh.npz", hx=mesh.h[0], hz=mesh.h[1], origin=mesh.origin, active=active)
    summary = {
        "case": case,
        "shape_cells": list(mesh.shape_cells),
        "active_cells": int(active.sum()),
        "wall_s": wall_s,
        "final_rms": records[-1]["rms"] if records else None,
        "final_phi_m_log10": records[-1]["phi_m_log10"] if records else None,
        "iterations": len(records),
        "history": records,
    }
    (out_dir / "simpeg_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SimPEG {case}] DONE iters={summary['iterations']} rms={summary['final_rms']:.4f} "
          f"phi_m(log10)={summary['final_phi_m_log10']:.2f} wall={wall_s:.1f}s", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run reference SimPEG 2D MT benchmarks (ESM Table S7).")
    ap.add_argument("--verify-meshes", action="store_true", help="Verify exact Table S7 mesh sizes and exit")
    ap.add_argument("--case", choices=sorted(CASE_CONFIGS.keys()), default=None)
    ap.add_argument("--obs", type=pathlib.Path, default=None, help="Custom obs.dat (default: examples/<case>/obs.dat)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Output directory")
    ap.add_argument("--plateau", action="store_true",
                    help="Enable 3-step <0.5%% plateau stop (on by default for coprod2; raises default maxIter to 100)")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="Override ProjectedGNCG maxIter (default: 30 for M1-M4, 100 for plateau/COPROD2)")
    args = ap.parse_args()

    if args.verify_meshes:
        verify_all_meshes()
        return 0
    if not args.case or not args.out_dir:
        ap.error("--case and --out-dir are required unless --verify-meshes is passed")
    obs_path = args.obs or (REPO / "examples" / args.case / "obs.dat")
    use_plateau = args.plateau or CASE_CONFIGS[args.case]["plateau"]
    run_case(args.case, obs_path, args.out_dir, use_plateau, max_iter=args.max_iter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
