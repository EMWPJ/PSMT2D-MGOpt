#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Deterministic post-processing script for COPROD2 Williston Basin/TOBE and NACP conductance.

Locks exact sampling grids, interpolation/lookup operators, and library versions reported in
Section 5.4 of the PSMT2D-MGOpt manuscript.
"""
import argparse
import json
import pathlib
import sys
import numpy as np
import matplotlib
import matplotlib.tri as mtri
import scipy
from scipy.interpolate import LinearNDInterpolator
import discretize


L_COP_KM = 406.070768


def read_inv2d_mesh(path: pathlib.Path):
    lines = [l.strip() for l in path.read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    nv, nt, _ = map(int, lines[0].split())
    vx = np.empty(nv, dtype=np.float64)
    vz = np.empty(nv, dtype=np.float64)
    vrho = np.empty(nv, dtype=np.float64)
    for i in range(nv):
        p = lines[1 + i].split()
        vx[i] = float(p[0])
        vz[i] = float(p[1])
        vrho[i] = float(p[2])
    tris = np.empty((nt, 3), dtype=np.int64)
    for i in range(nt):
        p = lines[1 + nv + i].split()
        tris[i, 0] = int(p[0])
        tris[i, 1] = int(p[1])
        tris[i, 2] = int(p[2])
    return vx, vz, vrho, tris


def load_simpeg(mesh_npz: pathlib.Path, model_npy: pathlib.Path):
    d = np.load(mesh_npz)
    origin = d["origin"] if "origin" in d else d["x0"]
    mesh = discretize.TensorMesh([d["hx"], d["hz"]], x0=origin)
    active = d["active"] if "active" in d else (mesh.cell_centers[:, 1] < 0.0)
    model = np.load(model_npy)
    cc = mesh.cell_centers[active]
    log10_rho = -model / np.log(10.0)
    full_log10_rho = np.full(mesh.nC, np.nan, dtype=np.float64)
    full_log10_rho[active] = log10_rho
    return mesh, cc, log10_rho, full_log10_rho


def simpeg_cell_lookup_log10rho(mesh, full_log10_rho, X_ew_m, Z_m):
    """Exact piecewise-constant cell lookup on the SimPEG TensorMesh (z positive downward)."""
    nx, nz = mesh.shape_cells
    x_nodes = mesh.nodes_x
    z_nodes = mesh.nodes_y  # SimPEG stores vertical coordinate upward (negative underground)
    ix = np.clip(np.searchsorted(x_nodes, X_ew_m, side="right") - 1, 0, nx - 1)
    iz = np.clip(np.searchsorted(z_nodes, -Z_m, side="right") - 1, 0, nz - 1)
    # TensorMesh Fortran ordering: cell_idx = ix + nx * iz
    cidx = ix + nx * iz
    return full_log10_rho[cidx]


def integrate_conductance(log10_rho_grid, dz_m):
    """Trapezoidal vertical column integral S = int sigma dz (S/m * m = S)."""
    sigma = np.power(10.0, -log10_rho_grid)
    return np.trapezoid(sigma, dx=dz_m, axis=0)


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    ref_dir = root / "examples" / "coprod2" / "reference_models"
    ap = argparse.ArgumentParser(description="Compute COPROD2 Basin/TOBE and NACP conductances.")
    ap.add_argument("--our-mesh", type=pathlib.Path, default=ref_dir / "ours_model.mesh", help="PSMT2D-MGOpt model.mesh")
    ap.add_argument("--simpeg-mesh", type=pathlib.Path, default=ref_dir / "simpeg_mesh.npz", help="SimPEG mesh.npz")
    ap.add_argument("--simpeg-model", type=pathlib.Path, default=ref_dir / "simpeg_model.npy", help="SimPEG model.npy")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Optional JSON file path to write results")
    args = ap.parse_args()

    vx, vz, vrho, tris = read_inv2d_mesh(args.our_mesh)
    our_interp = mtri.LinearTriInterpolator(mtri.Triangulation(vx, vz, tris), np.log10(vrho))

    sp_mesh, sp_cc, sp_log10, sp_full_log10 = load_simpeg(args.simpeg_mesh, args.simpeg_model)
    sp_lin_interp = LinearNDInterpolator(np.column_stack([sp_cc[:, 0], -sp_cc[:, 1]]), sp_log10)

    # 1. Williston Basin / TOBE shallow window: z in [0.5, 3.0] km, dz = 50 m, y_we in [0, 406] km every 1 km
    y_we_basin = np.arange(0.0, 407.0, 1.0)
    z_basin_m = np.arange(500.0, 3000.0 + 1.0, 50.0)
    X_ew_basin_m = (L_COP_KM - y_we_basin) * 1e3
    Xb, Zb = np.meshgrid(X_ew_basin_m, z_basin_m)

    g_our_b = np.ma.filled(our_interp(Xb, Zb), np.nan)
    g_sp_lin_b = sp_lin_interp(Xb, Zb)
    g_sp_cell_b = simpeg_cell_lookup_log10rho(sp_mesh, sp_full_log10, Xb, Zb)

    S_our_b = integrate_conductance(g_our_b, 50.0)
    S_sp_lin_b = integrate_conductance(g_sp_lin_b, 50.0)
    S_sp_cell_b = integrate_conductance(g_sp_cell_b, 50.0)

    def seg_stats(S):
        w = (y_we_basin >= 0.0) & (y_we_basin <= 150.0)
        c = (y_we_basin >= 150.0) & (y_we_basin <= 280.0)
        e = (y_we_basin >= 280.0) & (y_we_basin <= 406.0)
        e_mask = e & ~((y_we_basin >= 335.0) & (y_we_basin <= 365.0))
        return {
            "west_0_150": {"median_S": round(float(np.nanmedian(S[w])), 2), "mean_S": round(float(np.nanmean(S[w])), 2)},
            "mid_150_280": {"median_S": round(float(np.nanmedian(S[c])), 2), "mean_S": round(float(np.nanmean(S[c])), 2)},
            "east_280_406": {"median_S": round(float(np.nanmedian(S[e])), 2), "mean_S": round(float(np.nanmean(S[e])), 2)},
            "east_masked_tobe_335_365": {
                "median_S": round(float(np.nanmedian(S[e_mask])), 2),
                "mean_S": round(float(np.nanmean(S[e_mask])), 2),
            },
        }

    # 2. NACP depth windows: y_we in [130, 240] km every 1 km, dz = 250 m
    y_we_nacp = np.arange(130.0, 241.0, 1.0)
    X_ew_nacp_m = (L_COP_KM - y_we_nacp) * 1e3
    nacp_out = {}
    for z0_km, z1_km in [(8.0, 30.0), (5.0, 35.0), (8.0, 40.0)]:
        z_m = np.arange(z0_km * 1e3, z1_km * 1e3 + 1.0, 250.0)
        Xn, Zn = np.meshgrid(X_ew_nacp_m, z_m)
        S_our_n = integrate_conductance(np.ma.filled(our_interp(Xn, Zn), np.nan), 250.0)
        S_sp_n = integrate_conductance(simpeg_cell_lookup_log10rho(sp_mesh, sp_full_log10, Xn, Zn), 250.0)
        i_our = int(np.nanargmax(S_our_n))
        i_sp = int(np.nanargmax(S_sp_n))
        nacp_out[f"{int(z0_km)}_{int(z1_km)}km"] = {
            "ours_linear_tri": {
                "peak_S": round(float(S_our_n[i_our]), 1),
                "peak_y_km": float(y_we_nacp[i_our]),
                "mean_S": round(float(np.nanmean(S_our_n)), 1),
                "lat_int_MSm": round(float(np.trapezoid(S_our_n, dx=1000.0) / 1e6), 2),
            },
            "simpeg_cell_lookup": {
                "peak_S": round(float(S_sp_n[i_sp]), 1),
                "peak_y_km": float(y_we_nacp[i_sp]),
                "mean_S": round(float(np.nanmean(S_sp_n)), 1),
                "lat_int_MSm": round(float(np.trapezoid(S_sp_n, dx=1000.0) / 1e6), 2),
            },
        }

    result = {
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "discretize": discretize.__version__,
        },
        "basin_0p5_3p0km": {
            "ours_linear_tri": seg_stats(S_our_b),
            "simpeg_linear_nd": seg_stats(S_sp_lin_b),
            "simpeg_cell_lookup": seg_stats(S_sp_cell_b),
        },
        "nacp_130_240km": nacp_out,
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
