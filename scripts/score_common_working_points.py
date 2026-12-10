#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Unified offline scorer for PSMT2D-MGOpt and SimPEG benchmark outputs.

Computes under a single consistent convention:
  1. Unwrapped and modulo-180-degree wrapped L2 RMS plus Huber effective RMS_eff.
  2. Per-component (RHOXY, PHSXY, RHOYX, PHSYX) RMS and signed mean residual.
  3. Optional common-grid ROI log10(rho) RMSE and target-domain roughness
     (sum((d/dy)^2 + (d/dz)^2) * dy * dz via numpy.gradient, matching Table 2).

Usage:
  python3 scripts/score_common_working_points.py \
      --obs examples/coprod2/obs.dat \
      --pred examples/coprod2/out/predicted.dat \
      --mesh examples/coprod2/out/model.mesh \
      --case coprod2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.tri import Triangulation, LinearTriInterpolator

from compute_benchmark_metrics import ROI_SPECS, read_mesh, eval_ps_grid


def parse_modem(path: pathlib.Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith((">", "#")):
            continue
        p = s.split()
        rows.append((float(p[0]), p[1], float(p[4]), p[7], float(p[8]), float(p[9])))
    return rows


def score_predictions(obs_path: pathlib.Path, pred_path: pathlib.Path, huber_delta: float = 1.5) -> dict:
    obs = parse_modem(obs_path)
    pred = parse_modem(pred_path)
    if len(obs) != len(pred):
        raise ValueError(f"Row count mismatch between {obs_path} ({len(obs)}) and {pred_path} ({len(pred)})")

    r_un = np.zeros(len(obs))
    r_wr = np.zeros(len(obs))
    comps = []
    wrap_diff = 0
    for i, (o, p) in enumerate(zip(obs, pred)):
        comp, ov, oe, pv = o[3], o[4], o[5], p[4]
        comps.append(comp)
        if comp.startswith("RHO"):
            sig_ln = oe / max(ov, 1e-12)
            r = (np.log(max(ov, 1e-30)) - np.log(max(pv, 1e-30))) / sig_ln
            r_un[i] = r
            r_wr[i] = r
        else:
            d_un = ov - pv
            d_wr = ((ov - pv + 90.0) % 180.0) - 90.0
            if abs(d_wr - d_un) > 1e-6:
                wrap_diff += 1
            r_un[i] = d_un / oe
            r_wr[i] = d_wr / oe

    abs_r = np.abs(r_wr)
    huber_loss = np.where(abs_r <= huber_delta, 0.5 * r_wr * r_wr, huber_delta * (abs_r - 0.5 * huber_delta))

    comps_arr = np.array(comps)
    by_comp = {}
    for c in sorted(set(comps)):
        m = comps_arr == c
        by_comp[c] = {
            "rms": round(float(np.sqrt(np.mean(r_wr[m] ** 2))), 6),
            "mean_signed": round(float(np.mean(r_wr[m])), 4),
            "count": int(m.sum()),
        }

    return {
        "n_data": len(obs),
        "rms_l2_unwrapped": round(float(np.sqrt(np.mean(r_un ** 2))), 6),
        "rms_l2_wrapped180": round(float(np.sqrt(np.mean(r_wr ** 2))), 6),
        "wrap_diff_count": int(wrap_diff),
        f"rms_huber_{huber_delta:g}": round(float(np.sqrt(2.0 * np.mean(huber_loss))), 6),
        "gt_4sigma_count": int(np.sum(abs_r > 4.0)),
        "gt_4sigma_pct": round(float(100.0 * np.mean(abs_r > 4.0)), 2),
        "by_component": by_comp,
    }


def eval_truth(case: str, X: np.ndarray, Z: np.ndarray) -> np.ndarray | None:
    if case == "m1_commemi2d1":
        t = np.full_like(X, np.log10(100.0))
        t[(np.abs(X) <= 500.0) & (Z >= 250.0) & (Z <= 2250.0)] = np.log10(0.5)
        return t
    if case == "m2_threeblock":
        t = np.full_like(X, np.log10(100.0))
        t[(X >= -25000.0) & (X <= -5000.0) & (Z >= 1000.0) & (Z <= 3500.0)] = np.log10(10.0)
        t[(X >= 0.0) & (X <= 15000.0) & (Z >= 0.0) & (Z <= 2000.0)] = np.log10(1000.0)
        t[(X >= -20000.0) & (X <= 20000.0) & (Z >= 5000.0) & (Z <= 8000.0)] = np.log10(1.0)
        return t
    if case == "m3_dipping":
        polys = [
            (np.array([[-10000.0, 500.0], [-2500.0, 500.0], [-2500.0, 1800.0], [-10000.0, 1800.0]]), 10.0),
            (np.array([[5000.0, 800.0], [10500.0, 800.0], [10500.0, 4200.0], [5000.0, 4200.0]]), 1000.0),
            (np.array([[-2000.0, 1000.0], [0.0, 1000.0], [4500.0, 5500.0], [2500.0, 5500.0]]), 2.0),
        ]
        pts = np.column_stack([X.ravel(), Z.ravel()])
        t = np.full(len(pts), np.log10(100.0))
        for poly, rho in polys:
            t[MplPath(poly).contains_points(pts)] = np.log10(rho)
        return t.reshape(X.shape)
    if case == "m4_continuous":
        x = X / 1000.0
        z = np.maximum(0.0, Z / 1000.0)
        z_fold = 1.8 + 0.75 * np.cos(2.0 * np.pi * (x - 2.0) / 16.0)
        bg = 1.65 + 0.45 * np.tanh((z - z_fold) / 0.85)
        dx1, dz1 = (x + 3.0), (z - 3.3)
        c, s = np.cos(np.deg2rad(25.0)), np.sin(np.deg2rad(25.0))
        u1, v1 = c * dx1 + s * dz1, -s * dx1 + c * dz1
        plume = -1.65 * np.exp(-0.5 * ((u1 / 2.2) ** 2 + (v1 / 1.4) ** 2))
        dome = 1.15 * np.exp(-0.5 * (((x - 5.5) / 2.6) ** 2 + ((z - 2.7) / 1.5) ** 2))
        r_far = np.sqrt((x / 18.0) ** 2 + (z / 10.0) ** 2)
        taper = 0.5 * (1.0 - np.tanh((r_far - 1.0) / 0.25))
        return np.clip(2.0 + taper * ((bg - 2.0) + plume + dome), 0.2, 3.3)
    return None


def score_mesh(mesh_path: pathlib.Path, case: str, eval_ps: bool = False) -> dict:
    verts, tris, _ = read_mesh(mesh_path)
    et = tris[tris[:, 3] > 0, :3]
    lr = np.log10(np.maximum(verts[:, 2], 1e-12))
    y0, y1, ny, z0, z1, nz = ROI_SPECS[case]
    ys, zs = np.linspace(y0, y1, ny), np.linspace(z0, z1, nz)
    X, Z = np.meshgrid(ys, zs)
    dy, dz = ys[1] - ys[0], zs[1] - zs[0]
    g_p1 = np.ma.filled(LinearTriInterpolator(Triangulation(verts[:, 0], verts[:, 1], et), lr)(X, Z), np.nan)
    dz_g, dy_g = np.gradient(g_p1, dz, dy)
    out = {"target_roughness_p1": round(float(np.nansum(dy_g ** 2 + dz_g ** 2) * dy * dz), 3)}
    tr = eval_truth(case, X, Z)
    if tr is not None:
        out["roi_rmse_p1"] = round(float(np.sqrt(np.nanmean((g_p1 - tr) ** 2))), 4)
    if eval_ps:
        g_ps = eval_ps_grid(verts, et, lr, X, Z)
        dz_p, dy_p = np.gradient(g_ps, dz, dy)
        out["target_roughness_ps"] = round(float(np.nansum(dy_p ** 2 + dz_p ** 2) * dy * dz), 3)
        if tr is not None:
            out["roi_rmse_ps"] = round(float(np.sqrt(np.nanmean((g_ps - tr) ** 2))), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified offline L2/Huber RMS and common-grid ROI scorer.")
    ap.add_argument("--obs", type=pathlib.Path, required=True, help="Observed ModEM .dat file")
    ap.add_argument("--pred", type=pathlib.Path, required=True, help="Predicted ModEM .dat file")
    ap.add_argument("--mesh", type=pathlib.Path, default=None, help="Optional inv2d output model.mesh")
    ap.add_argument("--case", choices=sorted(ROI_SPECS.keys()), default=None, help="Benchmark ROI key")
    ap.add_argument("--eval-ps", action="store_true", help="Also evaluate native C1 Powell-Sabin spline field")
    ap.add_argument("--huber-delta", type=float, default=1.5, help="Huber threshold (default: 1.5)")
    args = ap.parse_args()

    res = {"data_misfit": score_predictions(args.obs, args.pred, huber_delta=args.huber_delta)}
    if args.mesh and args.case:
        res["model_roi"] = score_mesh(args.mesh, args.case, eval_ps=args.eval_ps)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
