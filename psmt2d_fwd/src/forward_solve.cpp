// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Forward TE/TM system assembly, PARDISO factorization/back-substitution,
// and surface station apparent resistivity / phase extraction.
// Supports strict serial execution (freq_threads == 1) as well as lock-free
// frequency-level multithreading (freq_threads > 1) via independent per-frequency
// PARDISO slots and MKL_Set_Num_Threads_Local(1).

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <sys/stat.h>

namespace psmt2d {

Complex SolverSession::eval_bc(double y, double z, double omega, bool is_te) const {
  const double tol = 1e-6 * std::max(1.0, x1 - x0);
  const Complex uL = halfspace_1d(z, side_dL, side_sig, omega, is_te);
  const Complex uR = halfspace_1d(z, side_dR, side_sig, omega, is_te);
  if (y < x0 + tol) return uL;
  if (y > x1 - tol) return uR;
  const double frac = (x1 > x0) ? (y - x0) / (x1 - x0) : 0.0;
  return uL + (uR - uL) * frac;
}

int SolverSession::run_freqs(const char* config_path, const double* freqs, int nfreq) {
  if (!config_path || !freqs || nfreq <= 0) return 1;
  std::string base = config_path;
  const size_t dot = base.rfind(".config");
  if (dot != std::string::npos) base = base.substr(0, dot);
  if (!load_mesh_and_material(base)) return 1;

  cache_p2.invalidate();
  cache_p4u.invalidate();

  const int nworkers = std::min(nfreq, std::max(1, freq_threads));
  const bool parallel_freqs = (nworkers > 1);

  p_te.configure_slots(nfreq, keep_factors, parallel_freqs);
  p_tm.configure_slots(nfreq, keep_factors, parallel_freqs);

  const bool keep_all_snaps = keep_factors || parallel_freqs;
  bank.assign(static_cast<size_t>(keep_all_snaps ? nfreq : 1), FreqSnapshot{});

  const int n2 = static_cast<int>(p2_elems.size());
  const int n4 = nt - n2;
  const Complex kI = imag_unit();

  // Pre-create per-frequency output directories serially to avoid filesystem contention.
  if (nfreq > 1) {
    for (int f = 0; f < nfreq; ++f) {
      char sub[32];
      std::snprintf(sub, sizeof(sub), "/f%03d", f);
      mkdir((out_dir + sub).c_str(), 0755);
    }
  }

  std::atomic<int> first_err(0);
  std::atomic<int> p23_calls(0);
  const double t_loop0 = profile_on ? now_s() : 0.0;

  auto solve_one_freq = [&](int f) {
    if (first_err.load(std::memory_order_relaxed) != 0) return;

    const double ta0 = (profile_on && !parallel_freqs) ? now_s() : 0.0;
    const double freq = freqs[f];
    const double omega = 2.0 * kPi * freq;
    const Complex a_te = 1.0 / (-kI * omega * kMu0);
    const Complex b_tm = -kI * omega * kMu0;

    bool do_te = true, do_tm = true;
    if (static_cast<int>(mode_te.size()) == nfreq && static_cast<int>(mode_tm.size()) == nfreq) {
      do_te = (mode_te[f] != 0);
      do_tm = (mode_tm[f] != 0);
      if (!do_te && !do_tm) {
        do_te = true;
        do_tm = true;
      }
    }

    std::vector<Complex> ub0, ub1;
    std::vector<double> av0, av1, rhs0, sol0, rhs1, sol1;
    if (do_te) {
      ub0.assign(ndof, Complex(0.0, 0.0));
      av0.assign(static_cast<size_t>(p_te.nnz_u) * 2, 0.0);
      rhs0.assign(static_cast<size_t>(p_te.n) * 2, 0.0);
      sol0.assign(static_cast<size_t>(p_te.n) * 2, 0.0);
    }
    if (do_tm) {
      ub1.assign(ndof, Complex(0.0, 0.0));
      // In TM mode, H_x is identically 1 throughout the air layer and on the air-earth interface.
      for (int id = 0; id < ndof; ++id) {
        if (is_air_dof[id]) ub1[id] = Complex(1.0, 0.0);
      }
      av1.assign(static_cast<size_t>(p_tm.nnz_u) * 2, 0.0);
      rhs1.assign(static_cast<size_t>(p_tm.n) * 2, 0.0);
      sol1.assign(static_cast<size_t>(p_tm.n) * 2, 0.0);
    }

    for (int id : bc_dofs) {
      if (do_te) ub0[id] = eval_bc(dof_y[id], dof_z[id], omega, true);
      if (do_tm && !is_air_dof[id]) ub1[id] = eval_bc(dof_y[id], dof_z[id], omega, false);
    }

    for (int e = 0; e < nt; ++e) {
      const ElementData& el = elems[e];
      const double* S = &elem_S[el.mat_off];
      const double* Msig = &elem_Msig[el.mat_off];
      if (do_te) {
        for (const auto& sc : elem_upper_scatter_te[e]) {
          const int p = sc.loc_idx;
          av0[2 * sc.csr_pos] += a_te.real() * S[p] + Msig[p];
          av0[2 * sc.csr_pos + 1] += a_te.imag() * S[p];
        }
        for (const auto& bc : elem_bc_entries_te[e]) {
          const int p = bc.loc_idx;
          const Complex c0 = (a_te * S[p] + Msig[p]) * ub0[bc.bc_col];
          rhs0[2 * bc.red_row] -= c0.real();
          rhs0[2 * bc.red_row + 1] -= c0.imag();
        }
      }
      if (do_tm && el.attr >= 0) {
        const double* Sinv = &elem_Sinv[el.mat_off];
        const double* M = &elem_M[el.mat_off];
        for (const auto& sc : elem_upper_scatter_tm[e]) {
          const int p = sc.loc_idx;
          av1[2 * sc.csr_pos] += Sinv[p];
          av1[2 * sc.csr_pos + 1] += b_tm.imag() * M[p];
        }
        for (const auto& bc : elem_bc_entries_tm[e]) {
          const int p = bc.loc_idx;
          const Complex c1 = (Sinv[p] + b_tm * M[p]) * ub1[bc.bc_col];
          rhs1[2 * bc.red_row] -= c1.real();
          rhs1[2 * bc.red_row + 1] -= c1.imag();
        }
      }
    }
    if (profile_on && !parallel_freqs) prof_asm += (now_s() - ta0);

    const int mnum_te = p_te.mnum_for(f, keep_factors);
    const int mnum_tm = p_tm.mnum_for(f, keep_factors);

    if (do_te) {
      PardisoSlot& sl = p_te.slot_for(f);
      if (!sl.ready) {
        const double tp = (profile_on && !parallel_freqs) ? now_s() : 0.0;
        sl.init_iparm(opt_iparm1, opt_iparm7, opt_iparm20);
        if (sl.call(11, 1, p_te.n, p_te.ia.data(), p_te.ja.data(),
                    av0.data(), rhs0.data(), sol0.data()) != 0) {
          int expected = 0;
          first_err.compare_exchange_strong(expected, 2);
          return;
        }
        sl.ready = true;
        if (profile_on && !parallel_freqs) prof_p11 += (now_s() - tp);
      }
      const double t2 = (profile_on && !parallel_freqs) ? now_s() : 0.0;
      if (sl.call(23, mnum_te, p_te.n, p_te.ia.data(), p_te.ja.data(),
                  av0.data(), rhs0.data(), sol0.data()) != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, 3);
        return;
      }
      if (profile_on && !parallel_freqs) prof_p23 += (now_s() - t2);
      p23_calls.fetch_add(1, std::memory_order_relaxed);
    }

    if (do_tm) {
      PardisoSlot& sl = p_tm.slot_for(f);
      if (!sl.ready) {
        const double tp = (profile_on && !parallel_freqs) ? now_s() : 0.0;
        sl.init_iparm(opt_iparm1, opt_iparm7, opt_iparm20);
        if (sl.call(11, 1, p_tm.n, p_tm.ia.data(), p_tm.ja.data(),
                    av1.data(), rhs1.data(), sol1.data()) != 0) {
          int expected = 0;
          first_err.compare_exchange_strong(expected, 2);
          return;
        }
        sl.ready = true;
        if (profile_on && !parallel_freqs) prof_p11 += (now_s() - tp);
      }
      const double t2 = (profile_on && !parallel_freqs) ? now_s() : 0.0;
      if (sl.call(23, mnum_tm, p_tm.n, p_tm.ia.data(), p_tm.ja.data(),
                  av1.data(), rhs1.data(), sol1.data()) != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, 3);
        return;
      }
      if (profile_on && !parallel_freqs) prof_p23 += (now_s() - t2);
      p23_calls.fetch_add(1, std::memory_order_relaxed);
    }

    std::vector<Complex> u0, u1;
    if (do_te) {
      u0.assign(ndof, Complex(0.0, 0.0));
      for (int id = 0; id < ndof; ++id) {
        const int r = p_te.full_to_red[id];
        u0[id] = (r < 0) ? ub0[id] : Complex(sol0[2 * r], sol0[2 * r + 1]);
      }
    }
    if (do_tm) {
      u1.assign(ndof, Complex(0.0, 0.0));
      for (int id = 0; id < ndof; ++id) {
        const int r = p_tm.full_to_red[id];
        u1[id] = (r < 0) ? ub1[id] : Complex(sol1[2 * r], sol1[2 * r + 1]);
      }
    }

    std::string dir = out_dir;
    if (nfreq > 1) {
      char sub[32];
      std::snprintf(sub, sizeof(sub), "/f%03d", f);
      dir += sub;
    }
    if (!write_station_outputs(dir, freq, omega, do_te, do_tm, u0, u1, n2, n4)) {
      int expected = 0;
      first_err.compare_exchange_strong(expected, 4);
      return;
    }

    FreqSnapshot& snap = bank[keep_all_snaps ? static_cast<size_t>(f) : 0];
    snap.freq = freq;
    snap.solve_mode[0] = do_te;
    snap.solve_mode[1] = do_tm;
    snap.slot[0] = do_te ? mnum_te : -1;
    snap.slot[1] = do_tm ? mnum_tm : -1;
    snap.aval[0] = std::move(av0);
    snap.aval[1] = std::move(av1);
    snap.u[0] = std::move(u0);
    snap.u[1] = std::move(u1);
  };

  parallel_for_index(nfreq, nworkers, solve_one_freq);

  if (profile_on) {
    cnt_p23 += p23_calls.load(std::memory_order_relaxed);
    if (parallel_freqs) prof_p23 += (now_s() - t_loop0);
  }
  return first_err.load(std::memory_order_relaxed);
}

bool SolverSession::write_station_outputs(const std::string& dir, double freq, double omega,
                                          bool do_te, bool do_tm,
                                          const std::vector<Complex>& u0,
                                          const std::vector<Complex>& u1,
                                          int n2, int n4) const {
  FILE* fp = std::fopen((dir + "/2dmt_station_results").c_str(), "wb");
  if (!fp) return false;
  const Complex kI = imag_unit();
  const int nstat = static_cast<int>(stations.size());
  for (int s = 0; s < nstat; ++s) {
    const int id = stations[s];
    Complex de = 0.0, dh = 0.0;
    for (const auto& t : station_dz[s]) {
      if (do_te) de += u0[t.gdof] * t.coeff;
      if (do_tm) dh += u1[t.gdof] * t.coeff;
    }
    const Complex hy = do_te ? (de / (kI * omega * kMu0)) : Complex(0.0, 0.0);
    const Complex ey = do_tm ? (dh / station_sigma[id]) : Complex(0.0, 0.0);
    const Complex ex = do_te ? u0[id] : Complex(0.0, 0.0);
    const Complex hx = do_tm ? u1[id] : Complex(0.0, 0.0);
    const Complex zte = do_te ? (ex / hy) : Complex(0.0, 0.0);
    const Complex ztm = do_tm ? (ey / hx) : Complex(0.0, 0.0);
    const double rho_te = do_te ? (std::norm(zte) / (omega * kMu0)) : 0.0;
    const double rho_tm = do_tm ? (std::norm(ztm) / (omega * kMu0)) : 0.0;
    const double phi_te = do_te ? (std::arg(zte) * 180.0 / kPi) : 0.0;
    const double phi_tm = do_tm ? (std::arg(ztm) * 180.0 / kPi) : 0.0;
    if (!std::isfinite(rho_te) || !std::isfinite(rho_tm)) {
      std::fclose(fp);
      return false;
    }
    std::fprintf(fp,
        "%d %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e\n",
        id, vy[id], vz[id], rho_te, rho_tm, phi_te, phi_tm,
        ex.real(), ex.imag(), hx.real(), hx.imag(),
        ey.real(), ey.imag(), hy.real(), hy.imag());
  }
  std::fclose(fp);

  FILE* fd = std::fopen((dir + "/2dmt_discretization").c_str(), "wb");
  if (!fd) return false;
  std::fprintf(fd, "24 %d %d %d\n", ndof, n2, n4);
  std::fclose(fd);

  FILE* fe = std::fopen((dir + "/2dmt_solver_execution.json").c_str(), "wb");
  if (!fe) return false;
  std::fprintf(fe,
      "{\"schema\":1,\"frequency\":%.17g,\"pardiso_executed\":true,\"mtype\":6,\"factors\":%d,\"freq_threads\":%d,\"error\":0}\n",
      freq, p_te.total_factors() + p_tm.total_factors(), freq_threads);
  std::fclose(fe);
  return true;
}

bool SolverSession::solve_symmetric_back(int f, int mode, const std::vector<Complex>& rhs_full,
                                         std::vector<Complex>& sol_full) {
  if (f < 0 || f >= static_cast<int>(bank.size())) return false;
  PardisoHandle& ph = (mode == 0) ? p_te : p_tm;
  const FreqSnapshot& snap = bank[f];
  if (!snap.solve_mode[mode] || snap.slot[mode] < 1) return false;
  PardisoSlot& sl = ph.slot_for(f);
  if (!sl.ready) return false;

  std::vector<double> back_b(static_cast<size_t>(ph.n) * 2, 0.0);
  std::vector<double> back_x(static_cast<size_t>(ph.n) * 2, 0.0);
  for (int r = 0; r < ph.n; ++r) {
    const Complex& v = rhs_full[ph.red_to_full[r]];
    back_b[2 * r] = v.real();
    back_b[2 * r + 1] = v.imag();
  }
  if (sl.call(33, snap.slot[mode], ph.n, ph.ia.data(), ph.ja.data(),
              const_cast<double*>(snap.aval[mode].data()),
              back_b.data(), back_x.data()) != 0) {
    return false;
  }
  sol_full.assign(ndof, Complex(0.0, 0.0));
  for (int r = 0; r < ph.n; ++r) {
    sol_full[ph.red_to_full[r]] = Complex(back_x[2 * r], back_x[2 * r + 1]);
  }
  return true;
}

}  // namespace psmt2d
