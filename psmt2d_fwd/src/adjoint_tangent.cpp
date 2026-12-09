// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Discrete adjoint (J^T v) and frequency-selected tangent (J v) operators
// with per-session quadrature-point caching of forward fields.

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <cstring>

namespace psmt2d {

bool SolverSession::can_cache_u() const {
  if (!allow_u_cache || nq <= 0) return false;
  const size_t n_earth = earth_p2_elems.size() + earth_p4u_elems.size() + earth_p4c_elems.size();
  const size_t nf = bank.size();
  if (n_earth == 0 || nf == 0) return false;
  // Cap forward-field quadrature cache at ~1 GB (130M doubles = 1.04 GB; 6 doubles per quad pt: TE u + TM du/dy,du/dz).
  constexpr size_t kMaxCacheDoubles = 130000000ULL;
  const size_t u_nq = static_cast<size_t>(nq);
  if (u_nq > kMaxCacheDoubles / 6ULL) return false;
  return n_earth <= (kMaxCacheDoubles / (6ULL * u_nq)) / nf;
}

void SolverSession::ensure_u_cache_te(const std::vector<int>& earth_ids, int nloc,
                                      const std::vector<double>& ref_N_T,
                                      CachedGroupU& cache) {
  const int ne = static_cast<int>(earth_ids.size());
  const int nf = static_cast<int>(bank.size());
  if (cache.te_ready && cache.nfreq == nf) return;
  cache.nfreq = nf;
  if (ne == 0 || nf == 0) {
    cache.te_ready = true;
    return;
  }
  cache.u_te.resize(static_cast<size_t>(ne) * nf * 2 * nq);
  constexpr int kTile = 32;
  scr_A.resize(static_cast<size_t>(2 * kTile * nf) * nloc);

  for (int beg = 0; beg < ne; beg += kTile) {
    const int nb = std::min(kTile, ne - beg);
    const int nrows = 2 * nb * nf;
    for (int i = 0; i < nb; ++i) {
      const ElementData& el = elems[earth_ids[beg + i]];
      for (int f = 0; f < nf; ++f) {
        const size_t r0 = static_cast<size_t>(2 * (i * nf + f)) * nloc;
        const size_t r1 = r0 + nloc;
        if (!bank[f].solve_mode[0]) {
          std::memset(&scr_A[r0], 0, sizeof(double) * 2 * nloc);
          continue;
        }
        const auto& uf = bank[f].u[0];
        for (int k = 0; k < nloc; ++k) {
          const int g = el.gdof[k];
          scr_A[r0 + k] = uf[g].real();
          scr_A[r1 + k] = uf[g].imag();
        }
      }
    }
    double* dst = &cache.u_te[static_cast<size_t>(beg) * nf * 2 * nq];
    eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_N_T.data(), dst);
  }
  cache.te_ready = true;
}

void SolverSession::ensure_u_cache_tm(const std::vector<int>& earth_ids, int nloc,
                                      const std::vector<double>& ref_Dxi_T,
                                      const std::vector<double>& ref_Deta_T,
                                      CachedGroupU& cache) {
  const int ne = static_cast<int>(earth_ids.size());
  const int nf = static_cast<int>(bank.size());
  if (cache.tm_ready && cache.nfreq == nf) return;
  cache.nfreq = nf;
  if (ne == 0 || nf == 0) {
    cache.tm_ready = true;
    return;
  }
  const size_t total = static_cast<size_t>(ne) * nf * 2 * nq;
  cache.u_tm_xi.resize(total);
  cache.u_tm_et.resize(total);
  constexpr int kTile = 32;
  scr_A.resize(static_cast<size_t>(2 * kTile * nf) * nloc);

  for (int beg = 0; beg < ne; beg += kTile) {
    const int nb = std::min(kTile, ne - beg);
    const int nrows = 2 * nb * nf;
    for (int i = 0; i < nb; ++i) {
      const ElementData& el = elems[earth_ids[beg + i]];
      for (int f = 0; f < nf; ++f) {
        const size_t r0 = static_cast<size_t>(2 * (i * nf + f)) * nloc;
        const size_t r1 = r0 + nloc;
        if (!bank[f].solve_mode[1]) {
          std::memset(&scr_A[r0], 0, sizeof(double) * 2 * nloc);
          continue;
        }
        const auto& uf = bank[f].u[1];
        for (int k = 0; k < nloc; ++k) {
          const int g = el.gdof[k];
          scr_A[r0 + k] = uf[g].real();
          scr_A[r1 + k] = uf[g].imag();
        }
      }
    }
    const size_t off = static_cast<size_t>(beg) * nf * 2 * nq;
    eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_Dxi_T.data(), &cache.u_tm_xi[off]);
    eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_Deta_T.data(), &cache.u_tm_et[off]);
  }
  cache.tm_ready = true;
}

// Adjoint volume contraction on earth elements.
void SolverSession::adjoint_contract_eigen(
    const std::vector<int>& earth_ids, int nloc,
    const std::vector<double>& ref_N_T,
    const std::vector<double>& ref_Dxi_T,
    const std::vector<double>& ref_Deta_T,
    CachedGroupU& cache,
    const std::vector<int>& act0, const std::vector<int>& act1,
    const std::vector<std::vector<Complex>>& lam0,
    const std::vector<std::vector<Complex>>& lam1,
    const int* bands, double* const* dquad_out) {
  const int ne = static_cast<int>(earth_ids.size());
  if (ne == 0) return;
  const int n0 = static_cast<int>(act0.size());
  const int n1 = static_cast<int>(act1.size());
  const int nf = static_cast<int>(bank.size());
  const bool use_cache = can_cache_u();
  constexpr int kTile = 32;

  if (n0 > 0) {
    if (use_cache) ensure_u_cache_te(earth_ids, nloc, ref_N_T, cache);
    const int max_rows = 2 * kTile * n0;
    scr_B.resize(static_cast<size_t>(max_rows) * nloc);
    scr_D.resize(static_cast<size_t>(max_rows) * nq);
    if (!use_cache) {
      scr_A.resize(static_cast<size_t>(max_rows) * nloc);
      scr_C.resize(static_cast<size_t>(max_rows) * nq);
    }

    for (int beg = 0; beg < ne; beg += kTile) {
      const int nb = std::min(kTile, ne - beg);
      const int nrows = 2 * nb * n0;
      for (int i = 0; i < nb; ++i) {
        const ElementData& el = elems[earth_ids[beg + i]];
        for (int j = 0; j < n0; ++j) {
          const int f = act0[j];
          const size_t r0 = static_cast<size_t>(2 * (i * n0 + j)) * nloc;
          const size_t r1 = r0 + nloc;
          const auto& lf = lam0[f];
          for (int k = 0; k < nloc; ++k) {
            const int g = el.gdof[k];
            scr_B[r0 + k] = lf[g].real();
            scr_B[r1 + k] = lf[g].imag();
          }
          if (!use_cache) {
            const auto& uf = bank[f].u[0];
            for (int k = 0; k < nloc; ++k) {
              const int g = el.gdof[k];
              scr_A[r0 + k] = uf[g].real();
              scr_A[r1 + k] = uf[g].imag();
            }
          }
        }
      }
      eigen_gemm(nrows, nq, nloc, scr_B.data(), ref_N_T.data(), scr_D.data());
      if (!use_cache) eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_N_T.data(), scr_C.data());

      for (int i = 0; i < nb; ++i) {
        const int e = earth_ids[beg + i];
        const double area = elems[e].area;
        const size_t qbase = static_cast<size_t>(e) * nq;
        if (!bands) {
          double acc[100] = {};
          for (int j = 0; j < n0; ++j) {
            const size_t lrow = static_cast<size_t>(2 * (i * n0 + j)) * nq;
            const double* lr = &scr_D[lrow];
            const double* li = lr + nq;
            const double* ur = use_cache
                ? &cache.u_te[static_cast<size_t>((beg + i) * nf + act0[j]) * 2 * nq]
                : &scr_C[lrow];
            const double* ui = ur + nq;
            for (int q = 0; q < nq; ++q) acc[q] += ur[q] * lr[q] - ui[q] * li[q];
          }
          double* dq = dquad_out[0] + qbase;
          for (int q = 0; q < nq; ++q) dq[q] -= (qweight[q] * area) * acc[q];
        } else {
          for (int j = 0; j < n0; ++j) {
            const int b = bands[act0[j]];
            double* dq = dquad_out[b] + qbase;
            const size_t lrow = static_cast<size_t>(2 * (i * n0 + j)) * nq;
            const double* lr = &scr_D[lrow];
            const double* li = lr + nq;
            const double* ur = use_cache
                ? &cache.u_te[static_cast<size_t>((beg + i) * nf + act0[j]) * 2 * nq]
                : &scr_C[lrow];
            const double* ui = ur + nq;
            for (int q = 0; q < nq; ++q) {
              dq[q] -= (qweight[q] * area) * (ur[q] * lr[q] - ui[q] * li[q]);
            }
          }
        }
      }
    }
  }

  if (n1 > 0) {
    if (use_cache) ensure_u_cache_tm(earth_ids, nloc, ref_Dxi_T, ref_Deta_T, cache);
    const int max_rows = 2 * kTile * n1;
    scr_B.resize(static_cast<size_t>(max_rows) * nloc);
    scr_E.resize(static_cast<size_t>(max_rows) * nq);
    scr_F.resize(static_cast<size_t>(max_rows) * nq);
    if (!use_cache) {
      scr_A.resize(static_cast<size_t>(max_rows) * nloc);
      scr_C.resize(static_cast<size_t>(max_rows) * nq);
      scr_D.resize(static_cast<size_t>(max_rows) * nq);
    }

    for (int beg = 0; beg < ne; beg += kTile) {
      const int nb = std::min(kTile, ne - beg);
      const int nrows = 2 * nb * n1;
      for (int i = 0; i < nb; ++i) {
        const ElementData& el = elems[earth_ids[beg + i]];
        for (int j = 0; j < n1; ++j) {
          const int f = act1[j];
          const size_t r0 = static_cast<size_t>(2 * (i * n1 + j)) * nloc;
          const size_t r1 = r0 + nloc;
          const auto& lf = lam1[f];
          for (int k = 0; k < nloc; ++k) {
            const int g = el.gdof[k];
            scr_B[r0 + k] = lf[g].real();
            scr_B[r1 + k] = lf[g].imag();
          }
          if (!use_cache) {
            const auto& uf = bank[f].u[1];
            for (int k = 0; k < nloc; ++k) {
              const int g = el.gdof[k];
              scr_A[r0 + k] = uf[g].real();
              scr_A[r1 + k] = uf[g].imag();
            }
          }
        }
      }
      eigen_gemm(nrows, nq, nloc, scr_B.data(), ref_Dxi_T.data(), scr_E.data());
      eigen_gemm(nrows, nq, nloc, scr_B.data(), ref_Deta_T.data(), scr_F.data());
      if (!use_cache) {
        eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_Dxi_T.data(), scr_C.data());
        eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_Deta_T.data(), scr_D.data());
      }

      for (int i = 0; i < nb; ++i) {
        const int e = earth_ids[beg + i];
        const ElementData& el = elems[e];
        const size_t qbase = static_cast<size_t>(e) * nq;
        const double* sig_e = &qsigma[qbase];
        const double area = el.area, g00 = el.g00, g01 = el.g01, g11 = el.g11;
        if (!bands) {
          double a00[100] = {}, a01[100] = {}, a11[100] = {};
          for (int j = 0; j < n1; ++j) {
            const size_t lrow = static_cast<size_t>(2 * (i * n1 + j)) * nq;
            const double* lxr = &scr_E[lrow]; const double* lxi = lxr + nq;
            const double* ler = &scr_F[lrow]; const double* lei = ler + nq;
            const size_t uoff = use_cache ? static_cast<size_t>((beg + i) * nf + act1[j]) * 2 * nq : lrow;
            const double* uxr = use_cache ? &cache.u_tm_xi[uoff] : &scr_C[lrow];
            const double* uxi = uxr + nq;
            const double* uer = use_cache ? &cache.u_tm_et[uoff] : &scr_D[lrow];
            const double* uei = uer + nq;
            for (int q = 0; q < nq; ++q) {
              a00[q] += uxr[q] * lxr[q] - uxi[q] * lxi[q];
              a01[q] += (uxr[q] * ler[q] - uxi[q] * lei[q]) +
                        (uer[q] * lxr[q] - uei[q] * lxi[q]);
              a11[q] += uer[q] * ler[q] - uei[q] * lei[q];
            }
          }
          double* dq = dquad_out[0] + qbase;
          for (int q = 0; q < nq; ++q) {
            const double s = sig_e[q];
            dq[q] += ((qweight[q] * area) / (s * s)) * (g00 * a00[q] + g01 * a01[q] + g11 * a11[q]);
          }
        } else {
          double winv2[100];
          for (int q = 0; q < nq; ++q) {
            const double s = sig_e[q];
            winv2[q] = (qweight[q] * area) / (s * s);
          }
          for (int j = 0; j < n1; ++j) {
            const int b = bands[act1[j]];
            double* dq = dquad_out[b] + qbase;
            const size_t lrow = static_cast<size_t>(2 * (i * n1 + j)) * nq;
            const double* lxr = &scr_E[lrow]; const double* lxi = lxr + nq;
            const double* ler = &scr_F[lrow]; const double* lei = ler + nq;
            const size_t uoff = use_cache ? static_cast<size_t>((beg + i) * nf + act1[j]) * 2 * nq : lrow;
            const double* uxr = use_cache ? &cache.u_tm_xi[uoff] : &scr_C[lrow];
            const double* uxi = uxr + nq;
            const double* uer = use_cache ? &cache.u_tm_et[uoff] : &scr_D[lrow];
            const double* uei = uer + nq;
            for (int q = 0; q < nq; ++q) {
              const double d00 = uxr[q] * lxr[q] - uxi[q] * lxi[q];
              const double d01 = (uxr[q] * ler[q] - uxi[q] * lei[q]) +
                                 (uer[q] * lxr[q] - uei[q] * lxi[q]);
              const double d11 = uer[q] * ler[q] - uei[q] * lei[q];
              dq[q] += winv2[q] * (g00 * d00 + g01 * d01 + g11 * d11);
            }
          }
        }
      }
    }
  }
}

bool SolverSession::survey_adjoint_bands(const double* draw, int nstat, int nfreq,
                                         const int* bands, int count,
                                         double* const* dquad_out, int nquad_in,
                                         double* const* dvert_out, int nvert_in) {
  if (nfreq != static_cast<int>(bank.size()) || nstat != static_cast<int>(stations.size()) ||
      nquad_in != nt * nq || nvert_in != nv) {
    return false;
  }

  const Complex kI = imag_unit();
  const double tb0 = profile_on ? now_s() : 0.0;
  std::vector<std::vector<Complex>> lam0(nfreq), lam1(nfreq);
  std::vector<char> has0(nfreq, 0), has1(nfreq, 0);
  std::vector<std::vector<std::pair<int, double>>> dvert_per_freq(nfreq);
  std::atomic<bool> back_ok(true);
  std::atomic<int> back_cnt(0);

  const int nworkers = (p_te.per_freq_slots || p_tm.per_freq_slots) ? std::max(1, freq_threads) : 1;

  parallel_for_index(nfreq, nworkers, [&](int f) {
    if (!back_ok.load(std::memory_order_relaxed)) return;
    const int b = bands ? bands[f] : 0;
    if (b < 0 || b >= count) {
      back_ok.store(false, std::memory_order_relaxed);
      return;
    }
    const FreqSnapshot& snap = bank[f];
    const double omega = 2.0 * kPi * snap.freq;
    const double* df = draw + static_cast<size_t>(f) * nstat * 6;

    std::vector<Complex> p0(ndof, Complex(0.0, 0.0)), p1(ndof, Complex(0.0, 0.0));
    bool need0 = false, need1 = false;
    auto& dv_local = dvert_per_freq[f];
    for (int s = 0; s < nstat; ++s) {
      const int id = stations[s];
      const double drho_te = df[6 * s + 0], dphi_te = df[6 * s + 1];
      const double drho_tm = df[6 * s + 2], dphi_tm = df[6 * s + 3];
      if (snap.solve_mode[0] && (drho_te != 0.0 || dphi_te != 0.0)) {
        need0 = true;
        Complex de = 0.0;
        for (const auto& t : station_dz[s]) de += snap.u[0][t.gdof] * t.coeff;
        const Complex hy = de / (kI * omega * kMu0);
        const Complex ex = snap.u[0][id];
        const double rho = std::norm(ex / hy) / (omega * kMu0);
        const Complex c(2.0 * rho * drho_te, -(180.0 / kPi) * dphi_te);
        p0[id] += c / ex;
        const Complex factor = -(c / hy) / (kI * omega * kMu0);
        for (const auto& t : station_dz[s]) p0[t.gdof] += factor * t.coeff;
      }
      if (snap.solve_mode[1] && (drho_tm != 0.0 || dphi_tm != 0.0)) {
        need1 = true;
        Complex dh = 0.0;
        for (const auto& t : station_dz[s]) dh += snap.u[1][t.gdof] * t.coeff;
        const double sig_s = station_sigma[id];
        const Complex ey = dh / sig_s;
        const Complex hx = snap.u[1][id];
        const double rho = std::norm(ey / hx) / (omega * kMu0);
        const Complex c(2.0 * rho * drho_tm, -(180.0 / kPi) * dphi_tm);
        p1[id] += -(c / hx);
        const Complex factor = (c / ey) / sig_s;
        for (const auto& t : station_dz[s]) p1[t.gdof] += factor * t.coeff;
        dv_local.emplace_back(id, -c.real() / sig_s);
      }
    }
    if (need0) {
      if (!solve_symmetric_back(f, 0, p0, lam0[f])) {
        back_ok.store(false, std::memory_order_relaxed);
        return;
      }
      has0[f] = 1;
      back_cnt.fetch_add(1, std::memory_order_relaxed);
    }
    if (need1) {
      if (!solve_symmetric_back(f, 1, p1, lam1[f])) {
        back_ok.store(false, std::memory_order_relaxed);
        return;
      }
      has1[f] = 1;
      back_cnt.fetch_add(1, std::memory_order_relaxed);
    }
  });

  if (!back_ok.load(std::memory_order_relaxed)) return false;
  std::vector<int> act0, act1;
  for (int f = 0; f < nfreq; ++f) {
    const int b = bands ? bands[f] : 0;
    for (const auto& kv : dvert_per_freq[f]) dvert_out[b][kv.first] += kv.second;
    if (has0[f]) act0.push_back(f);
    if (has1[f]) act1.push_back(f);
  }
  const double tb1 = profile_on ? now_s() : 0.0;
  if (profile_on) {
    prof_adj_back += (tb1 - tb0);
    cnt_adj_back += back_cnt.load(std::memory_order_relaxed);
  }

  if (act0.empty() && act1.empty()) return true;

  adjoint_contract_eigen(earth_p2_elems, 6, p2_N_T, p2_Dxi_T, p2_Deta_T, cache_p2,
                         act0, act1, lam0, lam1, bands, dquad_out);
  adjoint_contract_eigen(earth_p4u_elems, 15, p4_N_T, p4_Dxi_T, p4_Deta_T, cache_p4u,
                         act0, act1, lam0, lam1, bands, dquad_out);

  const size_t n0 = act0.size(), n1 = act1.size();
  std::vector<Complex> ue0(n0 * 15), le0(n0 * 15), ue1(n1 * 15), le1(n1 * 15);
  for (int e : earth_p4c_elems) {
    const ElementData& el = elems[e];
    const int n = el.nloc;
    for (size_t i = 0; i < n0; ++i) {
      const int f = act0[i];
      for (int k = 0; k < n; ++k) {
        ue0[i * 15 + k] = bank[f].u[0][el.gdof[k]];
        le0[i * 15 + k] = lam0[f][el.gdof[k]];
      }
    }
    for (size_t i = 0; i < n1; ++i) {
      const int f = act1[i];
      for (int k = 0; k < n; ++k) {
        ue1[i * 15 + k] = bank[f].u[1][el.gdof[k]];
        le1[i * 15 + k] = lam1[f][el.gdof[k]];
      }
    }
    for (int q = 0; q < nq; ++q) {
      double N[15] = {}, G[15][2] = {};
      eval_p4c_basis(el, q, N, G);
      const double w = qweight[q] * el.area;
      const size_t qidx = static_cast<size_t>(e) * nq + q;
      for (size_t i = 0; i < n0; ++i) {
        const int b = bands ? bands[act0[i]] : 0;
        Complex uval = 0.0, lval = 0.0;
        for (int k = 0; k < n; ++k) {
          uval += N[k] * ue0[i * 15 + k];
          lval += N[k] * le0[i * 15 + k];
        }
        dquad_out[b][qidx] -= w * (uval * lval).real();
      }
      if (n1 > 0) {
        const double sig = qsigma[qidx];
        const double w_inv2 = w / (sig * sig);
        for (size_t i = 0; i < n1; ++i) {
          const int b = bands ? bands[act1[i]] : 0;
          Complex guy = 0.0, guz = 0.0, gly = 0.0, glz = 0.0;
          for (int k = 0; k < n; ++k) {
            guy += G[k][0] * ue1[i * 15 + k];
            guz += G[k][1] * ue1[i * 15 + k];
            gly += G[k][0] * le1[i * 15 + k];
            glz += G[k][1] * le1[i * 15 + k];
          }
          dquad_out[b][qidx] += w_inv2 * (guy * gly + guz * glz).real();
        }
      }
    }
  }
  if (profile_on) prof_adj_elem += (now_s() - tb1);
  return true;
}

// Tangent RHS assembly on earth elements.
void SolverSession::jvp_rhs_eigen(
    const std::vector<int>& earth_ids, int nloc,
    const std::vector<double>& ref_N,
    const std::vector<double>& ref_N_T,
    const std::vector<double>& ref_Dxi,
    const std::vector<double>& ref_Dxi_T,
    const std::vector<double>& ref_Deta,
    const std::vector<double>& ref_Deta_T,
    CachedGroupU& cache,
    const double* dquad,
    const std::vector<int>& act0, const std::vector<int>& act1,
    std::vector<std::vector<Complex>>& r0,
    std::vector<std::vector<Complex>>& r1) {
  const int n0 = static_cast<int>(act0.size());
  const int n1 = static_cast<int>(act1.size());
  const int ne_all = static_cast<int>(earth_ids.size());
  if (ne_all == 0) return;

  std::vector<int> nz_idx;
  nz_idx.reserve(ne_all);
  for (int idx = 0; idx < ne_all; ++idx) {
    const double* dq_e = dquad + static_cast<size_t>(earth_ids[idx]) * nq;
    for (int q = 0; q < nq; ++q) {
      if (dq_e[q] != 0.0) {
        nz_idx.push_back(idx);
        break;
      }
    }
  }
  const int ne = static_cast<int>(nz_idx.size());
  if (ne == 0) return;

  const int nf = static_cast<int>(bank.size());
  const bool use_cache = can_cache_u();
  constexpr int kTile = 32;

  if (n0 > 0) {
    if (use_cache) ensure_u_cache_te(earth_ids, nloc, ref_N_T, cache);
    const int max_rows = 2 * kTile * n0;
    scr_B.resize(static_cast<size_t>(max_rows) * nq);
    scr_C.resize(static_cast<size_t>(max_rows) * nloc);
    if (!use_cache) scr_A.resize(static_cast<size_t>(max_rows) * nloc);
    double fac[100];

    for (int beg = 0; beg < ne; beg += kTile) {
      const int nb = std::min(kTile, ne - beg);
      const int nrows = 2 * nb * n0;
      if (!use_cache) {
        for (int i = 0; i < nb; ++i) {
          const ElementData& el = elems[earth_ids[nz_idx[beg + i]]];
          for (int j = 0; j < n0; ++j) {
            const auto& uf = bank[act0[j]].u[0];
            const size_t row0 = static_cast<size_t>(2 * (i * n0 + j)) * nloc;
            const size_t row1 = row0 + nloc;
            for (int k = 0; k < nloc; ++k) {
              const int g = el.gdof[k];
              scr_A[row0 + k] = uf[g].real();
              scr_A[row1 + k] = uf[g].imag();
            }
          }
        }
        eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_N_T.data(), scr_B.data());
      }
      for (int i = 0; i < nb; ++i) {
        const int idx = nz_idx[beg + i];
        const int e = earth_ids[idx];
        const double area = elems[e].area;
        const double* dq_e = dquad + static_cast<size_t>(e) * nq;
        for (int q = 0; q < nq; ++q) fac[q] = -(qweight[q] * area * dq_e[q]);
        if (use_cache) {
          for (int j = 0; j < n0; ++j) {
            const double* ur = &cache.u_te[static_cast<size_t>(idx * nf + act0[j]) * 2 * nq];
            const double* ui = ur + nq;
            double* br = &scr_B[static_cast<size_t>(2 * (i * n0 + j)) * nq];
            double* bi = br + nq;
            for (int q = 0; q < nq; ++q) {
              br[q] = ur[q] * fac[q];
              bi[q] = ui[q] * fac[q];
            }
          }
        } else {
          const int rbeg = 2 * i * n0;
          for (int c = 0; c < 2 * n0; ++c) {
            double* u = &scr_B[static_cast<size_t>(rbeg + c) * nq];
            for (int q = 0; q < nq; ++q) u[q] *= fac[q];
          }
        }
      }
      eigen_gemm(nrows, nloc, nq, scr_B.data(), ref_N.data(), scr_C.data());
      for (int i = 0; i < nb; ++i) {
        const ElementData& el = elems[earth_ids[nz_idx[beg + i]]];
        for (int j = 0; j < n0; ++j) {
          auto& rf = r0[j];
          const size_t row0 = static_cast<size_t>(2 * (i * n0 + j)) * nloc;
          const size_t row1 = row0 + nloc;
          for (int k = 0; k < nloc; ++k) {
            rf[el.gdof[k]] += Complex(scr_C[row0 + k], scr_C[row1 + k]);
          }
        }
      }
    }
  }

  if (n1 > 0) {
    if (use_cache) ensure_u_cache_tm(earth_ids, nloc, ref_Dxi_T, ref_Deta_T, cache);
    const int max_rows = 2 * kTile * n1;
    scr_D.resize(static_cast<size_t>(max_rows) * nq);
    scr_E.resize(static_cast<size_t>(max_rows) * nq);
    scr_F.resize(static_cast<size_t>(max_rows) * nloc);
    if (!use_cache) {
      scr_A.resize(static_cast<size_t>(max_rows) * nloc);
      scr_B.resize(static_cast<size_t>(max_rows) * nq);
      scr_C.resize(static_cast<size_t>(max_rows) * nq);
    }
    double a00[100], a01[100], a11[100];

    for (int beg = 0; beg < ne; beg += kTile) {
      const int nb = std::min(kTile, ne - beg);
      const int nrows = 2 * nb * n1;
      if (!use_cache) {
        for (int i = 0; i < nb; ++i) {
          const ElementData& el = elems[earth_ids[nz_idx[beg + i]]];
          for (int j = 0; j < n1; ++j) {
            const auto& uf = bank[act1[j]].u[1];
            const size_t row0 = static_cast<size_t>(2 * (i * n1 + j)) * nloc;
            const size_t row1 = row0 + nloc;
            for (int k = 0; k < nloc; ++k) {
              const int g = el.gdof[k];
              scr_A[row0 + k] = uf[g].real();
              scr_A[row1 + k] = uf[g].imag();
            }
          }
        }
        eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_Dxi_T.data(), scr_B.data());
        eigen_gemm(nrows, nq, nloc, scr_A.data(), ref_Deta_T.data(), scr_C.data());
      }
      for (int i = 0; i < nb; ++i) {
        const int idx = nz_idx[beg + i];
        const int e = earth_ids[idx];
        const ElementData& el = elems[e];
        const size_t qbase = static_cast<size_t>(e) * nq;
        const double* sig_e = &qsigma[qbase];
        const double* dq_e = dquad + qbase;
        const double area = el.area, g00 = el.g00, g01 = el.g01, g11 = el.g11;
        for (int q = 0; q < nq; ++q) {
          const double s = sig_e[q];
          const double coeff = (qweight[q] * area * dq_e[q]) / (s * s);
          a00[q] = coeff * g00;
          a01[q] = coeff * g01;
          a11[q] = coeff * g11;
        }
        for (int j = 0; j < n1; ++j) {
          const size_t foff = static_cast<size_t>(2 * (i * n1 + j)) * nq;
          const size_t uoff = use_cache ? static_cast<size_t>(idx * nf + act1[j]) * 2 * nq : foff;
          const double* uxr = use_cache ? &cache.u_tm_xi[uoff] : &scr_B[foff];
          const double* uxi = uxr + nq;
          const double* uer = use_cache ? &cache.u_tm_et[uoff] : &scr_C[foff];
          const double* uei = uer + nq;
          double* fxr = &scr_D[foff]; double* fxi = fxr + nq;
          double* fer = &scr_E[foff]; double* fei = fer + nq;
          for (int q = 0; q < nq; ++q) {
            fxr[q] = a00[q] * uxr[q] + a01[q] * uer[q];
            fer[q] = a01[q] * uxr[q] + a11[q] * uer[q];
            fxi[q] = a00[q] * uxi[q] + a01[q] * uei[q];
            fei[q] = a01[q] * uxi[q] + a11[q] * uei[q];
          }
        }
      }
      eigen_gemm(nrows, nloc, nq, scr_D.data(), ref_Dxi.data(), scr_F.data(), false);
      eigen_gemm(nrows, nloc, nq, scr_E.data(), ref_Deta.data(), scr_F.data(), true);
      for (int i = 0; i < nb; ++i) {
        const ElementData& el = elems[earth_ids[nz_idx[beg + i]]];
        for (int j = 0; j < n1; ++j) {
          auto& rf = r1[j];
          const size_t row0 = static_cast<size_t>(2 * (i * n1 + j)) * nloc;
          const size_t row1 = row0 + nloc;
          for (int k = 0; k < nloc; ++k) {
            const int g = el.gdof[k];
            if (!is_air_dof[g]) rf[g] += Complex(scr_F[row0 + k], scr_F[row1 + k]);
          }
        }
      }
    }
  }
}

bool SolverSession::survey_jvp_selected(const double* dquad, int nquad_in,
                                        const double* dvert, int nvert_in,
                                        double* draw, int nstat, int nfreq,
                                        const int* selected) {
  if (nfreq != static_cast<int>(bank.size()) || nstat != static_cast<int>(stations.size()) ||
      nquad_in != nt * nq || nvert_in != nv) {
    return false;
  }
  std::memset(draw, 0, sizeof(double) * static_cast<size_t>(nfreq) * nstat * 6);

  std::vector<int> act0, act1;
  for (int f = 0; f < nfreq; ++f) {
    if (selected && selected[f] == 0) continue;
    if (bank[f].solve_mode[0]) act0.push_back(f);
    if (bank[f].solve_mode[1]) act1.push_back(f);
  }
  if (act0.empty() && act1.empty()) return true;

  const Complex kI = imag_unit();
  const double tj0 = profile_on ? now_s() : 0.0;
  const size_t n0 = act0.size(), n1 = act1.size();
  std::vector<std::vector<Complex>> r0(n0, std::vector<Complex>(ndof, Complex(0.0, 0.0)));
  std::vector<std::vector<Complex>> r1(n1, std::vector<Complex>(ndof, Complex(0.0, 0.0)));

  jvp_rhs_eigen(earth_p2_elems, 6, p2_N, p2_N_T, p2_Dxi, p2_Dxi_T, p2_Deta, p2_Deta_T,
                cache_p2, dquad, act0, act1, r0, r1);
  jvp_rhs_eigen(earth_p4u_elems, 15, p4_N, p4_N_T, p4_Dxi, p4_Dxi_T, p4_Deta, p4_Deta_T,
                cache_p4u, dquad, act0, act1, r0, r1);

  std::vector<Complex> ue0(n0 * 15), ue1(n1 * 15);
  for (int e : earth_p4c_elems) {
    const ElementData& el = elems[e];
    const double* dq_e = dquad + static_cast<size_t>(e) * nq;
    bool any_nz = false;
    for (int q = 0; q < nq; ++q) {
      if (dq_e[q] != 0.0) {
        any_nz = true;
        break;
      }
    }
    if (!any_nz) continue;
    const int n = el.nloc;
    for (size_t i = 0; i < n0; ++i) {
      for (int k = 0; k < n; ++k) ue0[i * 15 + k] = bank[act0[i]].u[0][el.gdof[k]];
    }
    for (size_t i = 0; i < n1; ++i) {
      for (int k = 0; k < n; ++k) ue1[i * 15 + k] = bank[act1[i]].u[1][el.gdof[k]];
    }
    for (int q = 0; q < nq; ++q) {
      const double dsig = dq_e[q];
      if (dsig == 0.0) continue;
      double N[15] = {}, G[15][2] = {};
      eval_p4c_basis(el, q, N, G);
      const double w = qweight[q] * el.area;
      const size_t qidx = static_cast<size_t>(e) * nq + q;
      for (size_t i = 0; i < n0; ++i) {
        Complex uval = 0.0;
        for (int k = 0; k < n; ++k) uval += N[k] * ue0[i * 15 + k];
        const Complex fac = -(w * dsig) * uval;
        for (int k = 0; k < n; ++k) r0[i][el.gdof[k]] += fac * N[k];
      }
      if (n1 > 0) {
        const double sig = qsigma[qidx];
        const double coeff = w * dsig / (sig * sig);
        for (size_t i = 0; i < n1; ++i) {
          Complex guy = 0.0, guz = 0.0;
          for (int k = 0; k < n; ++k) {
            guy += G[k][0] * ue1[i * 15 + k];
            guz += G[k][1] * ue1[i * 15 + k];
          }
          for (int k = 0; k < n; ++k) {
            const int g = el.gdof[k];
            if (!is_air_dof[g]) r1[i][g] += coeff * (guy * G[k][0] + guz * G[k][1]);
          }
        }
      }
    }
  }
  const double tj1 = profile_on ? now_s() : 0.0;
  if (profile_on) prof_jvp_elem += (tj1 - tj0);

  std::atomic<bool> jvp_ok(true);
  std::atomic<int> jvp_cnt(0);
  const int nworkers = (p_te.per_freq_slots || p_tm.per_freq_slots) ? std::max(1, freq_threads) : 1;
  const int total_tasks = static_cast<int>(n0 + n1);

  parallel_for_index(total_tasks, nworkers, [&](int task) {
    if (!jvp_ok.load(std::memory_order_relaxed)) return;
    if (task < static_cast<int>(n0)) {
      const size_t i = static_cast<size_t>(task);
      const int f = act0[i];
      const double omega = 2.0 * kPi * bank[f].freq;
      std::vector<Complex> du0;
      if (!solve_symmetric_back(f, 0, r0[i], du0)) {
        jvp_ok.store(false, std::memory_order_relaxed);
        return;
      }
      jvp_cnt.fetch_add(1, std::memory_order_relaxed);
      double* out_f = draw + static_cast<size_t>(f) * nstat * 6;
      for (int s = 0; s < nstat; ++s) {
        const int id = stations[s];
        Complex de = 0.0, dde = 0.0;
        for (const auto& t : station_dz[s]) {
          de += bank[f].u[0][t.gdof] * t.coeff;
          dde += du0[t.gdof] * t.coeff;
        }
        const Complex hy = de / (kI * omega * kMu0);
        const Complex dhy = dde / (kI * omega * kMu0);
        const Complex ex = bank[f].u[0][id], dex = du0[id];
        const double rho = std::norm(ex / hy) / (omega * kMu0);
        const Complex dlnz = dex / ex - dhy / hy;
        out_f[6 * s + 0] = 2.0 * rho * dlnz.real();
        out_f[6 * s + 1] = (180.0 / kPi) * dlnz.imag();
      }
    } else {
      const size_t i = static_cast<size_t>(task - static_cast<int>(n0));
      const int f = act1[i];
      const double omega = 2.0 * kPi * bank[f].freq;
      std::vector<Complex> du1;
      if (!solve_symmetric_back(f, 1, r1[i], du1)) {
        jvp_ok.store(false, std::memory_order_relaxed);
        return;
      }
      jvp_cnt.fetch_add(1, std::memory_order_relaxed);
      double* out_f = draw + static_cast<size_t>(f) * nstat * 6;
      for (int s = 0; s < nstat; ++s) {
        const int id = stations[s];
        Complex dh = 0.0, ddh = 0.0;
        for (const auto& t : station_dz[s]) {
          dh += bank[f].u[1][t.gdof] * t.coeff;
          ddh += du1[t.gdof] * t.coeff;
        }
        const double sig_s = station_sigma[id];
        const Complex ey = dh / sig_s;
        const Complex dey = ddh / sig_s - (ey / sig_s) * dvert[id];
        const Complex hx = bank[f].u[1][id], dhx = du1[id];
        const double rho = std::norm(ey / hx) / (omega * kMu0);
        const Complex dlnz = dey / ey - dhx / hx;
        out_f[6 * s + 2] = 2.0 * rho * dlnz.real();
        out_f[6 * s + 3] = (180.0 / kPi) * dlnz.imag();
      }
    }
  });

  if (!jvp_ok.load(std::memory_order_relaxed)) return false;
  if (profile_on) {
    prof_jvp_back += (now_s() - tj1);
    cnt_jvp_back += jvp_cnt.load(std::memory_order_relaxed);
  }
  return true;
}

}  // namespace psmt2d
