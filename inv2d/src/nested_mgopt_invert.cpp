// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/nested_mgopt.hpp"
#include "inv2d/nested_mgopt_detail.hpp"

#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/survey.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace {

using mgopt_detail::EarthMeshData;
using mgopt_detail::MgoptLogRow;
using mgopt_detail::MgoptStateSummary;
using mgopt_detail::Vector;
using mgopt_detail::build_coarse_station_p4_orders;
using mgopt_detail::build_full_log10;
using mgopt_detail::diag_max_of;
using mgopt_detail::dot;
using mgopt_detail::ensure_dir;
using mgopt_detail::extract_earth;
using mgopt_detail::hessian_times;
using mgopt_detail::internal_value;
using mgopt_detail::prolong_linear_ps;
using mgopt_detail::quad_energy;
using mgopt_detail::restrict_linear_ps_transpose;
using mgopt_detail::solve_gncg;
using mgopt_detail::write_iteration_file;
using mgopt_detail::write_rms_file;
using mgopt_detail::write_state_json;

void fail_status(InvertStatus& status, int code, const std::string& message) {
  status.code = code;
  status.message = message;
  status.stop.clear();
}

bool env_flag_enabled(const char* name) {
  const char* val = std::getenv(name);
  return val != nullptr && val[0] != '\0' && val[0] != '0';
}

// Holds all shared state across the three multiscale stages (plus optional KKT polish):
//   Stage 1: Coarse-grid FMG warm start (1-DOF background alignment, Rayleigh lambda0
//            calibration, coarse GNCG annealing) prolonged to the fine grid.
//   Stage 2: Fine-grid verification and optional two-grid tau_c MG/Opt V-cycles.
//   Stage 3: Fine-grid GNCG finish with adaptive cooling and noise-floor plateau stopping.
//   Optional polish: Feasible minimum-structure KKT polishing (min Phi_m s.t. Phi_d <= target).
struct MgoptDriver {
  const Control& control;
  ForwardMesh& fine_mesh;
  ForwardMesh& coarse_mesh;
  const std::vector<Datum>& data;
  const std::vector<double>& freqs;
  const std::vector<size_t>& freq_index;
  EarthMeshData& fine_e;
  EarthMeshData& coarse_e;
  const Log10Pull& pull_c2f;
  const Log10Pull& pull_f2c;
  const PSRegularization& ps_f;
  const PSRegularization& ps_c;
  const ModelHessian& H_f;
  const ModelHessian& H_c;
  const ForwardRequest& req_f;
  const ForwardRequest& req_c;

  PSGradientPenalty penalty;
  bool nonquad_model = false;
  double log_min = 0.0;
  double log_max = 0.0;
  double rms_target = 1.0;
  double target_phi_d = 0.0;
  double lambda_min = 1.0e-5;
  double huber_delta = 0.0;
  int max_outer = 20;
  double transpose_rel = 0.0;

  // Mutable optimization state shared across phases.
  Vector m_c;
  Vector m_f;
  double phi_d_f = 0.0;
  double phi_m_f = 0.0;
  double rms_f = 0.0;
  double lambda = 0.0;
  double lambda_init = 0.0;
  Vector g_d_f;
  Vector irls_w_f;
  Vector freq_energy_f;
  std::vector<Prediction> accepted_pred;
  std::vector<MgoptLogRow> log_rows;

  bool use_selected_jvp = true;
  bool use_coarse_mg = true;
  bool hit_noise_floor = false;
  bool hit_lambda_min = false;
  bool skip_coarse_fmg = false;
  bool skip_vcycle = false;
  bool force_full_freq = false;
  int global_step = 0;

  size_t fine_fwd = 0, fine_adj = 0, fine_jvp = 0;
  size_t coarse_fwd = 0, coarse_adj = 0, coarse_jvp = 0;
  std::chrono::steady_clock::time_point t0;
  std::string error;

  double elapsed() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  // Evaluates Phi_m, its gradient, and optionally its majorizer Hessian.
  void eval_model_term(const PSRegularization& ps, const ModelHessian& H_const,
                       const Vector& m, const Vector& prior,
                       double& phi_m, Vector& grad_m, ModelHessian& H_cur, bool need_H) const {
    if (!nonquad_model) {
      Vector delta(m.size());
      for (size_t i = 0; i < m.size(); ++i) delta[i] = m[i] - prior[i];
      hessian_times(H_const, delta, grad_m);
      phi_m = 0.5 * dot(delta, grad_m);
      if (need_H) H_cur = H_const;
      return;
    }
    ps.evaluate(m, prior, penalty, phi_m, grad_m, H_cur, need_H);
  }

  // Evaluates only the scalar model regularization energy Phi_m.
  double eval_model_energy(const PSRegularization& ps, const ModelHessian& H_const,
                           const Vector& m, const Vector& prior) const {
    if (!nonquad_model) return quad_energy(H_const, m, prior);
    double phi = 0.0;
    Vector g_unused;
    ModelHessian H_unused;
    ps.evaluate(m, prior, penalty, phi, g_unused, H_unused, false);
    return phi;
  }

  // Evaluates data misfit (L2 or Huber IRLS) and optionally the data gradient via VJP.
  int eval_session_data(HP3DataSession& sess, const Vector& full_m, bool with_grad,
                        double& phi_out, Vector& raw_grad_out, Vector& res_out,
                        Vector& irls_w_out, std::vector<Prediction>& pred_out) {
    if (!(huber_delta > 0.0)) {
      irls_w_out.clear();
      return sess.evaluate(full_m, with_grad, phi_out, raw_grad_out, res_out, pred_out, error);
    }
    double l2_phi = 0.0;
    Vector dummy_g;
    if (sess.evaluate(full_m, false, l2_phi, dummy_g, res_out, pred_out, error) != 0) return 1;
    Vector gcov;
    huber_misfit_and_weights(res_out, huber_delta, phi_out, gcov, irls_w_out);
    if (with_grad) {
      if (sess.vjp(full_m, gcov, raw_grad_out, error) != 0) return 1;
    } else {
      raw_grad_out.clear();
    }
    return 0;
  }

  // Aggregates weighted squared residuals per frequency for importance-sampled JVP.
  Vector compute_freq_energy(const Vector& residual, const Vector& irls_w) const {
    Vector fe(freqs.size(), 0.0);
    for (size_t i = 0; i < residual.size() && i < freq_index.size(); ++i) {
      const double w = (i < irls_w.size()) ? irls_w[i] : 1.0;
      fe[freq_index[i]] += w * residual[i] * residual[i];
    }
    return fe;
  }

  void accumulate_coarse_counts(const HP3DataSession& s) {
    coarse_fwd += s.full_forward_calls();
    coarse_adj += s.adjoint_calls();
    coarse_jvp += s.jvp_calls();
  }

  void accumulate_fine_counts(const HP3DataSession& s) {
    fine_fwd += s.full_forward_calls();
    fine_adj += s.adjoint_calls();
    fine_jvp += s.jvp_calls();
  }

  // Phase 1a: 1-DOF uniform half-space Gauss-Newton pre-alignment on the coarse mesh.
  // Removes gross prior-background bias with zero spatial roughness penalty before
  // starting the full-space inversion.
  double align_coarse_background(HP3DataSession& coarse_session, Vector& full_c,
                                 double& pd_c, double& rms_c, Vector& g_dc,
                                 Vector& res_c, Vector& irls_w_c,
                                 std::vector<Prediction>& pred_c) {
    const size_t ne_c = coarse_e.full_idx.size();
    double total_bg_shift = 0.0;
    for (int bg_it = 1; bg_it <= 3 && rms_c > rms_target; ++bg_it) {
      double g1 = 0.0;
      for (size_t i = 0; i < ne_c; ++i) g1 += g_dc[i];
      Vector ones_full(full_c.size(), 0.0), j1;
      for (size_t i = 0; i < ne_c; ++i) {
        ones_full[static_cast<size_t>(coarse_e.full_idx[i])] = 1.0;
      }
      if (coarse_session.jvp(full_c, ones_full, j1, error) != 0) break;
      double h1 = 0.0;
      for (size_t i = 0; i < j1.size(); ++i) {
        const double w = (i < irls_w_c.size()) ? irls_w_c[i] : 1.0;
        h1 += 2.0 * w * j1[i] * j1[i];
      }
      if (!(h1 > 1e-12) || !std::isfinite(h1)) break;
      const double dc = std::max(-1.5, std::min(1.5, -g1 / h1));
      if (std::abs(dc) < 0.03) break;

      double alpha = 1.0;
      bool bg_acc = false;
      Vector mc_tr(ne_c), fc_tr, rg_tr, rs_tr, iw_tr;
      std::vector<Prediction> pr_tr;
      double pd_tr = 0.0;
      for (int bt = 0; bt < 5 && alpha > 1e-3; ++bt) {
        for (size_t i = 0; i < ne_c; ++i) {
          mc_tr[i] = std::max(log_min, std::min(log_max, m_c[i] + alpha * dc));
        }
        fc_tr = build_full_log10(coarse_mesh, coarse_e.full_idx, mc_tr);
        if (eval_session_data(coarse_session, fc_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
          alpha *= 0.5;
          continue;
        }
        if (pd_tr < pd_c * (1.0 - 1e-4)) {
          bg_acc = true;
          total_bg_shift += alpha * dc;
          m_c = std::move(mc_tr);
          full_c = std::move(fc_tr);
          pd_c = pd_tr;
          res_c = std::move(rs_tr);
          irls_w_c = std::move(iw_tr);
          rms_c = std::sqrt(pd_c / static_cast<double>(data.size()));
          break;
        }
        alpha *= 0.5;
      }
      std::fprintf(stderr, "fmg_bg_align %d acc %d dc %+.4f total_shift %+.4f rms_c %.6f c_fwd %zu t %.1fs\n",
                   bg_it, bg_acc ? 1 : 0, alpha * dc, total_bg_shift, rms_c,
                   coarse_session.full_forward_calls(), elapsed());
      std::fflush(stderr);
      if (!bg_acc) {
        Vector raw_gc;
        eval_session_data(coarse_session, full_c, false, pd_c, raw_gc, res_c, irls_w_c, pred_c);
        break;
      }
      Vector raw_gc;
      if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) break;
      for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
      if (rms_c <= rms_target) break;
    }
    return total_bg_shift;
  }

  // Calibrates initial regularization weight lambda_0 by the Rayleigh quotient ratio
  // (u^T H_d u) / lambda_max(H_m) along the unit data gradient u = g_d / ||g_d||.
  double calibrate_initial_lambda(HP3DataSession& coarse_session, const Vector& full_c,
                                  const Vector& g_dc, const Vector& irls_w_c,
                                  const ModelHessian& H_c_init, double lam_fallback) {
    const size_t ne_c = coarse_e.full_idx.size();
    if (!control.lambda_auto) return control.lambda0;

    const double gd_norm = std::sqrt(dot(g_dc, g_dc));
    double ut_hd_u = 0.0;
    if (gd_norm > 1e-24) {
      Vector u_full(full_c.size(), 0.0), ju_dir;
      for (size_t i = 0; i < ne_c; ++i) {
        u_full[static_cast<size_t>(coarse_e.full_idx[i])] = g_dc[i] / gd_norm;
      }
      if (coarse_session.jvp(full_c, u_full, ju_dir, error) == 0) {
        for (size_t i = 0; i < ju_dir.size(); ++i) {
          const double w = (i < irls_w_c.size()) ? irls_w_c[i] : 1.0;
          ut_hd_u += 2.0 * w * ju_dir[i] * ju_dir[i];
        }
      }
    }

    // 6-step power iteration for lambda_max(H_m).
    Vector q(ne_c), hq;
    for (size_t i = 0; i < ne_c; ++i) q[i] = (i & 1u) ? -1.0 : 1.0;
    double qn = std::sqrt(dot(q, q));
    for (double& v : q) v /= std::max(1e-24, qn);
    double lam_max_hm = 0.0;
    for (int pit = 0; pit < 6; ++pit) {
      hessian_times(H_c_init, q, hq);
      lam_max_hm = dot(q, hq);
      qn = std::sqrt(dot(hq, hq));
      if (!(qn > 1e-24)) break;
      for (size_t i = 0; i < ne_c; ++i) q[i] = hq[i] / qn;
    }
    return rayleigh_gn_lambda0(ut_hd_u, lam_max_hm, lam_fallback);
  }

  // Phase 1: Coarse-grid FMG warm start followed by C1 prolongation to the fine grid.
  bool run_phase1_coarse_fmg() {
    if (skip_coarse_fmg) {
      use_coarse_mg = false;
      return true;
    }
    const size_t ne_c = coarse_e.full_idx.size();
    const size_t ne_f = fine_e.full_idx.size();
    if (m_c.size() != ne_c) m_c = coarse_e.prior;

    {
      HP3DataSession coarse_session(coarse_mesh, data, freqs, req_c);
      std::string sel_err;
      use_selected_jvp = !force_full_freq && coarse_session.supports_selected_jvp(sel_err);

      double pd_c = 0.0, pm_c = 0.0;
      Vector raw_gc, res_c, irls_w_c;
      std::vector<Prediction> pred_c;
      Vector full_c = build_full_log10(coarse_mesh, coarse_e.full_idx, m_c);
      if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) {
        return false;
      }
      Vector g_dc(ne_c), hm_c;
      for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
      double rms_c = std::sqrt(pd_c / static_cast<double>(data.size()));
      std::fprintf(stderr, "fmg_coarse_init rms_c %.6f phi_d_c %.6g transpose_rel %.3e huber %.3g t %.1fs\n",
                   rms_c, pd_c, transpose_rel, huber_delta, elapsed());
      std::fflush(stderr);

      const double total_bg_shift =
          align_coarse_background(coarse_session, full_c, pd_c, rms_c, g_dc, res_c, irls_w_c, pred_c);

      // Shift the uniform half-space prior to the data-optimal background when no
      // explicit reference model is provided, keeping Phi_m = 0 at the start.
      if (control.reference.empty() && std::abs(total_bg_shift) > 0.0) {
        for (double& v : coarse_e.prior) v = std::max(log_min, std::min(log_max, v + total_bg_shift));
        for (double& v : fine_e.prior) v = std::max(log_min, std::min(log_max, v + total_bg_shift));
      }

      ModelHessian H_c_cur;
      eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
      const double lam_fallback = pd_c / ps_c.unit_shift_energy();
      const ModelHessian& H_c_init = nonquad_model ? H_c_cur : H_c;
      lambda = calibrate_initial_lambda(coarse_session, full_c, g_dc, irls_w_c, H_c_init, lam_fallback);
      if (!(lambda > 0.0) || !std::isfinite(lambda)) lambda = lam_fallback;
      lambda_init = lambda;
      std::fprintf(stderr, "fmg_lambda0_init lam %.4g fallback %.4g t %.1fs\n", lambda, lam_fallback, elapsed());
      std::fflush(stderr);

      // Phase 1b: Coarse-grid full-space inexact Gauss-Newton-CG with energy-balance annealing.
      int consec_reject = 0;
      int floor_steps = 0;
      int plateau_steps = 0;
      for (int fmg_it = 1; fmg_it <= 25 && rms_c > rms_target; ++fmg_it) {
        ++global_step;
        const Vector freq_energy_c = compute_freq_energy(res_c, irls_w_c);
        const std::vector<int> weights = use_selected_jvp
                                             ? importance_frequency_weights(freq_energy_c, global_step)
                                             : std::vector<int>{};
        Vector g_tot(ne_c);
        for (size_t i = 0; i < ne_c; ++i) g_tot[i] = g_dc[i] + lambda * hm_c[i];
        const ModelHessian& H_c_use = nonquad_model ? H_c_cur : H_c;
        const double gd2 = dot(g_dc, g_dc);
        const double hmax_c = nonquad_model ? diag_max_of(H_c_use) : coarse_e.hmax;
        const double gamma = std::max(1.0e-6 * lambda * hmax_c,
                                      gd2 / std::max(1.0, 2.0 * pd_c * static_cast<double>(ne_c)));
        FactoredModelPreconditioner prec_c(H_c_use, lambda, Vector(ne_c, gamma));
        const int cg_budget = (rms_c > 3.0) ? 3 : 5;
        const double cg_rtol = (rms_c > 3.0) ? 0.2 : 0.1;
        const Vector dm_c = solve_gncg(H_c_use, prec_c, lambda, m_c, g_tot, log_min, log_max,
                                       full_c, coarse_e.full_idx, freq_index, weights, irls_w_c,
                                       coarse_session, cg_budget, cg_rtol, error);

        const double slope = dot(g_tot, dm_c);
        const double phi_old = pd_c + lambda * pm_c;
        const double prev_rms_c = rms_c;
        bool acc = false;
        double rel_c = 0.0;
        if (slope < 0.0 && std::isfinite(slope)) {
          double alpha = 1.0, max_dm = 0.0;
          for (size_t i = 0; i < ne_c; ++i) max_dm = std::max(max_dm, std::abs(dm_c[i]));
          if (max_dm > 1.0) alpha = 1.0 / max_dm;
          Vector mc_tr(ne_c), fc_tr, rg_tr, rs_tr, iw_tr;
          std::vector<Prediction> pr_tr;
          double pd_tr = 0.0, pm_tr = 0.0;
          for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
            double act_s = 0.0;
            for (size_t i = 0; i < ne_c; ++i) {
              mc_tr[i] = std::max(log_min, std::min(log_max, m_c[i] + alpha * dm_c[i]));
              act_s += g_tot[i] * (mc_tr[i] - m_c[i]);
            }
            fc_tr = build_full_log10(coarse_mesh, coarse_e.full_idx, mc_tr);
            if (eval_session_data(coarse_session, fc_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
              alpha *= 0.5;
              continue;
            }
            pm_tr = eval_model_energy(ps_c, H_c, mc_tr, coarse_e.prior);
            if (act_s < 0.0 && pd_tr + lambda * pm_tr <= phi_old + 1e-4 * act_s) {
              acc = true;
              rel_c = (phi_old - (pd_tr + lambda * pm_tr)) / std::max(1.0, phi_old);
              m_c = std::move(mc_tr);
              full_c = std::move(fc_tr);
              pd_c = pd_tr;
              pm_c = pm_tr;
              res_c = std::move(rs_tr);
              irls_w_c = std::move(iw_tr);
              rms_c = std::sqrt(pd_c / static_cast<double>(data.size()));
              break;
            }
            alpha *= 0.5;
          }
        }
        std::fprintf(stderr, "fmg_coarse_full %d acc %d rms_c %.6f phi_m_c %.6g lam %.4g rel %.3e c_fwd %zu t %.1fs\n",
                     fmg_it, acc ? 1 : 0, rms_c, pm_c, lambda, rel_c,
                     coarse_session.full_forward_calls(), elapsed());
        std::fflush(stderr);
        if (rms_c <= rms_target) break;
        if (!acc) {
          ++consec_reject;
          if (lambda > lambda_min && consec_reject <= 2) {
            lambda = std::max(lambda_min, 0.5 * lambda);
            floor_steps = 0;
            if (eval_session_data(coarse_session, full_c, false, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) break;
            continue;
          }
          break;
        }
        consec_reject = 0;
        if (is_noise_floor_plateau(prev_rms_c, rms_c, lambda, lambda_init, pd_c, pm_c, plateau_steps)) {
          std::fprintf(stderr, "fmg_coarse_plateau_handoff rms_c %.6f phi_m_c %.6g lam %.4g t %.1fs\n",
                       rms_c, pm_c, lambda, elapsed());
          std::fflush(stderr);
          break;
        }
        if (should_exit_coarse_fmg_to_fine(rms_c, rms_target, rel_c, floor_steps)) break;
        if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) break;
        for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
        eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
        if ((lambda * pm_c > pd_c || rel_c < 0.05) && lambda > lambda_min) {
          const double eq_ratio = (lambda * pm_c > 1e-12) ? (0.5 * pd_c / (lambda * pm_c)) : 0.5;
          const double ratio = std::max(0.25, std::min(0.5, eq_ratio));
          lambda = std::max(lambda_min, lambda * ratio);
        }
      }
      accumulate_coarse_counts(coarse_session);
    }

    // Prolong the coarse FMG solution onto the fine earth mesh via exact C1 Powell-Sabin interpolation.
    m_f = prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, m_c);
    for (double& v : m_f) v = std::max(log_min, std::min(log_max, v));
    return true;
  }

  // Executes one fine-grid inexact Gauss-Newton-CG step with projected Armijo backtracking.
  std::pair<bool, double> run_fine_step(HP3DataSession& fine_session, bool need_init_eval, int max_cg) {
    const size_t ne_f = fine_e.full_idx.size();
    Vector full_f = build_full_log10(fine_mesh, fine_e.full_idx, m_f);
    if (need_init_eval) {
      Vector raw_gf, res_f;
      std::vector<Prediction> pred_f;
      if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) != 0) {
        throw std::runtime_error("fine step init failed: " + error);
      }
      for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
      freq_energy_f = compute_freq_energy(res_f, irls_w_f);
    }

    Vector hmf, gf(ne_f);
    ModelHessian H_f_cur;
    eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, hmf, H_f_cur, nonquad_model);
    const ModelHessian& H_f_use = nonquad_model ? H_f_cur : H_f;
    for (size_t i = 0; i < ne_f; ++i) gf[i] = g_d_f[i] + lambda * hmf[i];

    ++global_step;
    const std::vector<int> weights = use_selected_jvp
                                         ? importance_frequency_weights(freq_energy_f, global_step)
                                         : std::vector<int>{};
    const double gd2 = dot(g_d_f, g_d_f);
    const double hmax_f = nonquad_model ? diag_max_of(H_f_use) : fine_e.hmax;
    const double gamma = std::max(1.0e-6 * lambda * hmax_f,
                                  gd2 / std::max(1.0, 2.0 * phi_d_f * static_cast<double>(ne_f)));
    FactoredModelPreconditioner prec_f(H_f_use, lambda, Vector(ne_f, gamma));
    const Vector sm_dir = solve_gncg(H_f_use, prec_f, lambda, m_f, gf, log_min, log_max,
                                     full_f, fine_e.full_idx, freq_index, weights, irls_w_f,
                                     fine_session, max_cg, 0.1, error);

    const double sm_slope = dot(gf, sm_dir);
    const double phi_sm_old = phi_d_f + lambda * phi_m_f;
    bool sm_acc = false;
    double rel_sm = 0.0;
    double max_dlog = 0.0;
    if (sm_slope < 0.0 && std::isfinite(sm_slope)) {
      double alpha = 1.0, max_s = 0.0;
      for (size_t i = 0; i < ne_f; ++i) max_s = std::max(max_s, std::abs(sm_dir[i]));
      if (max_s > 1.0) alpha = 1.0 / max_s;
      Vector mf_tr(ne_f), raw_gf, res_f, iw_tr;
      std::vector<Prediction> pred_f;
      double pd_tr = 0.0, pm_tr = 0.0;
      for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
        double act_s = 0.0;
        for (size_t i = 0; i < ne_f; ++i) {
          mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * sm_dir[i]));
          act_s += gf[i] * (mf_tr[i] - m_f[i]);
        }
        const Vector full_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
        if (eval_session_data(fine_session, full_tr, false, pd_tr, raw_gf, res_f, iw_tr, pred_f) != 0) {
          alpha *= 0.5;
          continue;
        }
        pm_tr = eval_model_energy(ps_f, H_f, mf_tr, fine_e.prior);
        if (act_s < 0.0 && pd_tr + lambda * pm_tr <= phi_sm_old + 1e-4 * act_s) {
          sm_acc = true;
          rel_sm = (phi_sm_old - (pd_tr + lambda * pm_tr)) / std::max(1.0, phi_sm_old);
          for (size_t i = 0; i < ne_f; ++i) max_dlog = std::max(max_dlog, std::abs(mf_tr[i] - m_f[i]));
          m_f = std::move(mf_tr);
          phi_d_f = pd_tr;
          phi_m_f = pm_tr;
          irls_w_f = std::move(iw_tr);
          rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
          accepted_pred = std::move(pred_f);
          log_rows.push_back(MgoptLogRow{static_cast<int>(log_rows.size()), rms_f, lambda, phi_d_f, phi_m_f, max_dlog});
          if (rms_f > rms_target) {
            if (eval_session_data(fine_session, full_tr, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) != 0) {
              throw std::runtime_error("fine step adjoint failed: " + error);
            }
            for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
            freq_energy_f = compute_freq_energy(res_f, irls_w_f);
          }
          break;
        }
        alpha *= 0.5;
      }
    }
    return std::make_pair(sm_acc, rel_sm);
  }

  // Runs fine-grid GNCG finish iterations with annealing and noise-floor plateau protection.
  void run_fine_finish_loop(HP3DataSession& fine_session, bool initial_need_refresh) {
    int fine_plat = 0;
    bool need_refresh = initial_need_refresh;
    for (int fstep = 1; fstep <= max_outer && rms_f > rms_target; ++fstep) {
      const double prev_rms_f = rms_f;
      const std::pair<bool, double> r = run_fine_step(fine_session, need_refresh, 6);
      need_refresh = !r.first;
      std::fprintf(stderr, "mgopt fine_finish %d acc %d rms %.6f phi_m %.6g lam %.4g rel %.3e t %.1fs\n",
                   fstep, r.first ? 1 : 0, rms_f, phi_m_f, lambda, r.second, elapsed());
      std::fflush(stderr);
      if (r.first && is_noise_floor_plateau(prev_rms_f, rms_f, lambda, lambda_init, phi_d_f, phi_m_f, fine_plat)) {
        hit_noise_floor = true;
        break;
      }
      if (!r.first && lambda <= lambda_min) {
        hit_lambda_min = true;
        break;
      }
      if (rms_f > rms_target && (!r.first || r.second < 0.05 || lambda * phi_m_f > phi_d_f) && lambda > lambda_min) {
        const bool damp_plat = env_flag_enabled("PSMT2D_DAMP_PLATEAU_COOL");
        double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
        if (damp_plat && fine_plat > 0) ratio = 0.5;
        lambda = std::max(lambda_min, lambda * ratio);
      }
    }
  }

  // Solves one tau_H-corrected coarse subproblem for the MG/Opt V-cycle and returns
  // whether the coarse surrogate already converged locally.
  bool solve_mgopt_coarse_subproblem(const Vector& m_c0, const Vector& r_H) {
    const size_t ne_c = coarse_e.full_idx.size();
    m_c = m_c0;
    bool coarse_converged = false;
    HP3DataSession coarse_session(coarse_mesh, data, freqs, req_c);

    double pd_c = 0.0, pm_c = 0.0;
    Vector raw_gc, res_c, irls_w_c;
    std::vector<Prediction> pred_c;
    Vector full_c = build_full_log10(coarse_mesh, coarse_e.full_idx, m_c);
    if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) {
      throw std::runtime_error("coarse HP3 evaluate failed: " + error);
    }

    // First-order Nash MG/Opt gradient correction: tau_H = P^T g_h - g_H(m_c0).
    Vector g_dc(ne_c), hm_c, g_c0(ne_c), tau_H(ne_c);
    for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
    ModelHessian H_c_cur;
    eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
    const bool zero_tau = env_flag_enabled("PSMT2D_MGOPT_ZERO_TAU");
    for (size_t i = 0; i < ne_c; ++i) {
      g_c0[i] = g_dc[i] + lambda * hm_c[i];
      tau_H[i] = zero_tau ? 0.0 : (r_H[i] - g_c0[i]);
    }
    double psi_c = pd_c + lambda * pm_c;

    for (int cstep = 1; cstep <= 5; ++cstep) {
      ++global_step;
      const Vector freq_energy_c = compute_freq_energy(res_c, irls_w_c);
      const std::vector<int> weights = use_selected_jvp
                                           ? importance_frequency_weights(freq_energy_c, global_step)
                                           : std::vector<int>{};
      Vector g_psi(ne_c);
      for (size_t i = 0; i < ne_c; ++i) g_psi[i] = g_dc[i] + lambda * hm_c[i] + tau_H[i];

      const ModelHessian& H_c_use = nonquad_model ? H_c_cur : H_c;
      const double gd2 = dot(g_dc, g_dc);
      const double hmax_c = nonquad_model ? diag_max_of(H_c_use) : coarse_e.hmax;
      const double gamma = std::max(1.0e-6 * lambda * hmax_c,
                                    gd2 / std::max(1.0, 2.0 * pd_c * static_cast<double>(ne_c)));
      FactoredModelPreconditioner prec_c(H_c_use, lambda, Vector(ne_c, gamma));
      const Vector dm_c = solve_gncg(H_c_use, prec_c, lambda, m_c, g_psi, log_min, log_max,
                                     full_c, coarse_e.full_idx, freq_index, weights, irls_w_c,
                                     coarse_session, 5, 0.1, error);
      const double slope = dot(g_psi, dm_c);
      if (!(slope < 0.0) || !std::isfinite(slope)) {
        coarse_converged = true;
        break;
      }

      double alpha = 1.0, max_dm = 0.0;
      for (size_t i = 0; i < ne_c; ++i) max_dm = std::max(max_dm, std::abs(dm_c[i]));
      if (max_dm > 1.0) alpha = 1.0 / max_dm;

      bool acc = false;
      Vector mc_tr(ne_c), fc_tr, rg_tr, rs_tr, iw_tr;
      std::vector<Prediction> pr_tr;
      double pd_tr = 0.0, pm_tr = 0.0, psi_tr = 0.0;
      for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
        double lin_tau = 0.0, act_slope = 0.0;
        for (size_t i = 0; i < ne_c; ++i) {
          mc_tr[i] = std::max(log_min, std::min(log_max, m_c[i] + alpha * dm_c[i]));
          lin_tau += tau_H[i] * (mc_tr[i] - m_c0[i]);
          act_slope += g_psi[i] * (mc_tr[i] - m_c[i]);
        }
        fc_tr = build_full_log10(coarse_mesh, coarse_e.full_idx, mc_tr);
        if (eval_session_data(coarse_session, fc_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
          alpha *= 0.5;
          continue;
        }
        pm_tr = eval_model_energy(ps_c, H_c, mc_tr, coarse_e.prior);
        psi_tr = pd_tr + lambda * pm_tr + lin_tau;
        if (act_slope < 0.0 && psi_tr <= psi_c + 1e-4 * act_slope) {
          acc = true;
          break;
        }
        alpha *= 0.5;
      }
      if (!acc) {
        coarse_converged = true;
        break;
      }
      const double rel_c = (psi_c - psi_tr) / std::max(1.0, std::abs(psi_c));
      m_c = std::move(mc_tr);
      full_c = std::move(fc_tr);
      pd_c = pd_tr;
      pm_c = pm_tr;
      psi_c = psi_tr;
      res_c = std::move(rs_tr);
      irls_w_c = std::move(iw_tr);
      if (rel_c < 0.05) {
        coarse_converged = true;
        break;
      }
      if (cstep == 5) break;
      if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) break;
      for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
      eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
    }

    accumulate_coarse_counts(coarse_session);
    return coarse_converged;
  }

  // Phase 2: Fine-grid verification, optional two-grid MG/Opt V-cycles, and fine GNCG finish.
  bool run_phase2_fine_verify_and_vcycles() {
    const size_t ne_f = fine_e.full_idx.size();
    const size_t ne_c = coarse_e.full_idx.size();
    bool fine_session_ready = false;

    // 2a) Verify the prolonged FMG model on the fine mesh (or initialize directly on the fine
    //     mesh when PSMT2D_SKIP_COARSE=1 for ablation). Reuse the factored fine session directly
    //     for GNCG finish when rms < 2x target or when V-cycles are disabled.
    {
      HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
      std::string sel_err;
      if (skip_coarse_fmg) {
        use_selected_jvp = !force_full_freq && fine_session.supports_selected_jvp(sel_err);
      }
      Vector raw_g, res;
      Vector full_f = build_full_log10(fine_mesh, fine_e.full_idx, m_f);
      if (skip_coarse_fmg) {
        if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) {
          return false;
        }
        for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_g[static_cast<size_t>(fine_e.full_idx[i])];
        rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
        double total_bg_shift = 0.0;
        for (int bg_it = 1; bg_it <= 3 && rms_f > rms_target; ++bg_it) {
          double g1 = 0.0;
          for (size_t i = 0; i < ne_f; ++i) g1 += g_d_f[i];
          Vector ones_full(full_f.size(), 0.0), j1;
          for (size_t i = 0; i < ne_f; ++i) ones_full[static_cast<size_t>(fine_e.full_idx[i])] = 1.0;
          if (fine_session.jvp(full_f, ones_full, j1, error) != 0) break;
          double h1 = 0.0;
          for (size_t i = 0; i < j1.size(); ++i) {
            const double w = (i < irls_w_f.size()) ? irls_w_f[i] : 1.0;
            h1 += 2.0 * w * j1[i] * j1[i];
          }
          if (!(h1 > 1e-12) || !std::isfinite(h1)) break;
          const double dc = std::max(-1.5, std::min(1.5, -g1 / h1));
          if (std::abs(dc) < 0.03) break;
          double alpha = 1.0;
          bool bg_acc = false;
          Vector mf_tr(ne_f), ff_tr, rg_tr, rs_tr, iw_tr;
          std::vector<Prediction> pr_tr;
          double pd_tr = 0.0;
          for (int bt = 0; bt < 5 && alpha > 1e-3; ++bt) {
            for (size_t i = 0; i < ne_f; ++i) mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * dc));
            ff_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
            if (eval_session_data(fine_session, ff_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
              alpha *= 0.5;
              continue;
            }
            if (pd_tr < phi_d_f * (1.0 - 1e-4)) {
              bg_acc = true;
              total_bg_shift += alpha * dc;
              m_f = std::move(mf_tr);
              full_f = std::move(ff_tr);
              phi_d_f = pd_tr;
              res = std::move(rs_tr);
              irls_w_f = std::move(iw_tr);
              accepted_pred = std::move(pr_tr);
              rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
              break;
            }
            alpha *= 0.5;
          }
          std::fprintf(stderr, "fine_only_bg_align %d acc %d dc %+.4f rms_f %.6f t %.1fs\n",
                       bg_it, bg_acc ? 1 : 0, alpha * dc, rms_f, elapsed());
          std::fflush(stderr);
          if (!bg_acc) {
            eval_session_data(fine_session, full_f, false, phi_d_f, raw_g, res, irls_w_f, accepted_pred);
            break;
          }
          if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) break;
          for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_g[static_cast<size_t>(fine_e.full_idx[i])];
          if (rms_f <= rms_target) break;
        }
        if (control.reference.empty() && std::abs(total_bg_shift) > 0.0) {
          for (double& v : fine_e.prior) v = std::max(log_min, std::min(log_max, v + total_bg_shift));
        }
        Vector hmf_init;
        ModelHessian H_f_cur;
        eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, hmf_init, H_f_cur, nonquad_model);
        const double lam_fallback = phi_d_f / ps_f.unit_shift_energy();
        const ModelHessian& H_f_init = nonquad_model ? H_f_cur : H_f;
        if (control.lambda_auto) {
          const double gd_norm = std::sqrt(dot(g_d_f, g_d_f));
          double ut_hd_u = 0.0;
          if (gd_norm > 1e-24) {
            Vector u_full(full_f.size(), 0.0), ju_dir;
            for (size_t i = 0; i < ne_f; ++i) u_full[static_cast<size_t>(fine_e.full_idx[i])] = g_d_f[i] / gd_norm;
            if (fine_session.jvp(full_f, u_full, ju_dir, error) == 0) {
              for (size_t i = 0; i < ju_dir.size(); ++i) {
                const double w = (i < irls_w_f.size()) ? irls_w_f[i] : 1.0;
                ut_hd_u += 2.0 * w * ju_dir[i] * ju_dir[i];
              }
            }
          }
          Vector q(ne_f), hq;
          for (size_t i = 0; i < ne_f; ++i) q[i] = (i & 1u) ? -1.0 : 1.0;
          double qn = std::sqrt(dot(q, q));
          for (double& v : q) v /= std::max(1e-24, qn);
          double lam_max_hm = 0.0;
          for (int pit = 0; pit < 6; ++pit) {
            hessian_times(H_f_init, q, hq);
            lam_max_hm = dot(q, hq);
            qn = std::sqrt(dot(hq, hq));
            if (!(qn > 1e-24)) break;
            for (size_t i = 0; i < ne_f; ++i) q[i] = hq[i] / qn;
          }
          lambda = rayleigh_gn_lambda0(ut_hd_u, lam_max_hm, lam_fallback);
        } else {
          lambda = control.lambda0;
        }
        if (!(lambda > 0.0) || !std::isfinite(lambda)) lambda = lam_fallback;
        lambda_init = lambda;
        freq_energy_f = compute_freq_energy(res, irls_w_f);
        log_rows.push_back(MgoptLogRow{0, rms_f, lambda, phi_d_f, phi_m_f, 0.0});
        std::fprintf(stderr, "fine_only_init rms %.6f phi_d %.6g phi_m %.6g lambda %.6g t %.1fs\n",
                     rms_f, phi_d_f, phi_m_f, lambda, elapsed());
        std::fflush(stderr);
        use_coarse_mg = false;
        fine_session_ready = true;
        if (rms_f > rms_target && !hit_noise_floor) {
          run_fine_finish_loop(fine_session, false);
        }
      } else {
        if (eval_session_data(fine_session, full_f, false, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) {
          return false;
        }
        phi_m_f = eval_model_energy(ps_f, H_f, m_f, fine_e.prior);
        rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
        log_rows.push_back(MgoptLogRow{0, rms_f, lambda, phi_d_f, phi_m_f, 0.0});
        std::fprintf(stderr, "fmg_fine_check rms %.6f phi_d %.6g phi_m %.6g lambda %.6g t %.1fs\n",
                     rms_f, phi_d_f, phi_m_f, lambda, elapsed());
        std::fflush(stderr);

        if (rms_f > rms_target && !hit_noise_floor) {
          if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) {
            return false;
          }
          for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_g[static_cast<size_t>(fine_e.full_idx[i])];
          freq_energy_f = compute_freq_energy(res, irls_w_f);
          if (rms_f < 2.0 * rms_target || skip_vcycle) {
            if (skip_vcycle && env_flag_enabled("PSMT2D_SKIP_VCYCLE_RESCALE_LAM")) {
              Vector qf(ne_f), hqf;
              for (size_t i = 0; i < ne_f; ++i) qf[i] = (i & 1u) ? -1.0 : 1.0;
              double qnf = std::sqrt(dot(qf, qf));
              for (double& v : qf) v /= std::max(1e-24, qnf);
              double lam_max_hf = 0.0;
              for (int pit = 0; pit < 6; ++pit) {
                hessian_times(H_f, qf, hqf);
                lam_max_hf = dot(qf, hqf);
                qnf = std::sqrt(dot(hqf, hqf));
                if (!(qnf > 1e-24)) break;
                for (size_t i = 0; i < ne_f; ++i) qf[i] = hqf[i] / qnf;
              }
              const double gd2_f = dot(g_d_f, g_d_f);
              const double gfn = std::sqrt(gd2_f);
              double ut_hd_uf = 0.0;
              if (gfn > 1e-24) {
                Vector full_u(fine_mesh.y.size(), 0.0);
                for (size_t i = 0; i < ne_f; ++i) full_u[static_cast<size_t>(fine_e.full_idx[i])] = g_d_f[i] / gfn;
                Vector ju_f;
                if (fine_session.jvp(full_f, full_u, ju_f, error) == 0 && ju_f.size() == data.size()) {
                  for (size_t i = 0; i < ju_f.size(); ++i) {
                    const double w = (i < irls_w_f.size()) ? irls_w_f[i] : 1.0;
                    ut_hd_uf += 2.0 * w * ju_f[i] * ju_f[i];
                  }
                }
              }
              const double lam_recal = rayleigh_gn_lambda0(ut_hd_uf, lam_max_hf,
                  std::max(lambda_min, phi_d_f / std::max(1.0e-12, ps_f.unit_shift_energy())));
              if (lam_recal > lambda) {
                lambda = lam_recal;
                lambda_init = std::max(lambda_init, lambda);
              }
            }
            use_coarse_mg = false;
            fine_session_ready = true;
            run_fine_finish_loop(fine_session, false);
          }
        }
      }
      accumulate_fine_counts(fine_session);
    }

    // 2b) Two-grid MG/Opt V-cycles with exact first-order tau_H correction when rms >= 2 * target.
    int mgopt_low_gain_steps = 0;
    for (int cycle = 1; cycle <= max_outer && rms_f > rms_target && use_coarse_mg && !hit_noise_floor; ++cycle) {
      Vector hm_f, g_f(ne_f);
      ModelHessian H_f_unused;
      eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, hm_f, H_f_unused, false);
      for (size_t i = 0; i < ne_f; ++i) g_f[i] = g_d_f[i] + lambda * hm_f[i];

      Vector m_c0 = prolong_linear_ps(pull_f2c, coarse_e.remap, ne_c, m_f);
      for (double& v : m_c0) v = std::max(log_min, std::min(log_max, v));
      const Vector r_H = restrict_linear_ps_transpose(pull_c2f, fine_e.full_idx, fine_mesh.y.size(), g_f);

      const bool coarse_converged = solve_mgopt_coarse_subproblem(m_c0, r_H);

      Vector e_c(ne_c);
      for (size_t i = 0; i < ne_c; ++i) e_c[i] = m_c[i] - m_c0[i];
      const Vector d_f = prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, e_c);
      const double fine_slope = dot(g_f, d_f);
      const double phi_f_old = phi_d_f + lambda * phi_m_f;
      bool coarse_accepted = false;
      double rel_f = 0.0, max_dlog = 0.0;

      {
        HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
        if (fine_slope < 0.0 && std::isfinite(fine_slope)) {
          double alpha = 1.0, max_df = 0.0;
          for (size_t i = 0; i < ne_f; ++i) max_df = std::max(max_df, std::abs(d_f[i]));
          if (max_df > 1.0) alpha = 1.0 / max_df;
          Vector mf_tr(ne_f), raw_gf, res_f, iw_tr;
          std::vector<Prediction> pred_f;
          double pd_tr = 0.0, pm_tr = 0.0;
          for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
            double act_slope = 0.0;
            for (size_t i = 0; i < ne_f; ++i) {
              mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * d_f[i]));
              act_slope += g_f[i] * (mf_tr[i] - m_f[i]);
            }
            const Vector full_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
            if (eval_session_data(fine_session, full_tr, false, pd_tr, raw_gf, res_f, iw_tr, pred_f) != 0) {
              alpha *= 0.5;
              continue;
            }
            pm_tr = eval_model_energy(ps_f, H_f, mf_tr, fine_e.prior);
            if (act_slope < 0.0 && pd_tr + lambda * pm_tr <= phi_f_old + 1e-4 * act_slope) {
              coarse_accepted = true;
              rel_f = (phi_f_old - (pd_tr + lambda * pm_tr)) / std::max(1.0, phi_f_old);
              for (size_t i = 0; i < ne_f; ++i) max_dlog = std::max(max_dlog, std::abs(mf_tr[i] - m_f[i]));
              m_f = std::move(mf_tr);
              phi_d_f = pd_tr;
              phi_m_f = pm_tr;
              irls_w_f = std::move(iw_tr);
              rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
              accepted_pred = std::move(pred_f);
              log_rows.push_back(MgoptLogRow{static_cast<int>(log_rows.size()), rms_f, lambda, phi_d_f, phi_m_f, max_dlog});
              if (rms_f > rms_target) {
                if (eval_session_data(fine_session, full_tr, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) != 0) {
                  throw std::runtime_error("fine adjoint after coarse correction failed: " + error);
                }
                for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
                freq_energy_f = compute_freq_energy(res_f, irls_w_f);
              }
              break;
            }
            alpha *= 0.5;
          }
        }

        std::fprintf(stderr, "mgopt vcycle %d acc %d rms %.6f phi_m %.6g lam %.4g rel %.3e f_fwd %zu c_fwd %zu t %.1fs\n",
                     cycle, coarse_accepted ? 1 : 0, rms_f, phi_m_f, lambda, rel_f,
                     fine_fwd + fine_session.full_forward_calls(), coarse_fwd, elapsed());
        std::fflush(stderr);

        if (rms_f > rms_target) {
          const bool reg_dom = (lambda * phi_m_f > 0.5 * phi_d_f);
          if (should_handoff_mgopt_to_fine(coarse_accepted, rel_f, rms_f, rms_target, reg_dom, &mgopt_low_gain_steps)) {
            use_coarse_mg = false;
            if (coarse_accepted && (lambda * phi_m_f > phi_d_f) && lambda > lambda_min) {
              const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
              lambda = std::max(lambda_min, lambda * ratio);
            }
            const std::pair<bool, double> sm = run_fine_step(fine_session, !coarse_accepted, 6);
            std::fprintf(stderr, "mgopt handoff_to_fine acc %d rms %.6f phi_m %.6g lam %.4g rel %.3e t %.1fs\n",
                         sm.first ? 1 : 0, rms_f, phi_m_f, lambda, sm.second, elapsed());
            fine_session_ready = true;
            if (rms_f > rms_target && !hit_noise_floor) {
              run_fine_finish_loop(fine_session, !sm.first);
            }
          } else if (coarse_converged && (lambda * phi_m_f > phi_d_f) && lambda > lambda_min) {
            const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
            lambda = std::max(lambda_min, lambda * ratio);
          } else if (rel_f < 0.08) {
            if ((lambda * phi_m_f > 0.5 * phi_d_f) && lambda > lambda_min) {
              const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
              lambda = std::max(lambda_min, lambda * ratio);
            } else {
              const std::pair<bool, double> sm = run_fine_step(fine_session, false, 4);
              if (rms_f > rms_target && (!sm.first || sm.second < 0.05) && lambda > lambda_min) {
                const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
                lambda = std::max(lambda_min, lambda * ratio);
              }
            }
          }
        }
        accumulate_fine_counts(fine_session);
      }
    }

    // 2c) Fine-grid GNCG finish after V-cycle handoff.
    if (rms_f > rms_target && !use_coarse_mg && !fine_session_ready && !hit_noise_floor) {
      HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
      run_fine_finish_loop(fine_session, true);
      accumulate_fine_counts(fine_session);
    }
    return true;
  }

  // Phase 3: Feasible minimum-structure KKT polishing (min Phi_m s.t. Phi_d <= target_phi_d).
  void run_phase3_min_structure_polish() {
    if (!(rms_f <= rms_target && control.minimum_structure_finish)) return;
    const size_t ne_f = fine_e.full_idx.size();
    HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
    Vector full_f = build_full_log10(fine_mesh, fine_e.full_idx, m_f);
    Vector raw_gf, res_f;
    std::vector<Prediction> pred_f;
    if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) == 0) {
      for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
      freq_energy_f = compute_freq_energy(res_f, irls_w_f);
      for (int pstep = 1; pstep <= 3; ++pstep) {
        Vector gm_f;
        ModelHessian H_f_cur;
        eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, gm_f, H_f_cur, true);
        const ModelHessian& H_f_use = nonquad_model ? H_f_cur : H_f;
        const double hmax_f = nonquad_model ? diag_max_of(H_f_use) : fine_e.hmax;
        FactoredModelPreconditioner prec_hm(H_f_use, 1.0, Vector(ne_f, 1e-8 * hmax_f));
        Vector hinv_gd;
        prec_hm.solve(g_d_f, hinv_gd);
        const double lam_pol = kkt_polish_lambda(gm_f, g_d_f, hinv_gd, lambda);

        Vector gf_pol(ne_f);
        for (size_t i = 0; i < ne_f; ++i) gf_pol[i] = g_d_f[i] + lam_pol * gm_f[i];
        ++global_step;
        const std::vector<int> weights = use_selected_jvp
                                             ? importance_frequency_weights(freq_energy_f, global_step)
                                             : std::vector<int>{};
        const double gd2 = dot(g_d_f, g_d_f);
        const double gamma = std::max(1.0e-6 * lam_pol * hmax_f,
                                      gd2 / std::max(1.0, 2.0 * phi_d_f * static_cast<double>(ne_f)));
        FactoredModelPreconditioner prec_pol(H_f_use, lam_pol, Vector(ne_f, gamma));
        const Vector pol_dir = solve_gncg(H_f_use, prec_pol, lam_pol, m_f, gf_pol, log_min, log_max,
                                          full_f, fine_e.full_idx, freq_index, weights, irls_w_f,
                                          fine_session, 6, 0.1, error);

        bool pol_acc = false;
        double rel_pm = 0.0, max_dlog = 0.0;
        const double pol_slope = dot(gf_pol, pol_dir);
        if (pol_slope < 0.0 && std::isfinite(pol_slope)) {
          double alpha = 1.0, max_s = 0.0;
          for (size_t i = 0; i < ne_f; ++i) max_s = std::max(max_s, std::abs(pol_dir[i]));
          if (max_s > 1.0) alpha = 1.0 / max_s;
          Vector mf_tr(ne_f), iw_tr;
          double pd_tr = 0.0, pm_tr = 0.0;
          for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
            for (size_t i = 0; i < ne_f; ++i) {
              mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * pol_dir[i]));
            }
            const Vector full_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
            if (eval_session_data(fine_session, full_tr, false, pd_tr, raw_gf, res_f, iw_tr, pred_f) != 0) {
              alpha *= 0.5;
              continue;
            }
            pm_tr = eval_model_energy(ps_f, H_f, mf_tr, fine_e.prior);
            if (pd_tr <= target_phi_d && pm_tr < phi_m_f) {
              pol_acc = true;
              rel_pm = (phi_m_f - pm_tr) / std::max(1e-12, phi_m_f);
              for (size_t i = 0; i < ne_f; ++i) max_dlog = std::max(max_dlog, std::abs(mf_tr[i] - m_f[i]));
              m_f = std::move(mf_tr);
              full_f = full_tr;
              phi_d_f = pd_tr;
              phi_m_f = pm_tr;
              irls_w_f = std::move(iw_tr);
              lambda = lam_pol;
              rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
              accepted_pred = std::move(pred_f);
              log_rows.push_back(MgoptLogRow{static_cast<int>(log_rows.size()), rms_f, lambda, phi_d_f, phi_m_f, max_dlog});
              break;
            }
            alpha *= 0.5;
          }
        }
        std::fprintf(stderr, "mgopt min_struct %d acc %d rms %.6f phi_m %.6g lam %.4g rel_pm %.3e t %.1fs\n",
                     pstep, pol_acc ? 1 : 0, rms_f, phi_m_f, lambda, rel_pm, elapsed());
        std::fflush(stderr);
        if (!pol_acc || rel_pm < 0.02 || pstep == 3) break;
        if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) != 0) break;
        for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
        freq_energy_f = compute_freq_energy(res_f, irls_w_f);
      }
    }
    accumulate_fine_counts(fine_session);
  }
};

}  // namespace

int invert_nested_mgopt(const Control& control, const std::string& lib_path, InvertStatus& status) {
  status = InvertStatus();
  if (lib_path.empty()) {
    fail_status(status, 2, "Missing forward library path (INV2D_MT2D_LIB)");
    return 2;
  }

  std::string error;
  ForwardMesh fine_mesh, coarse_mesh;
  if (!read_mesh(control.mesh_path, fine_mesh, error) ||
      !read_mesh(control.coarse_mesh, coarse_mesh, error)) {
    fail_status(status, 1, error.empty() ? "Failed to read input mesh" : error);
    return 1;
  }
  const std::vector<Datum> data = read_modem_list(control.data_path, error);
  if (!error.empty()) {
    fail_status(status, 1, error);
    return 1;
  }

  std::vector<std::pair<double, double>> stations;
  for (int id : fine_mesh.station) {
    if (id < 0 || id >= static_cast<int>(fine_mesh.y.size())) {
      fail_status(status, 1, "Invalid station node index in fine mesh");
      return 1;
    }
    stations.emplace_back(fine_mesh.y[static_cast<size_t>(id)], fine_mesh.z[static_cast<size_t>(id)]);
  }
  std::sort(stations.begin(), stations.end());
  Vector station_x;
  station_x.reserve(stations.size());
  for (const auto& p : stations) station_x.push_back(p.first);
  const SurveyStatus survey = check_survey(data, station_x);
  if (!survey.ok) {
    fail_status(status, 1, survey.reason);
    return 1;
  }

  if (!ensure_dir(control.output_dir) ||
      !ensure_dir(control.output_dir + "/work_fine") ||
      !ensure_dir(control.output_dir + "/work_coarse")) {
    fail_status(status, 2, "Failed to create output directories");
    return 2;
  }

  EarthMeshData fine_e = extract_earth(fine_mesh);
  EarthMeshData coarse_e = extract_earth(coarse_mesh);
  const size_t ne_f = fine_e.full_idx.size();
  const size_t ne_c = coarse_e.full_idx.size();
  if (ne_f < 3 || ne_c < 3) {
    fail_status(status, 2, "Mesh contains fewer than 3 earth vertices");
    return 2;
  }

  Log10Pull pull_c2f, pull_f2c;
  if (!prepare_log10_pull(coarse_mesh, fine_mesh, pull_c2f, error) ||
      !prepare_log10_pull(fine_mesh, coarse_mesh, pull_f2c, error)) {
    fail_status(status, 2, error.empty() ? "Failed to initialize Powell-Sabin grid transfer" : error);
    return 2;
  }

  // Startup adjoint self-test: verify <P u, v> == <u, P^T v> to machine precision.
  double transpose_rel = 0.0;
  {
    Vector u(ne_c), v(ne_f);
    for (size_t i = 0; i < ne_c; ++i) u[i] = std::sin(0.37 * static_cast<double>(i + 1));
    for (size_t i = 0; i < ne_f; ++i) v[i] = std::cos(0.19 * static_cast<double>(i + 1));
    const double lhs = dot(prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, u), v);
    const double rhs = dot(u, restrict_linear_ps_transpose(pull_c2f, fine_e.full_idx, fine_mesh.y.size(), v));
    transpose_rel = std::abs(lhs - rhs) / std::max(1.0, std::abs(lhs));
    if (transpose_rel > 1e-11) {
      fail_status(status, 2, "MG/Opt prolongation adjointness check failed");
      return 2;
    }
  }

  const Vector fine_init = fine_e.prior;
  const Vector coarse_init = coarse_e.prior;
  if (!control.reference.empty()) {
    ForwardMesh ref_mesh;
    if (!read_mesh(control.reference, ref_mesh, error)) {
      fail_status(status, 2, error.empty() ? "Failed to load reference mesh" : error);
      return 2;
    }
    if (ref_mesh.y.size() != fine_mesh.y.size() || ref_mesh.rho.size() != fine_mesh.rho.size()) {
      fail_status(status, 2, "Reference mesh vertex count does not match fine mesh");
      return 2;
    }
    const double lo_log = std::log10(control.rho_min), hi_log = std::log10(control.rho_max);
    for (size_t i = 0; i < ne_f; ++i) {
      const double rv = ref_mesh.rho[static_cast<size_t>(fine_e.full_idx[i])];
      if (!(rv > 0.0) || !std::isfinite(rv)) {
        fail_status(status, 2, "Reference mesh contains non-positive or non-finite resistivity");
        return 2;
      }
      fine_e.prior[i] = std::max(lo_log, std::min(hi_log, std::log10(rv)));
    }
    coarse_e.prior = prolong_linear_ps(pull_f2c, coarse_e.remap, ne_c, fine_e.prior);
    for (double& v : coarse_e.prior) v = std::max(lo_log, std::min(hi_log, v));
  }

  PSSurveyDomain ps_survey_domain;
  const PSSurveyDomain* ps_domain_ptr = nullptr;
  if (control.regularization_domain == "survey") {
    ps_survey_domain.survey_x.reserve(stations.size());
    ps_survey_domain.survey_z.reserve(stations.size());
    for (const auto& p : stations) {
      ps_survey_domain.survey_x.push_back(p.first);
      ps_survey_domain.survey_z.push_back(p.second);
    }
    ps_domain_ptr = &ps_survey_domain;
  }
  PSRegularization ps_f(fine_e.earth, survey.length_m, control.weight_y, control.weight_z, 0.0, ps_domain_ptr);
  PSRegularization ps_c(coarse_e.earth, survey.length_m, control.weight_y, control.weight_z, 0.0, ps_domain_ptr);
  ModelHessian H_f, H_c;
  ps_f.smooth_hessian(H_f);
  ps_c.smooth_hessian(H_c);
  fine_e.hmax = diag_max_of(H_f);
  coarse_e.hmax = diag_max_of(H_c);

  const std::vector<double> freqs = frequencies_of(data);
  std::vector<size_t> freq_index;
  freq_index.reserve(data.size());
  for (const auto& d : data) {
    const auto it = std::lower_bound(freqs.begin(), freqs.end(), d.freq_hz);
    freq_index.push_back(static_cast<size_t>(it - freqs.begin()));
  }

  ForwardRequest req_f, req_c;
  req_f.lib_path = lib_path;
  req_f.forward_discretization = "hp3";
  req_f.side_sigma = control.side_sigma;
  req_f.work_dir = control.output_dir + "/work_fine";
  req_c.lib_path = lib_path;
  req_c.forward_discretization = "hp3";
  req_c.side_sigma = control.side_sigma;
  req_c.work_dir = control.output_dir + "/work_coarse";
  req_c.element_orders = build_coarse_station_p4_orders(coarse_mesh);

  const PSGradientPenalty penalty =
      control.model == "soft_l1" ? PSGradientPenalty::SoftL1Majorizer
      : (control.model == "ps_support" ? PSGradientPenalty::Support : PSGradientPenalty::Squared);
  const double rms_target = control.rms_target > 0.0 ? control.rms_target : 1.0;

  MgoptDriver driver{
      control, fine_mesh, coarse_mesh, data, freqs, freq_index,
      fine_e, coarse_e, pull_c2f, pull_f2c, ps_f, ps_c, H_f, H_c, req_f, req_c,
      penalty,
      penalty != PSGradientPenalty::Squared,
      std::log10(control.rho_min),
      std::log10(control.rho_max),
      rms_target,
      static_cast<double>(data.size()) * rms_target * rms_target,
      control.lambda_min_explicit ? control.lambda_min : 1.0e-5,
      control.huber_delta,
      control.max_iter_explicit ? control.max_iter : 20,
      transpose_rel,
      /*m_c=*/coarse_init,
      /*m_f=*/fine_init,
      /*phi_d_f=*/0.0,
      /*phi_m_f=*/0.0,
      /*rms_f=*/0.0,
      /*lambda=*/control.lambda0,
      /*lambda_init=*/control.lambda0,
      /*g_d_f=*/Vector(ne_f, 0.0),
      /*irls_w_f=*/{},
      /*freq_energy_f=*/Vector(freqs.size(), 1.0),
      /*accepted_pred=*/{},
      /*log_rows=*/{},
      /*use_selected_jvp=*/true,
      /*use_coarse_mg=*/true,
      /*hit_noise_floor=*/false,
      /*hit_lambda_min=*/false,
      /*skip_coarse_fmg=*/env_flag_enabled("PSMT2D_SKIP_COARSE"),
      /*skip_vcycle=*/env_flag_enabled("PSMT2D_SKIP_VCYCLE"),
      /*force_full_freq=*/env_flag_enabled("PSMT2D_FULL_FREQ"),
      /*global_step=*/0,
      0, 0, 0, 0, 0, 0,
      std::chrono::steady_clock::now(),
      /*error=*/{}
  };

  try {
    if (!driver.run_phase1_coarse_fmg()) {
      fail_status(status, 2, driver.error.empty() ? "Coarse FMG forward evaluation failed" : driver.error);
      return 2;
    }
    if (!driver.run_phase2_fine_verify_and_vcycles()) {
      fail_status(status, 2, driver.error.empty() ? "Fine-grid verification failed" : driver.error);
      return 2;
    }
    driver.run_phase3_min_structure_polish();

    for (size_t i = 0; i < ne_f; ++i) {
      fine_mesh.rho[static_cast<size_t>(fine_e.full_idx[i])] = std::pow(10.0, driver.m_f[i]);
    }

    Vector pred_v(data.size(), 0.0);
    for (size_t i = 0; i < data.size(); ++i) {
      const Prediction* p = match_prediction(driver.accepted_pred, data[i].x_m, data[i].freq_hz);
      if (!p || !internal_value(*p, data[i].q, pred_v[i])) {
        fail_status(status, 2, "Predicted responses do not match observation table");
        return 2;
      }
    }

    const bool converged = (driver.rms_f <= driver.rms_target) || driver.hit_noise_floor;
    const std::string stop_reason =
        (driver.rms_f <= driver.rms_target) ? "target_rms_reached"
        : (driver.hit_noise_floor ? "noise_floor_plateau"
                                  : (driver.hit_lambda_min ? "lambda_min_reached" : "max_iterations_reached"));

    if (!write_mesh(control.output_dir + "/model.mesh", fine_mesh, error) ||
        !write_predicted_list(control.data_path, driver.accepted_pred, control.output_dir + "/predicted.dat", error) ||
        !write_rms_file(control.output_dir + "/rms.txt", data, pred_v, error) ||
        !write_iteration_file(control.output_dir + "/iteration.txt", driver.log_rows, stop_reason, error)) {
      fail_status(status, 2, error.empty() ? "Failed to write inversion outputs" : error);
      return 2;
    }

    MgoptStateSummary summary;
    summary.converged = converged;
    summary.final_rms = driver.rms_f;
    summary.final_phi_d = driver.phi_d_f;
    summary.final_phi_m = driver.phi_m_f;
    summary.lambda_final = driver.lambda;
    summary.transpose_rel = transpose_rel;
    summary.fine_fwd = driver.fine_fwd;
    summary.fine_adj = driver.fine_adj;
    summary.fine_jvp = driver.fine_jvp;
    summary.coarse_fwd = driver.coarse_fwd;
    summary.coarse_adj = driver.coarse_adj;
    summary.coarse_jvp = driver.coarse_jvp;
    summary.handed_off_to_fine = !driver.use_coarse_mg;
    summary.wall_s = driver.elapsed();
    write_state_json(control.output_dir + "/mgopt_state.json", summary);

    status.code = 0;
    status.rms = rms(data, pred_v);
    status.iterations = static_cast<int>(driver.log_rows.size() > 0 ? driver.log_rows.size() - 1 : 0);
    status.stop = stop_reason;
    status.message = stop_reason;
    return 0;
  } catch (const std::exception& ex) {
    fail_status(status, 2, ex.what());
    return 2;
  }
}

}  // namespace inv2d
