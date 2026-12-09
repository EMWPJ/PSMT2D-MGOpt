// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/optimize.hpp"
#include "inv2d/bounds.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <utility>
namespace inv2d {
namespace {
double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
double inf_norm(const std::vector<double>& a) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i]));
  return m;
}
void axpy(std::vector<double>& y, double a, const std::vector<double>& x) {
  for (size_t i = 0; i < y.size(); ++i) y[i] += a * x[i];
}
struct Probe {
  std::vector<double> y;
  Eval ev;
  double slope = 0;
  double alpha = 0;
};
Probe at_step(const Objective& objective, const std::vector<double>& y0, const std::vector<double>& dir, double alpha,
              bool with_gradient) {
  Probe p;
  p.alpha = alpha;
  p.y = y0;
  axpy(p.y, alpha, dir);
  p.ev = objective(p.y, false, with_gradient);
  if (with_gradient) {
    if (p.ev.grad.size() != y0.size()) throw std::invalid_argument("size");
    p.slope = dot(p.ev.grad, dir);
  }
  return p;
}
bool armijo(double phi, double phi0, double g0, double alpha) {
  return phi <= phi0 + 1e-4 * alpha * g0;
}
double cubic_between(double a, double fa, double ga, double b, double fb, double gb) {
  const double db = b - a;
  const double d1 = ga + gb - 3.0 * (fb - fa) / db;
  const double disc = d1 * d1 - ga * gb;
  if (!(disc > 0.0) || !(std::abs(db) > 0.0)) return 0.5 * (a + b);
  const double d2 = std::sqrt(disc);
  const double denom = gb - ga + 2.0 * d2;
  double step = std::abs(denom) > 0.0 ? b - db * (gb + d2 - d1) / denom : 0.5 * (a + b);
  if ((step - a) * (b - step) <= 0.0) step = 0.5 * (a + b);
  const double margin = 0.05 * std::abs(db);
  const double lo = std::min(a, b) + margin;
  const double hi = std::max(a, b) - margin;
  if (lo < hi) step = std::min(hi, std::max(lo, step));
  return step;
}
Probe stay_here(const std::vector<double>& y0, const Eval& ev0) {
  Probe stay;
  stay.y = y0;
  stay.ev = ev0;
  stay.alpha = 0;
  return stay;
}
bool distinct_step(double a, double b) { return std::abs(a - b) > 1.0e-8 * (1.0 + std::max(a, b)); }
Probe with_slope(const Objective& objective, const std::vector<double>& y0, const std::vector<double>& dir, Probe p) {
  if (p.ev.grad.empty()) p = at_step(objective, y0, dir, p.alpha, true);
  p.slope = dot(p.ev.grad, dir);
  return p;
}
// Rodi & Mackie (2001) eq. (30): alpha <- alpha - (g.p)/(p^T H_tilde p); bisect on increase, cubic on sign change.
// Converged when |phi - phi_tilde| <= 0.003*phi; otherwise return best point and reset to steepest descent.
Probe rodi_search(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                  const std::vector<double>& dir, const Curvature& curvature) {
  const double phi0 = ev0.phi;
  const double g0 = dot(ev0.grad, dir);
  if (!(g0 < 0.0)) throw std::invalid_argument("direction");
  if (!curvature) throw std::invalid_argument("curvature");
  Probe cur;
  cur.y = y0;
  cur.ev = ev0;
  cur.alpha = 0;
  cur.slope = g0;
  Probe best = cur;
  double prev_phi = phi0;
  bool have_prev = false;
  bool converged = false;
  for (int k = 0; k < 8; ++k) {
    if (cur.ev.grad.size() != y0.size()) cur = with_slope(objective, y0, dir, cur);
    const double slope = dot(cur.ev.grad, dir);
    cur.slope = slope;
    const double curv = curvature(cur.y, dir);
    double next = 0;
    double predicted = 0;
    bool check_quadratic = false;
    if (have_prev && cur.ev.phi > prev_phi) {
      next = 0.5 * (cur.alpha + best.alpha);
    } else if (k > 0 && cur.slope * best.slope < 0.0) {
      next = cubic_between(best.alpha, best.ev.phi, best.slope, cur.alpha, cur.ev.phi, cur.slope);
    } else {
      if (!(curv > 0.0) || !std::isfinite(curv)) break;
      next = cur.alpha - slope / curv;
      const double da = next - cur.alpha;
      predicted = cur.ev.phi + da * slope + 0.5 * da * da * curv;
      check_quadratic = true;
    }
    if (!(next > 0.0) || !std::isfinite(next) || !distinct_step(next, cur.alpha)) break;
    const double best_phi = best.ev.phi;
    Probe trial = with_slope(objective, y0, dir, at_step(objective, y0, dir, next, true));
    if (best_phi > 0.0 && trial.ev.phi > 1.5 * best_phi) break;
    if (trial.ev.phi < best.ev.phi) best = trial;
    if (check_quadratic && std::abs(trial.ev.phi - predicted) <= 0.003 * std::abs(trial.ev.phi) + 1.0e-8) {
      converged = true;
      break;
    }
    prev_phi = cur.ev.phi;
    have_prev = true;
    cur = trial;
  }
  if (!(best.ev.phi < phi0)) return stay_here(y0, ev0);
  best.ev.restart = !converged;
  return best;
}
// ModEM cubic line search (NLCG.f90): accept quadratic minimizer satisfying Armijo (c = 1e-4).
// Bisect until descent if both endpoints exceed start; evaluate gradient only at accepted endpoint.
Probe modem_cubic(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                  const std::vector<double>& dir, double alpha0) {
  const double phi0 = ev0.phi;
  const double g0 = dot(ev0.grad, dir);
  if (!std::isfinite(g0) || !std::isfinite(alpha0) || !(alpha0 != 0.0)) throw std::invalid_argument("direction");
  const double c = 1.0e-4;
  auto accept = [&](Probe p) { return with_slope(objective, y0, dir, p); };
  auto lower = [](const Probe& p, const Probe& q) { return p.ev.phi < q.ev.phi ? p : q; };
  Probe first = at_step(objective, y0, dir, alpha0, false);
  const double a = (first.ev.phi - phi0 - g0 * alpha0) / (alpha0 * alpha0);
  Probe best = first;
  bool have_quad = false;
  double alpha = alpha0;
  if (a > 0.0 && std::isfinite(a)) {
    alpha = -g0 / (2.0 * a);
    if (std::isfinite(alpha) && alpha != 0.0 && distinct_step(alpha, alpha0)) {
      Probe quad = at_step(objective, y0, dir, alpha, false);
      have_quad = true;
      if (quad.ev.phi < best.ev.phi) best = quad;
      if (quad.ev.phi < phi0 + c * alpha * g0 && quad.ev.phi < phi0) return accept(lower(first, quad));
      if (quad.ev.phi < phi0) {
        double ai = alpha0, fi = first.ev.phi, aj = alpha, fj = quad.ev.phi;
        for (int it = 0; it < 20; ++it) {
          const double q1 = fi - phi0 - g0 * ai;
          const double q2 = fj - phi0 - g0 * aj;
          const double q3 = ai * ai * aj * aj * (aj - ai);
          if (!(std::abs(q3) > 0.0) || !std::isfinite(q3)) break;
          const double ac = (ai * ai * q2 - aj * aj * q1) / q3;
          const double bc = (aj * aj * aj * q1 - ai * ai * ai * q2) / q3;
          const double disc = bc * bc - 3.0 * ac * g0;
          if (!(disc >= 0.0) || !(std::abs(ac) > 0.0) || !std::isfinite(disc)) break;
          alpha = (-bc + std::sqrt(disc)) / (3.0 * ac);
          if (!std::isfinite(alpha) || !(alpha != 0.0)) break;
          Probe trial = at_step(objective, y0, dir, alpha, false);
          if (trial.ev.phi < best.ev.phi) best = trial;
          if (trial.ev.phi < phi0 + c * alpha * g0 && trial.ev.phi < phi0) return accept(lower(first, trial));
          if (std::abs(trial.ev.phi - fj) < 1.0e-8) break;
          ai = aj;
          fi = fj;
          aj = alpha;
          fj = trial.ev.phi;
        }
      }
    }
  }
  if (best.ev.phi < phi0) return accept(lower(first, best));
  double step = std::abs(have_quad ? std::min(std::abs(alpha0), std::abs(alpha)) : alpha0);
  for (int it = 0; it < 12 && !(best.ev.phi < phi0); ++it) {
    step *= 0.5;
    if (!(step > 0.0) || !std::isfinite(step)) break;
    Probe trial = at_step(objective, y0, dir, step, false);
    if (trial.ev.phi < best.ev.phi) best = trial;
  }
  if (!(best.ev.phi < phi0)) return stay_here(y0, ev0);
  return accept(best);
}
bool strong_curvature(double slope, double g0) { return std::abs(slope) <= 0.9 * std::abs(g0); }
// ModEM strong Wolfe L-BFGS line search (c1 = 1e-4, c2 = 0.9) with caller-supplied initial step.
Probe wolfe_search(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                   const std::vector<double>& dir, double alpha) {
  const double phi0 = ev0.phi;
  const double g0 = dot(ev0.grad, dir);
  if (!(g0 < 0.0)) throw std::invalid_argument("direction");
  if (!(alpha > 0.0) || !std::isfinite(alpha)) alpha = 1.0;
  double alo = 0, phi_lo = phi0, g_lo = g0;
  double ahi = 0, phi_hi = phi0, g_hi = g0;
  bool have_hi = false;
  const double k_max_step = 20.0;
  Probe best;
  best.ev.phi = phi0;
  best.y = y0;
  best.slope = g0;
  for (int it = 0; it < 20; ++it) {
    Probe trial = at_step(objective, y0, dir, alpha, true);
    if (trial.ev.phi < best.ev.phi) best = trial;
    if (!armijo(trial.ev.phi, phi0, g0, alpha) || (have_hi && trial.ev.phi >= phi_lo)) {
      ahi = alpha;
      phi_hi = trial.ev.phi;
      g_hi = trial.slope;
      have_hi = true;
    } else if (strong_curvature(trial.slope, g0)) {
      return trial;
    } else if (!(trial.slope < 0.0)) {
      ahi = alo;
      phi_hi = phi_lo;
      g_hi = g_lo;
      alo = alpha;
      phi_lo = trial.ev.phi;
      g_lo = trial.slope;
      have_hi = true;
    } else {
      alo = alpha;
      phi_lo = trial.ev.phi;
      g_lo = trial.slope;
    }
    if (!have_hi) {
      const double grown = std::min(k_max_step, 2.0 * alpha);
      if (!(grown > alpha)) break;
      alpha = grown;
      continue;
    }
    alpha = cubic_between(alo, phi_lo, g_lo, ahi, phi_hi, g_hi);
    if (alpha > k_max_step) alpha = k_max_step;
  }
  return best;
}
// Check Armijo along the actual projected displacement so active bounds do not block free components.
Probe projected_armijo(const Objective& objective, const std::vector<double>& model, const Eval& base,
                       const std::vector<double>& direction, double lower, double upper,
                       std::vector<std::vector<double>>& rejected, OptimizeResult& counts,
                       bool optional_correction = false, int trial_limit = 20) {
  Probe accepted = stay_here(model,base);
  for (int trial = 0; trial < trial_limit; ++trial) {
    const double alpha = std::ldexp(1.,-trial);
    Probe step;
    step.alpha = alpha;
    step.y.resize(model.size());
    double linear_change = 0.;
    for (size_t i=0;i<model.size();++i) {
      // One log10(rho) decade matches the model-penalty normalization unit.
      const double lo = std::max(lower,model[i]-1.);
      const double hi = std::min(upper,model[i]+1.);
      step.y[i] = projected_box_step(model[i],direction[i],alpha,lo,hi);
      linear_change += base.grad[i]*(step.y[i]-model[i]);
    }
    if (!(linear_change<0.) ||
        std::find(rejected.begin(),rejected.end(),step.y)!=rejected.end()) continue;
    ++counts.projected_value_trials;
    try {
      step.ev = objective(step.y,false,false);
      if (step.ev.phi<base.phi && step.ev.phi<=base.phi+1.e-4*linear_change) {
        step.ev = objective(step.y,false,true);
        step.slope = dot(step.ev.grad,direction);
        return step;
      }
    } catch (const std::runtime_error& ex) {
      if (!optional_correction) throw;
      std::fprintf(stderr, "Coarse trial correction fallback: %s\n", ex.what());
      ++counts.projected_rejected_trials;
      rejected.push_back(std::move(step.y));
      break;
    }
    ++counts.projected_rejected_trials;
    rejected.push_back(std::move(step.y));
  }
  return accepted;
}

struct Pair {
  std::vector<double> s, y, yd, ym;
  double rho = 0;
  double lambda = 0;
  bool split = false;
};
bool same_lambda(double a, double b) {
  // Compare relative lambda change rather than an absolute 1e-12 threshold.
  return std::isfinite(a) && std::isfinite(b) && a == b;
}
// Recompute y = yd + lambda * ym and drop pairs with s.y <= 0; keep y unchanged if lambda is unchanged.
bool apply_lambda(Pair& pair, double lambda) {
  if (!pair.split || pair.yd.size() != pair.s.size() || pair.ym.size() != pair.s.size()) return false;
  if (same_lambda(pair.lambda, lambda) && pair.y.size() == pair.s.size()) return true;
  pair.y = pair.yd;
  axpy(pair.y, lambda, pair.ym);
  const double ys = dot(pair.y, pair.s);
  if (!(ys > 0.0) || !std::isfinite(ys)) return false;
  pair.rho = 1.0 / ys;
  pair.lambda = lambda;
  return true;
}
void align_lambda(std::vector<Pair>& pairs, double lambda, bool drop_unsplit) {
  std::vector<Pair> keep;
  keep.reserve(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    Pair pair = pairs[i];
    if (!pair.split) {
      if (!drop_unsplit) keep.push_back(pair);
      continue;
    }
    if (apply_lambda(pair, lambda)) keep.push_back(pair);
  }
  pairs.swap(keep);
}
// Nocedal two-loop recursion with H0 = (s^T y / y^T C y) C from the latest pair.
// pinned holds prior-level secants, hist holds current-level pairs (two-loop starts from newest).
void lbfgs_direction(const std::vector<Pair>& pinned, const std::vector<Pair>& hist, const std::vector<double>& grad,
                     std::vector<double>& dir, const Preconditioner& precondition, bool scale_base = true) {
  std::vector<const Pair*> seq;
  seq.reserve(pinned.size() + hist.size());
  for (const Pair& pair : pinned) seq.push_back(&pair);
  for (const Pair& pair : hist) seq.push_back(&pair);
  const int m = static_cast<int>(seq.size());
  std::vector<double> q = grad;
  std::vector<double> alpha(static_cast<size_t>(m), 0.0);
  for (int i = m - 1; i >= 0; --i) {
    const Pair& pair = *seq[static_cast<size_t>(i)];
    alpha[static_cast<size_t>(i)] = pair.rho * dot(pair.s, q);
    axpy(q, -alpha[static_cast<size_t>(i)], pair.y);
  }
  std::vector<double> cq;
  precondition(q, cq);
  if (cq.size() != q.size()) throw std::invalid_argument("size");
  double scale = 1.0;
  const Pair* last = !hist.empty() ? &hist.back() : (!pinned.empty() ? &pinned.back() : nullptr);
  if (scale_base && last != nullptr) {
    std::vector<double> cy;
    precondition(last->y, cy);
    if (cy.size() != last->y.size()) throw std::invalid_argument("size");
    const double yCy = dot(last->y, cy);
    const double ys = 1.0 / last->rho;
    if (yCy > 0.0 && ys > 0.0) scale = ys / yCy;
  }
  dir = cq;
  for (size_t i = 0; i < dir.size(); ++i) dir[i] *= scale;
  for (int i = 0; i < m; ++i) {
    const Pair& pair = *seq[static_cast<size_t>(i)];
    const double beta = pair.rho * dot(pair.y, dir);
    axpy(dir, alpha[static_cast<size_t>(i)] - beta, pair.s);
  }
  for (size_t i = 0; i < dir.size(); ++i) dir[i] = -dir[i];
}
}
void negate_grad(const std::vector<double>& grad, std::vector<double>& dir) {
  dir.resize(grad.size());
  for (size_t i = 0; i < grad.size(); ++i) dir[i] = -grad[i];
}
void optimize(Algorithm algorithm, const Objective& objective, const Preconditioner& precondition,
              std::vector<double> y, const OptimizeOptions& options, OptimizeResult& out, const Curvature& curvature) {
  const int n = static_cast<int>(y.size());
  if (n == 0) throw std::invalid_argument("size");
  Eval ev = objective(y, true, true);
  if (static_cast<int>(ev.grad.size()) != n) throw std::invalid_argument("size");
  std::vector<double> dir(static_cast<size_t>(n), 0.0), previous_dir(static_cast<size_t>(n), 0.0);
  std::vector<double> h(static_cast<size_t>(n), 0.0);
  std::vector<double> g_prev, h_prev;
  std::vector<Pair> pinned, hist;
  if (algorithm == Algorithm::ModemLbfgs) {
    for (size_t ip = 0; ip < options.initial_pairs.size(); ++ip) {
      const SecantPair& sp = options.initial_pairs[ip];
      if (static_cast<int>(sp.s.size()) != n || static_cast<int>(sp.dg.size()) != n) continue;
      Pair pair;
      pair.s = sp.s;
      pair.split = sp.split && static_cast<int>(sp.dg_data.size()) == n && static_cast<int>(sp.dg_model.size()) == n;
      if (pair.split) {
        pair.yd = sp.dg_data;
        pair.ym = sp.dg_model;
        pair.lambda = sp.lambda;
        pair.y = pair.yd;
        axpy(pair.y, pair.lambda, pair.ym);
      } else {
        pair.y = sp.dg;
      }
      const double ys = dot(pair.y, pair.s);
      if (!(ys > 0.0) || !std::isfinite(ys)) continue;
      pair.rho = 1.0 / ys;
      pinned.push_back(pair);
    }
  }
  bool have_prev = false;
  bool damp_restart = false;
  bool have_carried = false;
  double carried_alpha = 1.0;
  int ncg = 0;
  out.iterations = 0;
  out.failed = false;
  out.no_descent = false;
  out.second_step_corrected = false;
  int objective_steps = 0;
  double budget_lambda = ev.lambda;
  bool budget_have_lambda = ev.have_lambda;
  for (;;) {
    if (options.terminal_update) {
      auto terminal = options.terminal_update(y,ev);
      if (!terminal.empty()) {
        if (terminal.size()!=y.size()) throw std::invalid_argument("terminal update size");
        y=std::move(terminal);
        ev=objective(y,true,false);
        ++out.iterations;
        break;
      }
    }
    if (ev.stop) break;
    if (options.budget_per_objective && ev.have_lambda &&
        (!budget_have_lambda || !same_lambda(ev.lambda, budget_lambda))) {
      // Reset per-stage safety budget when continuation updates lambda.
      objective_steps = 0;
      budget_lambda = ev.lambda;
      budget_have_lambda = true;
      std::fprintf(stderr, "objective budget reset lambda %.15g\n", ev.lambda);
    }
    if (!options.unlimited_iterations && objective_steps >= options.max_iter) break;
    if (options.grad_tol > 0.0 && inf_norm(ev.grad) <= options.grad_tol) break;
    if (options.continuation_update) {
      auto next=options.continuation_update(y,ev);
      if (!next.point.empty()) {
        if (next.point.size()!=y.size() || !(next.lambda>0.) || !std::isfinite(next.lambda))
          throw std::invalid_argument("invalid continuation update");
        if (options.budget_per_objective && (!budget_have_lambda || !same_lambda(budget_lambda,next.lambda))) {
          objective_steps=0;
          budget_lambda=next.lambda;
          budget_have_lambda=true;
        }
        y=std::move(next.point);
        ev=objective(y,true,true);
        ev.restart=true;
        ++out.iterations;
        ++objective_steps;
        continue;
      }
    }
    if (ev.forget) {
      have_prev = false;
      pinned.clear();
      hist.clear();
      ncg = 0;
      have_carried = false;
      damp_restart = true;
      ev.restart = false;
    }
    bool kept_lambda = false;
    if (algorithm == Algorithm::ModemLbfgs && ev.have_lambda && std::isfinite(ev.lambda)) {
      const size_t before = pinned.size() + hist.size();
      align_lambda(pinned, ev.lambda, ev.restart);
      align_lambda(hist, ev.lambda, ev.restart);
      kept_lambda = ev.restart;
      if (ev.restart) {
        std::fprintf(stderr, "lbfgs reweight lambda %.6g kept %zu of %zu\n", ev.lambda,
                     pinned.size() + hist.size(), before);
        std::fflush(stderr);
      }
    }
    if (ev.restart && !kept_lambda) {
      have_prev = false;
      pinned.clear();
      hist.clear();
      ncg = 0;
      have_carried = false;
      damp_restart = true;
    } else if (ev.restart && pinned.empty() && hist.empty()) {
      have_prev = false;
      ncg = 0;
      have_carried = false;
      damp_restart = true;
    }
    const bool projected = options.lower < options.upper;
    auto search_gradient = ev.grad;
    if (projected) {
      for (size_t i=0;i<y.size();++i)
        if ((y[i]<=options.lower && search_gradient[i]>0.) ||
            (y[i]>=options.upper && search_gradient[i]<0.)) search_gradient[i]=0.;
    }
    const double gnorm = std::sqrt(std::max(0.0, dot(search_gradient, search_gradient)));
    if (!(gnorm > 0.0)) break;
    if (algorithm == Algorithm::Rodi) {
      precondition(ev.grad, h);
      if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
      double beta = 0;
      if (have_prev) {
        const double den = dot(h_prev, g_prev);
        if (std::abs(den) > 0.0) {
          std::vector<double> dg = ev.grad;
          axpy(dg, -1.0, g_prev);
          beta = dot(h, dg) / den;
        }
      }
      for (int i = 0; i < n; ++i)
        dir[static_cast<size_t>(i)] = -h[static_cast<size_t>(i)] + beta * previous_dir[static_cast<size_t>(i)];
      if (!(dot(ev.grad, dir) < 0.0)) negate_grad(h, dir);
    } else if (algorithm == Algorithm::ModemNlcg) {
      // Preconditioned NLCG in m = m0 + C^{1/2} m_hat with inner product g^T C g.
      // Model-space direction d = -C*g + beta*d_prev, matching ModEM NLCG.f90.
      precondition(ev.grad, h);
      if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
      const double gg = dot(ev.grad, h);
      if (!(gg > 0.0) || !std::isfinite(gg)) {
        h = ev.grad;
        negate_grad(ev.grad, dir);
      } else {
        double beta = 0;
        if (have_prev) {
          const double gp = dot(ev.grad, h_prev);
          const double pp = dot(g_prev, h_prev);
          beta = std::abs(pp) > 0.0 ? (gg - gp) / pp : 0.0;
          const double g_dot_h = -dot(ev.grad, previous_dir);
          if ((gg + beta * g_dot_h <= 0.0) && ncg >= 8) {
            beta = 0;
            ncg = 0;
          } else {
            ++ncg;
          }
        }
        for (int i = 0; i < n; ++i)
          dir[static_cast<size_t>(i)] = -h[static_cast<size_t>(i)] + beta * previous_dir[static_cast<size_t>(i)];
      }
    } else if (pinned.empty() && hist.empty()) {
      // With empty history, H0 = C gives -C*g matching the first NLCG step.
      precondition(ev.grad, h);
      if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
      const double gh = dot(ev.grad, h);
      if (!(gh > 0.0) || !std::isfinite(gh)) h = ev.grad;
      negate_grad(h, dir);
    } else {
      lbfgs_direction(pinned, hist, search_gradient, dir, precondition);
      if (!(dot(ev.grad, dir) < 0.0)) {
        precondition(ev.grad, h);
        if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
        const double gh = dot(ev.grad, h);
        if (!(gh > 0.0) || !std::isfinite(gh)) h = ev.grad;
        negate_grad(h, dir);
      }
    }
    double alpha0 = 1.0;
    if (algorithm == Algorithm::ModemNlcg) {
      const double ghat = std::sqrt(std::max(0.0, dot(ev.grad, h)));
      const double scale = ghat > 0.0 ? ghat : gnorm;
      double newton = 0;
      if (curvature) {
        const double slope = dot(ev.grad, dir);
        const double curv = curvature(y, dir);
        if (slope < 0.0 && curv > 0.0 && std::isfinite(curv)) newton = -slope / curv;
      }
      if (newton > 0.0 && std::isfinite(newton)) alpha0 = newton;
      else if (damp_restart) alpha0 = 1.0 / scale;
      else if (!have_carried) alpha0 = 20.0 / scale;
      else alpha0 = carried_alpha;
    } else if (algorithm == Algorithm::ModemLbfgs && !projected && pinned.empty() && hist.empty()) {
      const double gh = dot(ev.grad, h);
      const double scale = (gh > 0.0 && std::isfinite(gh)) ? std::sqrt(gh) : gnorm;
      double newton = 0;
      if (curvature) {
        const double slope = dot(ev.grad, dir);
        const double curv = curvature(y, dir);
        if (slope < 0.0 && curv > 0.0 && std::isfinite(curv)) newton = -slope / curv;
      }
      if (newton > 0.0 && std::isfinite(newton)) alpha0 = newton;
      else if (scale > 0.0) alpha0 = (damp_restart ? 1.0 : 20.0) / scale;
    }
    const std::vector<double> y_old = y;
    const std::vector<double> g_old = ev.grad;
    const double phi_old = ev.phi;
    // Projected trials may map to an already-rejected model; reuse cached rejection at current lambda.
    std::vector<std::vector<double>> rejected;
    Probe step;
    bool corrected = false;
    if (projected && algorithm == Algorithm::ModemLbfgs && out.iterations == 1 &&
        options.second_step_correction && options.correction_metric) {
      const Preconditioner inverse = [&](const auto& rhs, auto& result) {
        lbfgs_direction(pinned, hist, rhs, result, options.correction_metric, false);
        for (double& value : result) value = -value;
      };
      auto candidate = options.second_step_correction(y, ev, inverse);
      if (options.startup_plane && candidate.size()==y.size()) {
        auto combined=options.startup_plane(y,ev,dir,candidate);
        if (!combined.empty()) candidate=std::move(combined);
      }
      if (candidate.size() == y.size() &&
          std::all_of(candidate.begin(), candidate.end(), [](double v) { return std::isfinite(v); })) {
        step = projected_armijo(objective,y,ev,candidate,options.lower,options.upper,rejected,out,true);
        corrected = step.ev.phi < ev.phi;
        if (corrected) dir = std::move(candidate);
      }
    }
    bool current_accepted = false;
    const bool first_gn = out.iterations == 0 && options.initial_projected_gncg && options.projected_gncg;
    if (projected && algorithm == Algorithm::ModemLbfgs && (out.iterations >= 2 || first_gn) &&
        (options.coarse_correction || options.projected_gncg)) {
      std::vector<double> candidate;
      const bool use_gn = options.projected_gncg && (first_gn || !options.coarse_correction);
      if (use_gn) {
        const Preconditioner inverse = [&](const auto& rhs, auto& result) {
          lbfgs_direction(pinned, hist, rhs, result, options.correction_metric, false);
          for (double& value : result) value = -value;
        };
        candidate = options.projected_gncg(y, ev, dir, out.iterations, inverse);
      } else candidate = options.coarse_correction(y, ev, dir, out.iterations);
      if (candidate.size() == y.size() &&
          std::all_of(candidate.begin(), candidate.end(), [](double value) { return std::isfinite(value); })) {
        step = use_gn
            ? projected_armijo(objective, y, ev, candidate, options.lower, options.upper, rejected, out, true)
            : projected_armijo(objective, y, ev, candidate, options.lower, options.upper, rejected, out, true, 1);
        current_accepted = step.ev.phi < ev.phi;
        if (!current_accepted && options.retry_coarse_correction) {
          auto retry=options.retry_coarse_correction();
          if (retry.size()==y.size()) {
            step=projected_armijo(objective,y,ev,retry,options.lower,options.upper,rejected,out,true,1);
            current_accepted=step.ev.phi<ev.phi;
            if (current_accepted) candidate=std::move(retry);
          }
        }
        std::fprintf(stderr, "current-correction iter %d accepted %d\n", out.iterations + 1, current_accepted);
        if (current_accepted) dir = std::move(candidate);
      }
      if (options.coarse_correction_outcome) options.coarse_correction_outcome(current_accepted);
    }
    if (!corrected && !current_accepted) {
      if (projected && out.iterations==0 && options.projected_startup_curvature) {
        std::vector<double> bounded(dir.size());
        for (size_t i=0;i<y.size();++i)
          bounded[i]=projected_box_step(y[i],dir[i],1.,std::max(options.lower,y[i]-1.),
                                       std::min(options.upper,y[i]+1.))-y[i];
        const double descent=-dot(ev.grad,bounded);
        if (descent>0.) {
          const double curvature0=options.projected_startup_curvature(y,bounded);
          if (curvature0>descent && std::isfinite(curvature0)) {
            const double scale=descent/curvature0;
            for (double& x:bounded) x*=scale;
            step=projected_armijo(objective,y,ev,bounded,options.lower,options.upper,rejected,out,true,1);
            if (step.ev.phi<ev.phi) dir=std::move(bounded);
          }
        }
      }
      if (!(step.ev.phi<ev.phi) || step.y.empty()) {
        step = projected ?
          projected_armijo(objective,y,ev,dir,options.lower,options.upper,rejected,out) :
          algorithm == Algorithm::Rodi ? rodi_search(objective, y, ev, dir, curvature)
                   : algorithm == Algorithm::ModemNlcg ? modem_cubic(objective, y, ev, dir, alpha0)
                                                       : wolfe_search(objective, y, ev, dir, alpha0);
      }
    }
    out.second_step_corrected = out.second_step_corrected || corrected;
    if (projected && !(step.ev.phi<ev.phi)) {
      negate_grad(search_gradient,dir);
      const double scale=inf_norm(dir);
      if (scale>0.) for (double& v:dir) v/=scale;
      step=projected_armijo(objective,y,ev,dir,options.lower,options.upper,rejected,out);
    }
    if (step.ev.phi > ev.phi) {
      out.failed = true;
      break;
    }
    if (!(step.ev.phi < ev.phi)) {
      out.no_descent = true;
      break;
    }
    if (const char* tr = std::getenv("INV2D_TRACE")) {
      if (tr[0] == '1') {
        std::fprintf(stderr, "accept alpha %.6g slope %.6g g0 %.6g\n", step.alpha, step.slope, dot(ev.grad, dir));
        std::fflush(stderr);
      }
    }
    const bool broke = step.ev.restart;
    // Rebuild local L-BFGS memory from the accepted projected displacement and endpoint gradients.
    // On rejected correction, keep existing L-BFGS secant history intact.
    if (corrected) hist.clear();
    if (algorithm == Algorithm::ModemLbfgs && (!ev.restart || kept_lambda)) {
      Pair pair;
      pair.s = step.y;
      axpy(pair.s, -1.0, y_old);
      pair.y = step.ev.grad;
      axpy(pair.y, -1.0, g_old);
      const int nn = static_cast<int>(pair.s.size());
      const bool split = ev.have_lambda && static_cast<int>(ev.grad_data.size()) == nn &&
                         static_cast<int>(ev.grad_model.size()) == nn &&
                         static_cast<int>(step.ev.grad_data.size()) == nn &&
                         static_cast<int>(step.ev.grad_model.size()) == nn &&
                         (!step.ev.have_lambda || same_lambda(step.ev.lambda, ev.lambda));
      if (split) {
        pair.yd.resize(static_cast<size_t>(nn));
        pair.ym.resize(static_cast<size_t>(nn));
        for (int i = 0; i < nn; ++i) {
          pair.yd[static_cast<size_t>(i)] =
              step.ev.grad_data[static_cast<size_t>(i)] - ev.grad_data[static_cast<size_t>(i)];
          pair.ym[static_cast<size_t>(i)] =
              step.ev.grad_model[static_cast<size_t>(i)] - ev.grad_model[static_cast<size_t>(i)];
        }
        pair.split = true;
        pair.lambda = ev.lambda;
      }
      const double ys = dot(pair.y, pair.s);
      if (ys > 0.0 && std::isfinite(ys)) {
        pair.rho = 1.0 / ys;
        hist.push_back(pair);
        if (hist.size() > options.lbfgs_history) hist.erase(hist.begin());
      }
    }
    if (algorithm == Algorithm::ModemNlcg) {
      const double g0 = dot(g_old, dir);
      const double next = 1.01 * 2.0 * (step.ev.phi - phi_old) / g0;
      if (std::isfinite(next) && next != 0.0) {
        carried_alpha = next;
        have_carried = true;
      } else {
        have_carried = false;
      }
    }
    y.swap(step.y);
    g_prev = g_old;
    h_prev = h;
    previous_dir = dir;
    have_prev = true;
    damp_restart = false;
    ev = objective(y, true, true);
    if (broke) ev.restart = true;
    if (static_cast<int>(ev.grad.size()) != n) throw std::invalid_argument("size");
    ++out.iterations;
    ++objective_steps;
  }
  if (ev.forget) {
    pinned.clear();
    hist.clear();
  } else if (algorithm == Algorithm::ModemLbfgs && ev.have_lambda && std::isfinite(ev.lambda)) {
    const size_t before = pinned.size() + hist.size();
    align_lambda(pinned, ev.lambda, ev.restart);
    align_lambda(hist, ev.lambda, ev.restart);
    if (ev.restart) {
      std::fprintf(stderr, "lbfgs reweight lambda %.6g kept %zu of %zu\n", ev.lambda,
                   pinned.size() + hist.size(), before);
      std::fflush(stderr);
    }
  }
  out.pairs.clear();
  if (algorithm == Algorithm::ModemLbfgs) {
    out.pairs.reserve(pinned.size() + hist.size());
    for (const std::vector<Pair>* src : {&pinned, &hist}) {
      for (size_t ip = 0; ip < src->size(); ++ip) {
        SecantPair sp;
        sp.s = (*src)[ip].s;
        sp.dg = (*src)[ip].y;
        sp.dg_data = (*src)[ip].yd;
        sp.dg_model = (*src)[ip].ym;
        sp.rho = (*src)[ip].rho;
        sp.lambda = (*src)[ip].lambda;
        sp.split = (*src)[ip].split;
        out.pairs.push_back(sp);
      }
    }
  }
  out.y.swap(y);
  out.phi = ev.phi;
}
}
