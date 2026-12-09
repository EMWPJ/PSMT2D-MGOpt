// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert.hpp"
#include "inv2d/invert_detail.hpp"
#include "inv2d/adaptive.hpp"
#include "inv2d/constrained.hpp"
#include "inv2d/search_metric.hpp"
#include "inv2d/compact_metric.hpp"
#include "inv2d/soft_l1.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include "inv2d/adaptive_coarse_update.hpp"
#include "inv2d/current_coarse_step.hpp"
#include "inv2d/recycled_subspace.hpp"
#include "inv2d/projected_gncg.hpp"
#include "inv2d/coarse_startup_plane.hpp"
#include <memory>
#include "inv2d/dp1.hpp"
#include "inv2d/lattice.hpp"
#include "inv2d/nested_mgopt.hpp"
#include "inv2d/piecewise.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/control.hpp"
#include "inv2d/curvature.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/hessian.hpp"
#include "inv2d/imprint.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/optimize.hpp"
#include "inv2d/survey.hpp"
#include <sys/stat.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace inv2d {
using namespace invert_detail;


int invert_control(const std::string& control_path, const std::string& lib_path, InvertStatus& status) {
  status = InvertStatus();
  Control control;
  std::string error;
  if (!read_control(control_path, control, error)) {
    fail(status, 1, error);
    return 1;
  }
  if (control.nested_mgopt) return invert_nested_mgopt(control, lib_path, status);
  if (control.dp1) return invert_dp1(control, lib_path, status);
  if (control.lattice) return invert_lattice(control, lib_path, status);
  if (control.piecewise) return invert_piecewise(control, lib_path, status);
  if (control.levelset) return invert_levelset(control, lib_path, status);
  ForwardMesh mesh;
  if (!read_mesh(control.mesh_path, mesh, error)) {
    fail(status, 1, error);
    return 1;
  }
  ForwardMesh fine_mesh;
  const bool reduced = !control.forward_mesh.empty();
  if (reduced && !read_mesh(control.forward_mesh, fine_mesh, error)) {
    fail(status, 1, error);
    return 1;
  }
  const ForwardMesh& survey_mesh = reduced ? fine_mesh : mesh;
  std::vector<Datum> data = read_modem_list(control.data_path, error);
  if (!error.empty()) {
    fail(status, 1, error);
    return 1;
  }
  std::vector<double> station_x;
  station_x.reserve(survey_mesh.station.size());
  for (size_t i = 0; i < survey_mesh.station.size(); ++i) {
    const int id = survey_mesh.station[i];
    if (id < 0 || id >= static_cast<int>(survey_mesh.y.size())) {
      fail(status, 1, "invalid station node index");
      return 1;
    }
    station_x.push_back(survey_mesh.y[static_cast<size_t>(id)]);
  }
  const SurveyStatus survey = check_survey(data, station_x);
  if (!survey.ok) {
    fail(status, 1, survey.reason);
    return 1;
  }
  if (lib_path.empty()) {
    fail(status, 2, "INV2D_MT2D_LIB environment variable not set");
    return 2;
  }
  const int n = static_cast<int>(mesh.y.size());
  std::vector<int> used(static_cast<size_t>(n), 0), remap(static_cast<size_t>(n), -1);
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) used[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])] = 1;
  }
  std::vector<int> full;
  for (int i = 0; i < n; ++i) {
    if (!used[static_cast<size_t>(i)]) continue;
    remap[static_cast<size_t>(i)] = static_cast<int>(full.size());
    full.push_back(i);
  }
  const int ne = static_cast<int>(full.size());
  if (ne < 3) {
    fail(status, 2, "mesh has no earth vertices");
    return 2;
  }
  Mesh earth;
  earth.y.resize(static_cast<size_t>(ne));
  earth.z.resize(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    earth.y[static_cast<size_t>(i)] = mesh.y[static_cast<size_t>(full[static_cast<size_t>(i)])];
    earth.z[static_cast<size_t>(i)] = mesh.z[static_cast<size_t>(full[static_cast<size_t>(i)])];
  }
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      earth.tri.push_back(remap[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])]);
    }
  }
  const bool log10_coordinates=control.discrepancy_continuation;
  const double log_min=std::log10(control.rho_min), log_max=std::log10(control.rho_max);
  std::vector<double> y(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    const double rho = mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])];
    if (!((control.postfit_only || log10_coordinates) ?
          (rho >= control.rho_min && rho <= control.rho_max) : (rho > control.rho_min && rho < control.rho_max))) {
      fail(status, 2, "initial resistivity out of bounds");
      return 2;
    }
    y[static_cast<size_t>(i)] = log10_coordinates ? std::log10(rho) :
        y_from_rho(rho, control.rho_min, control.rho_max);
  }
  if (!ensure_dir(control.output_dir) || !ensure_dir(control.output_dir + "/work")) {
    fail(status, 2, "failed to create output directory");
    return 2;
  }
  const bool total_variation = control.model == "tv";
  const bool gradient_support = control.model == "mgs";
  const bool curvature_stabilized_model = control.model == "smooth_h2";
  const bool smooth_model = control.model == "smooth" || curvature_stabilized_model;
  const bool certified_postfit = control.postfit_refine && control.postfit_search == "dual_mode_certified";
  const bool dual_mode_postfit = certified_postfit ||
      (control.postfit_refine && control.postfit_search == "dual_mode");
  // A higher-order quadratic must use its Riesz dual for stationarity;
  // keep this separate from requiring stationarity at the data-target handoff.
  const bool regularizer_dual_cooling = control.solve_before_refine || curvature_stabilized_model;
  const bool soft_l1_model = control.model == "soft_l1";
  const bool ps_support_model = control.model == "ps_support";
  const bool nonlinear_ps_model = soft_l1_model || ps_support_model;
  const PSGradientPenalty ps_penalty = ps_support_model ? PSGradientPenalty::Support : PSGradientPenalty::SoftL1;
  std::vector<double> prior(static_cast<size_t>(ne), 0.0);
  if (gradient_support || smooth_model || nonlinear_ps_model) {
    const ForwardMesh* src = &mesh;
    ForwardMesh reference;
    if (!control.reference.empty()) {
      if (!read_mesh(control.reference, reference, error)) {
        fail(status, 1, error.empty() ? "failed to read prior mesh" : error);
        return 1;
      }
      if (reference.y.size() != mesh.y.size() || reference.rho.size() != mesh.rho.size()) {
        fail(status, 1, "prior and initial meshes have different vertex counts");
        return 1;
      }
      src = &reference;
    }
    for (int i = 0; i < ne; ++i) {
      const double rho = src->rho[static_cast<size_t>(full[static_cast<size_t>(i)])];
      if (!(rho > 0.0)) {
        fail(status, 1, "prior resistivity must be positive");
        return 1;
      }
      prior[static_cast<size_t>(i)] = std::log10(rho);
    }
  }
  double phi_unit = 0.0;
  double dev_s = 1.0;
  if (gradient_support || control.adaptive) {
    if (gradient_support) dev_s = log_sigma_median(data);
    const double inv_l2 = 1.0 / (survey.length_m * survey.length_m);
    const int ntri = static_cast<int>(earth.tri.size() / 3);
    for (int t = 0; t < ntri; ++t) {
      const int id[3] = {earth.tri[static_cast<size_t>(3 * t)], earth.tri[static_cast<size_t>(3 * t + 1)],
                         earth.tri[static_cast<size_t>(3 * t + 2)]};
      const double y0 = earth.y[static_cast<size_t>(id[0])];
      const double z0 = earth.z[static_cast<size_t>(id[0])];
      const double y1 = earth.y[static_cast<size_t>(id[1])];
      const double z1 = earth.z[static_cast<size_t>(id[1])];
      const double y2 = earth.y[static_cast<size_t>(id[2])];
      const double z2 = earth.z[static_cast<size_t>(id[2])];
      phi_unit += 0.5 * std::abs((y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0)) * inv_l2;
    }
    // Uniform +1 shift sits at the cutoff (deviation 1/6), scaled by mesh area rather than data error.
    if (gradient_support) phi_unit *= 1.0 / 6.0;
    std::fprintf(stderr, "%s phi_1 %.15g dev_s %.6g\n", control.adaptive ? "adaptive" : "mgs", phi_unit, dev_s);
    std::fflush(stderr);
  }
  const bool ps_model = control.adaptive && control.regularization_field != "p1";
  std::unique_ptr<PSRegularization> ps_regularizer;
  PSSurveyDomain regularization_survey;
  const bool amplitude_test=control.coarse_update=="amplitude_profile";
  const bool minimum_structure=control.minimum_structure_finish;
  const bool direct_discrepancy=control.coarse_update=="direct_discrepancy" || minimum_structure;
  const bool guarded=amplitude_test || control.coarse_update=="guarded";
  const bool full_gncg = control.coarse_update == "simpeg_gncg";
  const bool efficient_gncg = control.coarse_update == "simpeg_gncg_efficient";
  const bool iterative_gncg = full_gncg || efficient_gncg || control.coarse_update == "simpeg_gncg_sampled";
  const bool recycle = control.coarse_update == "recycled_subspace";
  const bool profiled_path = control.coarse_update == "profiled_path";
  const bool current_update = control.coarse_update == "current";
  const bool gn_start_krylov = control.coarse_update == "simpeg_start_krylov";
  const bool krylov_update = control.coarse_update == "krylov" || gn_start_krylov;
  const bool use_regions=guarded || control.coarse_update=="regions" || control.coarse_update=="joint";
  const bool use_bands=guarded || control.coarse_update=="bands" || control.coarse_update=="joint";
  if (control.regularization_domain == "survey" || use_regions) {
    std::vector<std::pair<double,double>> points;
    for(int id:survey_mesh.station) points.emplace_back(survey_mesh.y[id],survey_mesh.z[id]);
    std::sort(points.begin(),points.end());
    for(const auto& p:points) {
      regularization_survey.survey_x.push_back(p.first);
      regularization_survey.survey_z.push_back(p.second);
    }
  }
  if (ps_model) {
    ps_regularizer.reset(new PSRegularization(earth,survey.length_m,control.weight_y,control.weight_z,0,
        control.regularization_domain == "survey" ? &regularization_survey : nullptr,curvature_stabilized_model,
        control.regularization_curvature_scale=="survey" ? PSCurvatureScale::SurveyLength : PSCurvatureScale::MeshDiameter));
    if(control.regularization_domain == "survey")phi_unit=ps_regularizer->unit_shift_energy();
  }
  ModelHessian H;
  double hmax = 0.0;
  auto refresh_hmax = [&]() {
    hmax = 0.0;
    for (int i = 0; i < H.n; ++i) {
      for (int k = H.row_ptr[static_cast<size_t>(i)]; k < H.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
        if (H.col[static_cast<size_t>(k)] == i) hmax = std::max(hmax, H.value[static_cast<size_t>(k)]);
      }
    }
  };
  if (smooth_model) {
    if (ps_model) {
      if(curvature_stabilized_model)ps_regularizer->stabilized_hessian(H);
      else ps_regularizer->smooth_hessian(H);
    }
    else build_smooth_hessian(earth, survey.length_m, control.weight_y, control.weight_z, H);
    std::fprintf(stderr, "model %s\n",control.model.c_str());
    std::fflush(stderr);
  } else if (total_variation || gradient_support || nonlinear_ps_model) {
    std::vector<double> m0(static_cast<size_t>(ne));
    for (int i = 0; i < ne; ++i) {
      m0[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
    }
    double phi0 = 0.0;
    std::vector<double> g0;
    if (nonlinear_ps_model) {
      if (ps_model) ps_regularizer->evaluate(m0,prior,ps_penalty,phi0,g0,H);
      else assemble_anchored_soft_l1(earth,m0,prior,survey.length_m,control.weight_y,control.weight_z,phi0,g0,H);
      std::fprintf(stderr, "model %s phi %.6g\n",control.model.c_str(),phi0);
    } else if (gradient_support) {
      assemble_gradient_support(earth, m0, prior, survey.length_m, control.weight_y, control.weight_z, dev_s, phi0, g0, H);
      std::fprintf(stderr, "model mgs phi %.6g\n", phi0);
    } else {
      assemble_total_variation(earth, m0, survey.length_m, control.weight_y, control.weight_z, control.tv_eps, phi0, g0,
                               H);
      std::fprintf(stderr, "model tv eps %.6g\n", control.tv_eps);
    }
    std::fflush(stderr);
  } else {
    build_model_hessian(earth, survey.length_m, control.weight_y, control.weight_z, H);
  }
  double stationarity_reference_energy=control.stationarity_reference_energy;
  double stationarity_reference_objective=control.stationarity_reference_objective;
  std::unique_ptr<SmoothDualMetric> handoff_dual;
  if(regularizer_dual_cooling)handoff_dual.reset(new SmoothDualMetric(H));
  refresh_hmax();
  if (H.n != ne) {
    fail(status, 2, "regularization Hessian size mismatch");
    return 2;
  }
  Log10Pull pull;
  if (reduced) {
    if (!prepare_log10_pull(mesh, fine_mesh, pull, error)) {
      fail(status, 2, error.empty() ? "prolongation failed" : error);
      return 2;
    }
    if (pull.src_full != full) {
      fail(status, 2, "prolongation nodes and unknowns mismatch");
      return 2;
    }
    std::fprintf(stderr, "reduced unknowns %d forward nodes %zu\n", ne, fine_mesh.y.size());
    std::fflush(stderr);
  }
  ForwardRequest request;
  request.lib_path = lib_path;
  request.forward_discretization = control.forward_discretization;
  request.work_dir = control.output_dir + "/work";
  std::vector<double> freqs = frequencies_of(data);
  {
    std::vector<int> mode_te, mode_tm;
    active_modes(data, freqs, mode_te, mode_tm);
    int n_te = 0, n_tm = 0;
    for (size_t i = 0; i < freqs.size(); ++i) {
      n_te += mode_te[i];
      n_tm += mode_tm[i];
    }
    if (n_te < static_cast<int>(freqs.size()) || n_tm < static_cast<int>(freqs.size())) {
      std::fprintf(stderr, "modes te %d/%zu tm %d/%zu\n", n_te, freqs.size(), n_tm, freqs.size());
      std::fflush(stderr);
    }
  }
  Algorithm algorithm = Algorithm::Rodi;
  if (control.algorithm == "modem") algorithm = Algorithm::ModemNlcg;
  else if (control.algorithm == "lbfgs") algorithm = Algorithm::ModemLbfgs;

  double lambda = certified_postfit && control.postfit_only ? 0. : control.lambda0;
  double adaptive_previous_phi = 0.0;
  bool adaptive_have_previous = false;
  double adaptive_data_reference = -1.0;
  double adaptive_initial_data_g2 = -1.0;
  double adaptive_initial_gradient_energy = -1.0;
  double adaptive_initial_objective_reference = -1.0;
  bool adaptive_final_stationary = false;
  bool optimality_evaluated = false;
  bool initial_data_target_only = false;
  double numeric_data_phi = 0.0;
  if (control.data_exact) {
    const double eps = std::numeric_limits<float>::epsilon();
    for (const Datum& d : data) {
      const double scaled = eps * std::max(1.0, std::abs(d.value)) / d.sigma;
      numeric_data_phi += scaled * scaled;
    }
    if (!(numeric_data_phi > 0.0) || !std::isfinite(numeric_data_phi)) {
      fail(status, 1, "cannot define finite interface precision reference from data");
      return 1;
    }
  }
  std::ofstream optimality;
  if (control.adaptive) {
    optimality.open(control.output_dir + "/optimality.txt");
    if (!optimality) {
      fail(status, 2, "failed to write optimality log");
      return 2;
    }
    optimality << "# iter lambda phi decrement relative_change stationary action data_decrement\n";
    optimality << std::scientific << std::setprecision(15);
  }
  const bool hybrid_am0 = control.am0 && control.stop_delta;
  const double am0_lam =
      hybrid_am0 ? (control.am0_lambda > 0.0 ? control.am0_lambda : control.lambda0) : control.lambda0;
  bool am0_phase = control.am0 && !hybrid_am0;
  std::vector<double> m_ref(static_cast<size_t>(ne), 0.0);
  if (control.am0) {
    if (am0_phase) {
      for (int i = 0; i < ne; ++i) {
        m_ref[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
      }
      std::fprintf(stderr, "am0 lambda %.6g\n", lambda);
      std::fflush(stderr);
    } else if (hybrid_am0) {
      std::fprintf(stderr, "am0: reducing lambda to %.6g before switching reference model\n", am0_lam);
      std::fflush(stderr);
    }
  }
  bool have_lambda = false;
  double gamma_abs = -1.0;
  double rms_prev = 0.0;
  double phi_prev = 0.0;
  double rms_at_lambda = 0.0;
  bool have_rms_base = false;
  std::vector<double> rms_since_lambda;
  bool lambda_balanced = !gradient_support;
  int small_run = 0;
  bool have_model = false;
  std::vector<double> m_prev(static_cast<size_t>(ne), 0.0);
  bool have_occam_best = false;
  double lambda_occam = 0.0;
  double occam_rms = 0.0;
  double occam_phi_d = 0.0;
  double occam_phi_m = 0.0;
  std::vector<double> m_occam;
  std::vector<double> y_occam;
  std::vector<Prediction> pred_occam;
  bool finish_with_occam = false;
  std::vector<double> occam_final_y;
  std::vector<LogRow> rows;
  std::vector<Prediction> accepted_pred;
  std::vector<double> accepted_y;
  std::string reason;
  bool have_eval = false;

  auto apply_y = [&](const std::vector<double>& yy) {
    for (int i = 0; i < ne; ++i) {
      mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])] =
          log10_coordinates ?
              std::max(control.rho_min,std::min(control.rho_max,std::pow(10.,yy[i]))) :
              rho_stable(yy[static_cast<size_t>(i)], control.rho_min, control.rho_max);
    }
  };
  struct DataCache {
    std::vector<double> y;
    std::vector<double> dphi_dy;
    std::vector<double> raw_log10_gradient;
    std::vector<Prediction> pred;
    double phi_d = 0;
    bool with_gradient = false;
    bool valid = false;
  } cache;
  int diag_probes = 0;
  if (const char* es = std::getenv("INV2D_DIAG_PROBES")) {
    char* end = nullptr;
    const long n = std::strtol(es, &end, 10);
    if (end != es && end != nullptr && *end == '\0' && n > 0) diag_probes = static_cast<int>(std::min(n, 8L));
  }
  if (control.adaptive) diag_probes = curvature_probe_count(static_cast<int>(data.size()));
  std::vector<double> data_diag;
  std::vector<double> initial_raw_data_diagonal;
  ModelHessian search_hessian;
  std::vector<std::vector<double>> adaptive_raw_probe_columns;
  std::unique_ptr<CompactMetric> adaptive_probe_metric;
  int adaptive_probe_refreshes=0;
  double adaptive_probe_floor=0;
  size_t adaptive_diag_at = 0;
  double adaptive_diag_lambda = -1.0;
  if (diag_probes > 0) {
    std::fprintf(stderr, "diag probes %d every %d accepted steps\n", diag_probes,
                 control.adaptive ? diag_probes : 10);
    std::fflush(stderr);
  }
  // Logical full-survey evaluations, excluding accepted-cache reuse. These are
  // not native per-frequency factorizations or triangular-solve counts.
  std::size_t data_evaluation_calls=0,data_with_gradient_calls=0,probe_refresh_calls=0,probe_adjoint_columns=0;
  std::size_t handoff_jvp_calls=0;
  std::size_t search_jvp_calls=0, search_adjoint_calls=0, search_budget_early_exits=0;
  std::unique_ptr<SmoothDualMetric> correction_metric;
  const bool fixed_coarse_metric=control.discrepancy_continuation && control.lambda_auto && smooth_model;
  std::unique_ptr<ProfiledBackground> background;
  std::vector<double> inverse_background;
  double inverse_background_scale = 0.;
  if (control.profiled_coarse_gauss_newton) {
    std::vector<double> column;
    hessian_times(H, std::vector<double>(ne, 1.), column);
    background.reset(new ProfiledBackground(column));
  }
  std::unique_ptr<RegionalCoarseBasis> regions;
  CoarseAmplitudeProfile amplitude_profile;
  bool structure_active=false, profile_changed=false;
  std::vector<size_t> active_details;
  if (use_regions) {
    regions.reset(new RegionalCoarseBasis(earth,regularization_survey.survey_x,regularization_survey.survey_z));
    // The uniform mode is already eliminated by ProfiledBackground.
    for (size_t i=1;!guarded && i<regions->background_count();++i) {
      auto v=background->center(regions->direction(i));
      std::vector<double> h;
      hessian_times(H,v,h);
      amplitude_profile.add(v,h);
    }
  }
  const auto model_product = [&](const std::vector<double>& direction, std::vector<double>& result) {
    if (background) hessian_times(search_hessian, background->center(direction), result);
    else hessian_times(search_hessian, direction, result);
    if (structure_active) amplitude_profile.subtract(direction,result);
  };
  using Clock=std::chrono::steady_clock;
  double coarse_forward_seconds=0., coarse_tangent_seconds=0.;
  size_t timed_forwards=0, timed_tangents=0;
  // Time only work that actually creates a new factorization or applies a
  // cached adjoint. A joint sample is a backup before separate samples exist.
  double forward_cpu=0., adjoint_cpu=0., joint_cpu=0.;
  size_t n_forward_cpu=0, n_adjoint_cpu=0, n_joint_cpu=0;
  size_t gn_cost_stops=0;
  size_t joint_proposals=0,joint_accepts=0,band_directions=0,region_rescues=0,joint_retries=0,startup_planes=0;
  size_t current_proposals = 0, current_accepts = 0;
  size_t detail_attempts=0,detail_offset=0;
  size_t amplitude_profile_checks=0, amplitude_profile_forwards=0;
  size_t direct_attempts=0, direct_forwards=0, direct_tangents=0;
  size_t path_profiles=0, path_trials=0, path_accepts=0;
  double next_path_gap=std::numeric_limits<double>::infinity();
  bool path_cooling_ready=false;
  bool direct_accepted=false;
  size_t enrichment_frequency_work=0;
  double revisit_gap=std::numeric_limits<double>::infinity(), revisit_lambda=-1.;
  bool bands_enabled=false, pending_joint=false;
  std::vector<double> pilot_direction;
  AdaptiveCoarseUpdate pending_update;
  std::size_t spectral_tangents = 0, spectral_adjoints = 0, spectral_frequency_products = 0;
  std::unique_ptr<FactoredModelPreconditioner> factored_search_metric;
  double factored_search_lambda=-1.;
  std::size_t search_metric_factorizations=0, search_metric_solves=0;
  int early_cooling_steps=0;
  int handoff_projection_steps=0;
  std::unique_ptr<HP3DataSession> continuation_session;
  auto continuation_model = [&]() {
    std::vector<double> model(mesh.rho.size());
    for (std::size_t i=0;i<model.size();++i) model[i]=std::log10(mesh.rho[i]);
    return model;
  };
  auto retained_session = [&]() -> HP3DataSession& {
    if (!continuation_session)
      continuation_session.reset(new HP3DataSession(mesh,data,freqs,request));
    return *continuation_session;
  };
  if (background && !recycle && !current_update && !full_gncg && !retained_session().supports_selected_jvp(error)) {
    fail(status, 2, error);
    return 2;
  }
  auto run_data = [&](const std::vector<double>& yy, bool with_gradient, std::vector<double>& dphi_dy, double& phi_d,
                      std::vector<Prediction>* pred, int nprobe = 0, std::vector<double>* node_diag = nullptr,
                      bool keep_factors = false, std::vector<std::vector<double>>* node_probes = nullptr,
                      std::vector<double>* raw_log10_gradient = nullptr,
                      std::vector<std::vector<double>>* raw_node_probes = nullptr) -> int {
    if (control.discrepancy_continuation) {
      auto& session=retained_session();
      const auto model=continuation_model();
      // Start retaining the two gradient sums on the ordinary adjoint of the
      // second accepted trial, after the unchanged startup CG decision.
      if (use_bands && !bands_enabled && with_gradient && rows.size()>=2) {
        if (session.set_gradient_frequency_bands(coarse_frequency_bands(freqs),error)) return 1;
        bands_enabled=true;
      }
      std::vector<double> raw,residual;
      std::vector<Prediction> predictions;
      const auto f0=session.full_forward_calls(), a0=session.adjoint_calls();
      const auto t0=Clock::now();
      const auto cpu_start = efficient_gncg ? std::clock() : std::clock_t{};
      const int rc=session.evaluate(model,with_gradient,phi_d,raw,residual,predictions,error);
      if (efficient_gncg && !rc) {
        const double cpu = static_cast<double>(std::clock()-cpu_start)/CLOCKS_PER_SEC;
        const bool new_f = session.full_forward_calls()>f0;
        const bool new_a = session.adjoint_calls()>a0;
        if (new_f && new_a) { joint_cpu+=cpu; ++n_joint_cpu; }
        else if (new_f) { forward_cpu+=cpu; ++n_forward_cpu; }
        else if (new_a) { adjoint_cpu+=cpu; ++n_adjoint_cpu; }
      }
      if (session.full_forward_calls()>f0 && !with_gradient && control.coarse_update!="control") {
        coarse_forward_seconds+=std::chrono::duration<double>(Clock::now()-t0).count();
        ++timed_forwards;
      }
      data_evaluation_calls+=session.full_forward_calls()-f0;
      data_with_gradient_calls+=session.adjoint_calls()-a0;
      if (rc) return rc;
      if (pred) *pred=std::move(predictions);
      if (raw_log10_gradient) *raw_log10_gradient=raw;
      dphi_dy.assign(model.size(),0.);
      if (with_gradient)
        for (int i=0;i<ne;++i) {
          const int id=full[i];
          dphi_dy[id]=raw[id];
        }
      if (nprobe>0) {
        std::vector<std::vector<double>> columns;
        const auto before=session.adjoint_calls();
        ++probe_refresh_calls;
        const int probe_rc=session.probe_columns(model,nprobe,columns,error);
        probe_adjoint_columns+=session.adjoint_calls()-before;
        if (probe_rc) return probe_rc;
        node_diag->assign(model.size(),0.);
        for (const auto& column:columns)
          for (int i=0;i<ne;++i) {
            const int id=full[i];
            const double value=column[id];
            (*node_diag)[id]+=2.*value*value/nprobe;
          }
        *raw_node_probes=std::move(columns);
      }
      return 0;
    }
    ++data_evaluation_calls;
    if(with_gradient)++data_with_gradient_calls;
    if(nprobe>0){++probe_refresh_calls;probe_adjoint_columns+=static_cast<std::size_t>(nprobe);}
    std::vector<double> y_mesh(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < ne; ++i) y_mesh[static_cast<size_t>(full[static_cast<size_t>(i)])] = yy[static_cast<size_t>(i)];
    const std::vector<double>* y_on_mesh = with_gradient ? &y_mesh : nullptr;
    if (nprobe > 0 && reduced) {
      error = "data curvature is disabled for reduced unknowns";
      return 1;
    }
    if (!reduced) {
      return data_gradient(mesh, data, freqs, request, control.rho_min, control.rho_max, dphi_dy, phi_d, error, pred,
                           with_gradient, nprobe, node_diag, keep_factors, y_on_mesh, node_probes, raw_log10_gradient, raw_node_probes);
    }
    std::vector<char> clipped;
    if (!apply_log10_pull(pull, mesh, fine_mesh, control.rho_min, control.rho_max, clipped, error)) return 1;
    std::vector<double> dphi_fine;
    const int rc = data_gradient(fine_mesh, data, freqs, request, control.rho_min, control.rho_max, dphi_fine, phi_d,
                                 error, pred, with_gradient);
    if (rc != 0) return rc;
    dphi_dy.assign(mesh.y.size(), 0.0);
    if (!with_gradient) return 0;
    if (dphi_fine.size() != fine_mesh.y.size() || yy.size() != static_cast<size_t>(ne)) {
      error = "gradient size mismatch";
      return 1;
    }
    std::vector<double> w_fine(fine_mesh.y.size(), 0.0);
    for (size_t i = 0; i < fine_mesh.y.size(); ++i) {
      if (clipped[i]) continue;
      const double rho = fine_mesh.rho[i];
      const double chain =
          dm_dy(y_from_rho(rho, control.rho_min, control.rho_max), rho, control.rho_min, control.rho_max);
      if (!(std::abs(chain) > 0.0) || !std::isfinite(chain) || !std::isfinite(dphi_fine[i])) continue;
      w_fine[i] = dphi_fine[i] / chain;
    }
    std::vector<double> m_src(static_cast<size_t>(ne));
    for (int i = 0; i < ne; ++i) {
      m_src[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
    }
    std::vector<double> w_src;
    if (!adjoint_log10_pull(pull, m_src, w_fine, clipped, w_src, error)) return 1;
    for (int i = 0; i < ne; ++i) {
      const int id = full[static_cast<size_t>(i)];
      const double rho = mesh.rho[static_cast<size_t>(id)];
      const double chain = dm_dy(yy[static_cast<size_t>(i)], rho, control.rho_min, control.rho_max);
      dphi_dy[static_cast<size_t>(id)] = w_src[static_cast<size_t>(i)] * chain;
    }
    return 0;
  };
  auto store_raw_probes = [&](const std::vector<std::vector<double>>& raw) {
    if(raw.size()!=static_cast<size_t>(diag_probes))throw std::runtime_error("raw probe count mismatch");
    adaptive_raw_probe_columns.assign(raw.size(),std::vector<double>(ne));
    for(size_t p=0;p<raw.size();++p) {
      if(raw[p].size()!=mesh.y.size())throw std::runtime_error("raw probe node shape mismatch");
      for(int i=0;i<ne;++i)adaptive_raw_probe_columns[p][i]=raw[p][full[i]];
    }
    ++adaptive_probe_refreshes;
  };
  const auto inv_t0 = std::chrono::steady_clock::now();
  Preconditioner preconditioner;  // Search metric is independent of the initial-gradient-energy stopping criterion.
  Objective objective = [&](const std::vector<double>& yy, bool new_iteration, bool with_gradient) -> Eval {
    if (new_iteration) path_cooling_ready=false;
    const bool activate_regions=regions && new_iteration &&
        (guarded ? profile_changed : (!structure_active && rows.size()==2));
    if (activate_regions) {
      structure_active=true;
      profile_changed=false;
      adaptive_have_previous=false;
    }
    if (control.adaptive && new_iteration) adaptive_final_stationary = false;
    for (size_t i = 0; i < yy.size(); ++i) {
      if (!std::isfinite(yy[i])) throw std::runtime_error("iterate is non-finite");
    }
    apply_y(yy);
    bool reuse = cache.valid && cache.y.size() == yy.size() && (!with_gradient || cache.with_gradient);
    if (reuse) {
      for (size_t i = 0; i < yy.size(); ++i) {
        if (yy[i] != cache.y[i]) {
          reuse = false;
          break;
        }
      }
    }
    const bool refresh_adaptive_diag = control.adaptive && (data_diag.empty() ||
        (!control.discrepancy_continuation && (rows.size() >= adaptive_diag_at + static_cast<size_t>(diag_probes) ||
                                             adaptive_diag_lambda != lambda)));
    const bool want_diag = diag_probes > 0 && new_iteration && with_gradient &&
        (control.adaptive ? refresh_adaptive_diag : rows.size() % 10 == 0);
    bool actual_probe_refresh=want_diag;
    const bool keep_factors = false;
    double diag_median = -1.0;
    if (want_diag) reuse = false;
    std::vector<double> dphi_dy;
    std::vector<double> raw_log10_gradient;
    std::vector<Prediction> pred;
    std::vector<double> node_diag;
    std::vector<std::vector<double>> raw_node_probes;
    double phi_d = 0;
    if (reuse) {
      phi_d = cache.phi_d;
      dphi_dy = cache.dphi_dy;
      raw_log10_gradient = cache.raw_log10_gradient;
      pred = cache.pred;
    } else {
      const int rc = run_data(yy, with_gradient, dphi_dy, phi_d, &pred, want_diag ? diag_probes : 0,
                              want_diag ? &node_diag : nullptr, keep_factors, nullptr,
                              regularizer_dual_cooling ? &raw_log10_gradient : nullptr,
                              (control.probe_covariance_search || control.discrepancy_continuation) && want_diag ?
                                  &raw_node_probes : nullptr);
      if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
      if (want_diag) {
        if(control.probe_covariance_search)store_raw_probes(raw_node_probes);
        if (control.discrepancy_continuation) {
          if (raw_node_probes.size()!=static_cast<size_t>(diag_probes))
            throw std::runtime_error("initial data curvature probe count mismatch");
          initial_raw_data_diagonal.assign(ne,0.);
          for (const auto& probe:raw_node_probes) {
            if (probe.size()!=mesh.y.size()) throw std::runtime_error("initial data curvature probe size mismatch");
            for (int i=0;i<ne;++i)
              initial_raw_data_diagonal[i]+=2.*probe[full[i]]*probe[full[i]]/diag_probes;
          }
        }
        if (node_diag.size() != mesh.y.size()) throw std::runtime_error("data curvature size mismatch");
        std::vector<double> raw;
        raw.reserve(static_cast<size_t>(ne));
        for (int i = 0; i < ne; ++i) {
          const double d = node_diag[static_cast<size_t>(full[static_cast<size_t>(i)])];
          if (!std::isfinite(d) || d < 0.0) throw std::runtime_error("data curvature is non-finite");
          raw.push_back(d);
        }
        std::sort(raw.begin(), raw.end());
        auto at = [&](double q) {
          if (raw.empty()) return 0.0;
          const double x = q * static_cast<double>(raw.size() - 1);
          return raw[static_cast<size_t>(x)];
        };
        const double med = at(0.5);
        // adaptive keeps GN diagonal in y units; legacy probe path aligns to scalar gamma and clamps.
        diag_median = med;
        data_diag.resize(static_cast<size_t>(ne));
        for (int i = 0; i < ne; ++i) data_diag[static_cast<size_t>(i)] = node_diag[static_cast<size_t>(full[static_cast<size_t>(i)])];
        if (control.adaptive) {
          adaptive_diag_at = rows.size();
          adaptive_diag_lambda = lambda;
        }
        std::fprintf(stderr, "diag raw p10 %.6g median %.6g p90 %.6g max %.6g\n", at(0.1), med, at(0.9),
                     raw.empty() ? 0.0 : raw.back());
        std::fflush(stderr);
        if (const char* dump = std::getenv("INV2D_DIAG_DUMP")) {
          if (dump[0] != '\0') {
            std::ofstream diag_out(dump);
            for (int i = 0; i < ne; ++i) {
              const int id = full[static_cast<size_t>(i)];
              diag_out << mesh.y[static_cast<size_t>(id)] << " " << mesh.z[static_cast<size_t>(id)] << " "
                       << node_diag[static_cast<size_t>(id)] << "\n";
            }
          }
        }
      }
      cache.y = yy;
      cache.dphi_dy = dphi_dy;
      cache.raw_log10_gradient = raw_log10_gradient;
      cache.pred = pred;
      cache.phi_d = phi_d;
      cache.with_gradient = with_gradient;
      cache.valid = true;
    }
    if (!std::isfinite(phi_d)) throw std::runtime_error("data misfit is non-finite");
    if (control.adaptive && adaptive_data_reference < 0.0) adaptive_data_reference = phi_d;
    std::vector<double> m(static_cast<size_t>(ne));
    for (int i = 0; i < ne; ++i) {
      m[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
    }
    std::vector<double> hm;
    double phi_m = 0.0;
    if (total_variation) {
      assemble_total_variation(earth, m, survey.length_m, control.weight_y, control.weight_z, control.tv_eps, phi_m, hm,
                               H);
      refresh_hmax();
    } else if (gradient_support) {
      assemble_gradient_support(earth, m, prior, survey.length_m, control.weight_y, control.weight_z, dev_s, phi_m, hm, H);
      refresh_hmax();
    } else if (nonlinear_ps_model) {
      // Evaluate true model term at each point; gradient-free trial evaluations do not overwrite search Hessian.
      ModelHessian point_hessian;
      if (ps_model) ps_regularizer->evaluate(m,prior,ps_penalty,phi_m,hm,point_hessian,with_gradient);
      else assemble_anchored_soft_l1(earth,m,prior,survey.length_m,control.weight_y,control.weight_z,
                                    phi_m,hm,point_hessian);
      if (with_gradient) {
        H = std::move(point_hessian);
        refresh_hmax();
      }
    } else if (smooth_model) {
      std::vector<double> delta = m;
      for (int i = 0; i < ne; ++i) delta[static_cast<size_t>(i)] -= prior[static_cast<size_t>(i)];
      if (background) delta = background->center(std::move(delta));
      hessian_times(H, delta, hm);
      if (structure_active) amplitude_profile.subtract(delta,hm);
      phi_m = 0.5 * dot(delta, hm);
    } else {
      std::vector<double> m_curve = m;
      if (am0_phase) {
        for (int i = 0; i < ne; ++i) m_curve[static_cast<size_t>(i)] -= m_ref[static_cast<size_t>(i)];
      }
      deflate_linear(earth.y, earth.z, m_curve);
      hessian_times(H, m_curve, hm);
      phi_m = 0.5 * dot(m_curve, hm);
    }
    if (!std::isfinite(phi_m)) throw std::runtime_error("regularization energy is non-finite");
    if (!control.adaptive && !(phi_m > 1e-10 * (1.0 + dot(m, m)))) {
      phi_m = 0;
      std::fill(hm.begin(), hm.end(), 0.0);
    }
    // Initial lambda equates the uniform +1 log10(rho) shift penalty to current data misfit.
    if ((gradient_support || (control.adaptive && control.lambda_auto)) && !control.lambda_hold &&
        !lambda_balanced && phi_unit > 0.0 && (phi_d > 0.0 || control.adaptive)) {
      lambda = phi_d > 0.0 ? balanced_lambda(phi_d, phi_unit) :
          static_cast<double>(data.size()) * control.rms_target * control.rms_target / phi_unit;
      lambda_balanced = true;
      std::fprintf(stderr, "lambda balance %.6g phi_d %.6g phi_unit %.6g\n", lambda, phi_d, phi_unit);
      std::fflush(stderr);
    }
    Eval ev;
    ev.forget=activate_regions;
    ev.restart = false;
    ev.stop = false;
    // restart signals a lambda change: L-BFGS reweights secants; Rodi/NLCG reset conjugate directions.
    if (new_iteration) {
      double max_dlog = 0;
      if (have_model) {
        for (int i = 0; i < ne; ++i) {
          max_dlog = std::max(max_dlog, std::abs(m[static_cast<size_t>(i)] - m_prev[static_cast<size_t>(i)]));
        }
      }
      const double rms_for_lambda = std::sqrt(phi_d / static_cast<double>(data.size()));
      const double phi_seen = phi_d + lambda * phi_m;
      double rms_now = rms_for_lambda;
      const bool at_target = rms_now < control.rms_target;
      const double lambda_floor = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
      const bool hold_for_floor = control.cool_until_min && lambda > lambda_floor;
      bool anchored = false;
      // Curvature L-BFGS stops once RMS < target and cools lambda by 10 on plateau above target.
      // With cool_until_min, continue cooling on plateau until lambda_min even below rms_target.
      // MGS stops cooling below target and exits only when both RMS and model step plateau.
      // Exit immediately if the initial zero-structure half-space already fits.
      if (control.adaptive) {
        // Defer stopping to dimensionless optimality checks once full gradients are available.
      } else if (at_target && !gradient_support && !smooth_model && !hold_for_floor) {
        ev.stop = true;
        ev.restart = false;
        reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
      } else if (at_target && !have_model && !(phi_m > 0.0)) {
        ev.stop = true;
        ev.restart = false;
        reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
      } else if (at_target && !hold_for_floor && !smooth_model) {
        if (!have_rms_base) {
          rms_at_lambda = rms_now;
          have_rms_base = true;
        }
        rms_since_lambda.push_back(rms_now);
        const StepWatch watch = watch_model_change(small_run, have_model, max_dlog);
        small_run = watch.run;
        if (rms_plateau(rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size())) && watch.stop) {
          ev.stop = true;
          ev.restart = false;
          reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
        }
      } else if (control.am0) {
        auto enter_am0_phase = [&]() {
          if (am0_phase) return;
          am0_phase = true;
          m_ref = m;
          phi_m = 0.0;
          std::fill(hm.begin(), hm.end(), 0.0);
          ev.forget = true;
          have_rms_base = true;
          rms_at_lambda = rms_now;
          rms_since_lambda.clear();
          std::fprintf(stderr, "am0 phase lambda %.6g iter %zu\n", lambda, rows.size());
          std::fflush(stderr);
        };
        if (hybrid_am0 && !am0_phase) {
          if (!have_rms_base) {
            rms_at_lambda = rms_now;
            have_rms_base = true;
          }
          rms_since_lambda.push_back(rms_now);
          const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
          const DeltaRmsDecision delta = delta_rms_action(
              lambda, rms_at_lambda, rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size()), lambda_min,
              control.delta_cool_rel, false, control.lambda_cool_div);
          if (delta.restart) {
            const double next = delta.lambda;
            if (next < am0_lam * (1.0 - 1e-12)) {
              enter_am0_phase();
            } else {
              lambda = next;
              ev.restart = true;
              rms_at_lambda = rms_now;
              rms_since_lambda.clear();
              small_run = 0;
            }
          } else if (delta.stop) {
            enter_am0_phase();
          }
        }
        if (am0_phase) {
          if (!have_rms_base) {
            rms_at_lambda = rms_now;
            have_rms_base = true;
          }
          rms_since_lambda.push_back(rms_now);
          const Am0Decision decision =
              am0_action(rms_at_lambda, rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size()));
          if (decision.anchor) {
            m_ref = m;
            phi_m = 0.0;
            std::fill(hm.begin(), hm.end(), 0.0);
            ev.forget = true;
            anchored = true;
            rms_at_lambda = rms_now;
            rms_since_lambda.clear();
            std::fprintf(stderr, "am0 reference iter %zu\n", rows.size());
            std::fflush(stderr);
          } else if (decision.stop) {
            ev.stop = true;
            reason = "RMS plateau reached; reference model did not reduce RMS by 5%";
          }
        }
      } else if (control.stop_delta) {
        if (!have_rms_base) {
          rms_at_lambda = rms_now;
          have_rms_base = true;
        }
        rms_since_lambda.push_back(rms_now);
        const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
        const DeltaRmsDecision delta = delta_rms_action(
            lambda, rms_at_lambda, rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size()), lambda_min,
            control.delta_cool_rel, control.cool_until_min, control.lambda_cool_div);
        if (smooth_model && control.occam) {
          // Occam recovery: minimize each lambda to plateau, test smaller lambda, revert to largest feasible lambda.
          if (rms_now < control.rms_target && (!have_occam_best || lambda > lambda_occam)) {
            have_occam_best = true;
            lambda_occam = lambda;
            y_occam = yy;
            m_occam = m;
            pred_occam = pred;
            occam_rms = rms_now;
            occam_phi_d = phi_d;
            occam_phi_m = phi_m;
          }
          auto restore_occam = [&]() {
            lambda = lambda_occam;
            m = m_occam;
            apply_y(y_occam);
            accepted_y = y_occam;
            accepted_pred = pred_occam;
            rms_now = occam_rms;
            phi_d = occam_phi_d;
            phi_m = occam_phi_m;
            occam_final_y = y_occam;
            finish_with_occam = true;
          };
          if (delta.restart) {
            if (rms_now > control.rms_target && have_occam_best) {
              restore_occam();
              ev.stop = true;
              ev.restart = false;
              reason = kStopOccam;
            } else if (lambda > lambda_min * (1.0 + 1.0e-12)) {
              lambda = delta.lambda;
              ev.restart = true;
              rms_at_lambda = rms_now;
              rms_since_lambda.clear();
              small_run = 0;
            } else {
              ev.stop = true;
              ev.restart = false;
              if (have_occam_best && lambda < lambda_occam * (1.0 - 1.0e-12)) {
                restore_occam();
                reason = kStopOccam;
              } else {
                reason = kStopDelta;
              }
            }
          } else if (delta.stop) {
            ev.stop = true;
            ev.restart = false;
            if (have_occam_best && lambda < lambda_occam * (1.0 - 1.0e-12)) {
              restore_occam();
              reason = kStopOccam;
            } else {
              reason = kStopDelta;
            }
          }
        } else if (smooth_model && !control.occam) {
          // Continue cooling on plateau down to lambda_min even after crossing rms_target.
          if (delta.restart) {
            lambda = delta.lambda;
            ev.restart = true;
            rms_at_lambda = rms_now;
            rms_since_lambda.clear();
            small_run = 0;
          } else if (delta.stop) {
            ev.stop = true;
            reason = kStopDelta;
          }
        } else if (delta.restart && rms_now < control.rms_target) {
          ev.stop = true;
          ev.restart = false;
          reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
        } else if (delta.restart) {
          lambda = delta.lambda;
          ev.restart = true;
          rms_at_lambda = rms_now;
          rms_since_lambda.clear();
          small_run = 0;
        } else if (delta.stop) {
          ev.stop = true;
          reason = kStopDelta;
        }
      } else {
        LambdaDecision decision =
            apply_search_cool(control, lambda, have_lambda, rms_for_lambda, rms_prev, phi_seen, phi_prev);
        if (decision.restart) small_run = 0;
        lambda = decision.lambda;
        ev.restart = decision.restart;
        const StepWatch watch = watch_model_change(small_run, have_model, max_dlog);
        small_run = watch.run;
        LambdaDecision frozen = apply_frozen_cool(control, lambda, watch.stop, rms_now);
        if (frozen.restart) {
          lambda = frozen.lambda;
          ev.restart = true;
          small_run = 0;
        }
        if (watch.stop && !frozen.restart) {
          ev.stop = true;
          reason = kStopModel;
        }
      }
      have_lambda = true;
      rms_prev = rms_for_lambda;
      phi_prev = phi_d + lambda * phi_m;
      LogRow row;
      row.iter = static_cast<int>(rows.size());
      row.rms = rms_now;
      row.lambda = lambda;
      row.phi_d = phi_d;
      row.phi_m = phi_m;
      row.dlog = max_dlog;
      row.anchor = anchored;
      rows.push_back(row);
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - inv_t0).count();
      std::fprintf(stderr, "iter %d rms %.6g phi_m %.6g lambda %.6g dlog %.3g t %.1f\n", row.iter, rms_now, phi_m,
                   lambda, max_dlog, elapsed);
      std::fflush(stderr);
      m_prev = m;
      have_model = true;
      accepted_pred = pred;
      accepted_y = yy;
      have_eval = true;
      if (finish_with_occam && ev.stop) accepted_y = occam_final_y;
    } else if (const char* tr = std::getenv("INV2D_TRACE")) {
      if (tr[0] == '1') {
        double max_dlog = 0;
        if (have_model) {
          for (int i = 0; i < ne; ++i)
            max_dlog = std::max(max_dlog, std::abs(m[static_cast<size_t>(i)] - m_prev[static_cast<size_t>(i)]));
        }
        const double rms_now = std::sqrt(phi_d / static_cast<double>(data.size()));
        std::fprintf(stderr, "trial rms %.6g phi_m %.6g phi %.6g dlog %.3g\n", rms_now, phi_m,
                     phi_d + lambda * phi_m, max_dlog);
        std::fflush(stderr);
      }
    }
    ev.phi = phi_d + lambda * phi_m;
    ev.lambda = lambda;
    ev.have_lambda = true;
    if (!with_gradient) return ev;
    ev.grad.assign(static_cast<size_t>(ne), 0.0);
    ev.grad_data.assign(static_cast<size_t>(ne), 0.0);
    ev.grad_model.assign(static_cast<size_t>(ne), 0.0);
    double gd2 = 0, gm2 = 0, gd_inf = 0, gm_inf = 0;
    std::vector<double> model_chain(static_cast<size_t>(ne));
    int gd_at = 0;
    for (int i = 0; i < ne; ++i) {
      const int id = full[static_cast<size_t>(i)];
      const double rho = mesh.rho[static_cast<size_t>(id)];
      const double yy_i = yy[static_cast<size_t>(i)];
      const double chain = log10_coordinates ? 1. : dm_dy(yy_i, rho, control.rho_min, control.rho_max);
      model_chain[static_cast<size_t>(i)] = chain;
      const double gd = dphi_dy[static_cast<size_t>(id)];
      const double gm_raw = hm[static_cast<size_t>(i)] * chain;
      const double gm = lambda * gm_raw;
      ev.grad_data[static_cast<size_t>(i)] = gd;
      ev.grad_model[static_cast<size_t>(i)] = gm_raw;
      ev.grad[static_cast<size_t>(i)] = gd + gm;
      gd2 += gd * gd;
      gm2 += gm * gm;
      if (std::abs(gd) > gd_inf) {
        gd_inf = std::abs(gd);
        gd_at = id;
      }
      gm_inf = std::max(gm_inf, std::abs(gm));
      if (!std::isfinite(ev.grad[static_cast<size_t>(i)])) throw std::runtime_error("gradient is non-finite");
    }
    if (control.adaptive) {
      search_hessian = pullback_hessian(H, model_chain);
      if (control.discrepancy_continuation)
        for (int i=0;i<ne;++i)
          data_diag[i]=initial_raw_data_diagonal[i]*model_chain[i]*model_chain[i];
      // Initial auto-lambda calibration follows this probe, which itself is independent of lambda.
      if (want_diag) adaptive_diag_lambda = lambda;
    }
    if (!control.adaptive && (control.algorithm == "rodi" || control.algorithm == "modem" || control.algorithm == "lbfgs") &&
        new_iteration && gamma_abs < 0.0 && (phi_d > 0.0 || control.adaptive) && hmax > 0.0 &&
        std::getenv("INV2D_GAMMA_REL") == nullptr) {
      // Scale gamma to data curvature; 1e-6*diag would turn (lambda*H + gamma*I)^{-1} into an over-smooth kernel.
      gamma_abs = std::max(1e-6 * hmax, gd2 / (2.0 * phi_d));
      std::fprintf(stderr, "%s gamma %.6g\n", control.algorithm.c_str(), gamma_abs);
      std::fflush(stderr);
    }
    if (!control.adaptive && want_diag && diag_median > 0.0 && gamma_abs > 0.0 && data_diag.size() == static_cast<size_t>(ne)) {
      const double scale = gamma_abs / diag_median;
      const double lo = gamma_abs / 100.0;
      const double hi = gamma_abs * 100.0;
      int lo_n = 0, hi_n = 0;
      for (int i = 0; i < ne; ++i) {
        double d = data_diag[static_cast<size_t>(i)] * scale;
        if (d < lo) {
          d = lo;
          ++lo_n;
        } else if (d > hi) {
          d = hi;
          ++hi_n;
        }
        if (!std::isfinite(d)) throw std::runtime_error("data curvature is non-finite");
        data_diag[static_cast<size_t>(i)] = d;
      }
      std::fprintf(stderr, "diag scale %.6g clip lo %d hi %d\n", scale, lo_n, hi_n);
      std::fflush(stderr);
    } else if (!control.adaptive && want_diag) {
      data_diag.clear();
    }
    if (const char* tr = std::getenv("INV2D_TRACE")) {
      if (tr[0] == '1' && new_iteration) {
        std::fprintf(stderr,
                     "grad |gd| %.6g |gm| %.6g gd_inf %.6g at y %.6g z %.6g gm_inf %.6g phid %.6g lam*phim %.6g\n",
                     std::sqrt(gd2), std::sqrt(gm2), gd_inf, mesh.y[static_cast<size_t>(gd_at)],
                     mesh.z[static_cast<size_t>(gd_at)], gm_inf, phi_d, lambda * phi_m);
        std::fflush(stderr);
      }
    }
    if (control.adaptive && new_iteration) {
      optimality_evaluated = true;
      auto projected_total=ev.grad;
      auto weighted_model=ev.grad_model;
      if (log10_coordinates) {
        std::vector<double> bound_rho(ne);
        for (int i=0;i<ne;++i) {
          bound_rho[i]=mesh.rho[full[i]];
          weighted_model[i]*=lambda;
        }
        project_box_covectors(bound_rho,control.rho_min,control.rho_max,projected_total,weighted_model);
      }
      const double total_g2 = dot(projected_total, projected_total);
      const double objective_reference = control.data_exact ? numeric_data_phi :
          static_cast<double>(data.size())*control.rms_target*control.rms_target;
      if (adaptive_initial_gradient_energy < 0.0) {
        adaptive_initial_gradient_energy = std::max(total_g2, std::max(gd2, gm2));
        adaptive_initial_objective_reference = std::max(ev.phi, objective_reference);
      }
      double metric = relative_data_metric(total_g2, adaptive_initial_gradient_energy,
          adaptive_initial_objective_reference, adaptive_initial_objective_reference);
      double attribution_total = total_g2, attribution_model = gm2;
      if(regularizer_dual_cooling) {
        if(raw_log10_gradient.size()!=mesh.y.size())throw std::runtime_error("raw log10 gradient size");
        std::vector<double> raw_total(ne),weighted_model(ne),bound_rho(ne);
        for(int i=0;i<ne;++i) {
          int id=full[i];weighted_model[i]=lambda*hm[i];raw_total[i]=raw_log10_gradient[id]+weighted_model[i];
          bound_rho[i]=mesh.rho[id];
        }
        const bool active=project_box_covectors(bound_rho,control.rho_min,control.rho_max,raw_total,weighted_model);
        attribution_total=handoff_dual->energy(raw_total);
        attribution_model=active?handoff_dual->energy(weighted_model):2*lambda*lambda*phi_m;
        if(stationarity_reference_energy<0) {
          stationarity_reference_energy=attribution_total;
          stationarity_reference_objective=std::max(ev.phi,objective_reference);
        }
        metric=relative_data_metric(attribution_total,stationarity_reference_energy,
                                    stationarity_reference_objective,stationarity_reference_objective);
      }
      if (!std::isfinite(metric) || metric < 0.0) throw std::runtime_error("optimality metric is negative or non-finite");
      // Exact zero gradient is already stationary; otherwise also check actual objective change.
      const bool zero_gradient = metric == 0.0;
      const double previous = zero_gradient ? ev.phi : adaptive_previous_phi;
      double data_metric = 0.0;
      if (adaptive_initial_data_g2 < 0.0) adaptive_initial_data_g2 = gd2;
      if (control.data_exact) {
        data_metric = relative_data_metric(gd2, adaptive_initial_data_g2, adaptive_data_reference, numeric_data_phi);
        // Stopping metric is scaled by initial level gradient energy, independent of preconditioner.
      }
      // If an accepted step's data improvement falls below residual noise level,
      // use the gradient criterion to decide whether to continue at this lambda.
      const double noise_fluctuation =
          std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
      const bool data_progress_limited=control.discrepancy_continuation && rows.size()>1 &&
          rows[rows.size()-2].phi_d-phi_d <= noise_fluctuation;
      bool model_tradeoff=false;
      if (data_progress_limited) {
        const auto& prev=rows[rows.size()-2];
        if (rows.size()>2) {
          const auto& earlier=rows[rows.size()-3];
          model_tradeoff=earlier.lambda==lambda && earlier.phi_d-prev.phi_d<=noise_fluctuation &&
              discrepancy_tradeoff(prev.phi_d,phi_d,prev.phi_m,phi_m,lambda,noise_fluctuation);
        }
        std::vector<double> dual;
        preconditioner(projected_total,dual);
        attribution_total=dot(projected_total,dual);
        preconditioner(weighted_model,dual);
        attribution_model=dot(weighted_model,dual);
        if (const char* trace=std::getenv("INV2D_TRACE")) {
          if (trace[0]=='1')
            std::fprintf(stderr,"continuation dual total %.9g model %.9g tradeoff %d\n",
                         attribution_total,attribution_model,model_tradeoff);
        }
      }
      const AdaptiveDecision decision = control.data_exact ? adaptive_exact_regularization(
          lambda, phi_d, phi_m, phi_unit, static_cast<int>(data.size()), numeric_data_phi,
          metric, data_metric, previous, adaptive_have_previous || zero_gradient, total_g2, gm2, adaptive_data_reference) : adaptive_regularization(
          lambda, phi_d, phi_m, phi_unit, static_cast<int>(data.size()), control.rms_target,
          metric, previous, adaptive_have_previous || zero_gradient, attribution_total, attribution_model,
          control.solve_before_refine, data_progress_limited, model_tradeoff, control.discrepancy_handoff);
      adaptive_final_stationary = decision.stationary;
      const char* action = decision.restart ? "cool" : decision.stop ? (control.data_exact ? "converged" : "target") :
                           decision.unresolved_stationary ? "unresolved_stationary" :
                           decision.inner_required ? "inner" : decision.exhausted ? "exhausted" : "continue";
      const int iter = rows.back().iter;
      optimality << iter << " " << lambda << " " << ev.phi << " " << decision.decrement << " "
                 << decision.relative_change << " " << (decision.stationary ? 1 : 0) << " " << action
                 << " " << decision.data_decrement << "\n";
      optimality.flush();
      std::fprintf(stderr, "adaptive iter %d q %.6g qdata %.6g change %.6g stationary %d %s\n", iter,
                   decision.decrement, decision.data_decrement, decision.relative_change, decision.stationary ? 1 : 0, action);
      std::fflush(stderr);
      adaptive_previous_phi = ev.phi;
      adaptive_have_previous = true;
      if (decision.unresolved_stationary)
        throw std::runtime_error("total and model gradients vanish at stationary point before reaching target misfit");
      if (decision.exhausted) throw std::runtime_error("adaptive lambda reached numerical floor before target misfit");
      if (decision.stop) {
        ev.stop = true;
        reason = control.data_exact ? "adaptive noise-free: total and data first-order checks satisfied" : (control.solve_before_refine ? kStopAdaptiveJoint : kStopAdaptive);
      } else if (decision.restart) {
        path_cooling_ready=profiled_path;
        if (!decision.stationary) ++early_cooling_steps;
        adaptive_final_stationary = false;  // No stationarity evidence yet at the new lambda.
        const double old_lambda = lambda;
        lambda = decision.lambda;
        ev.lambda = lambda;
        ev.restart = true;
        ev.phi = phi_d + lambda * phi_m;
        for (int i = 0; i < ne; ++i)
          ev.grad[static_cast<size_t>(i)] = ev.grad_data[static_cast<size_t>(i)] +
              lambda * ev.grad_model[static_cast<size_t>(i)];
        rows.back().lambda = lambda;  // Record the actual objective passed to the optimizer.
        // New objective at current model is known; compare next accepted step against this baseline
        // without requiring a second drop before checking stationarity.
        adaptive_previous_phi = ev.phi;
        adaptive_have_previous = true;
        // Standard search updates GN diagonal per stage; fast continuation reuses initial data diagonal.
        if (!control.discrepancy_continuation) {
          std::vector<double> refreshed_gradient, refreshed_nodes;
          double refreshed_phi = 0;
          const int rc = run_data(yy, true, refreshed_gradient, refreshed_phi, nullptr,
                                  diag_probes, &refreshed_nodes, false, nullptr, nullptr,
                                  control.probe_covariance_search ? &raw_node_probes : nullptr);
          if (rc != 0) throw std::runtime_error(error.empty() ? "failed to refresh post-cooling data curvature" : error);
          if(control.probe_covariance_search)store_raw_probes(raw_node_probes);
          if (refreshed_nodes.size() != mesh.y.size()) throw std::runtime_error("post-cooling data curvature size mismatch");
          for (int i = 0; i < ne; ++i) {
            const double d = refreshed_nodes[static_cast<size_t>(full[static_cast<size_t>(i)])];
            if (!std::isfinite(d) || d < 0) throw std::runtime_error("post-cooling data curvature is negative or non-finite");
            data_diag[static_cast<size_t>(i)] = d;
          }
          actual_probe_refresh=true;
          adaptive_diag_at = rows.size()-1;
          adaptive_diag_lambda = lambda;
        }
        std::fprintf(stderr, "adaptive cool %.15g -> %.15g rms %.9g\n", old_lambda, lambda,
                     std::sqrt(phi_d / static_cast<double>(data.size())));
      }
    }
    if(control.solve_before_refine && new_iteration) {
      if(control.probe_covariance_search)adaptive_probe_metric=probe_gn_preconditioner(H,lambda,adaptive_raw_probe_columns,model_chain,&adaptive_probe_floor);
      if(actual_probe_refresh) {
        // Only accepted points, synchronized with the existing curvature refresh.
        const std::string checkpoint=control.output_dir+"/accepted_model.mesh";
        if(!write_mesh(checkpoint+".tmp",mesh,error)||std::rename((checkpoint+".tmp").c_str(),checkpoint.c_str())!=0)
          throw std::runtime_error("cannot write accepted checkpoint");
        std::ofstream certificate(control.output_dir+"/accepted_checkpoint.json.tmp");
        certificate<<std::setprecision(17)<<"{\"accepted\":true,\"converged\":false,\"iteration\":"<<rows.back().iter
                   <<",\"rms\":"<<rows.back().rms<<",\"lambda\":"<<lambda<<",\"phi_m\":"<<phi_m
                   <<",\"probe_refreshes\":"<<probe_refresh_calls
                   <<",\"stationarity_reference_energy\":"<<stationarity_reference_energy
                   <<",\"stationarity_reference_objective\":"<<stationarity_reference_objective
                   <<",\"stopping_metric\":\"global_initial_h1_dual_projected_raw_m\""
                   <<",\"data_evaluation_calls\":"<<data_evaluation_calls
                   <<",\"data_with_gradient_calls\":"<<data_with_gradient_calls<<"}\n";
        certificate.close();
        if(!certificate||std::rename((control.output_dir+"/accepted_checkpoint.json.tmp").c_str(),(control.output_dir+"/accepted_checkpoint.json").c_str())!=0)
          throw std::runtime_error("cannot write accepted checkpoint certificate");
      }
    }
    return ev;
  };
  preconditioner = [&](const std::vector<double>& g, std::vector<double>& p) {
    if (control.adaptive) {
      if(control.probe_covariance_search) {
        if(!adaptive_probe_metric)throw std::runtime_error("adaptive probe metric is not ready");
        p=adaptive_probe_metric->solve(g);return;
      }
      if (data_diag.size() != static_cast<size_t>(ne))
        throw std::runtime_error("adaptive Gauss-Newton data diagonal not initialized");
      if (std::all_of(g.begin(), g.end(), [](double v) { return v == 0.0; })) {
        p.assign(g.size(), 0.0);
        return;
      }
      if (fixed_coarse_metric) {
        // In log coordinates, H and initial GN diagonal stay fixed; only the RHS changes within a stage.
        if (!factored_search_metric || factored_search_lambda!=lambda) {
          const auto diagonal=stabilized_data_diagonal(data_diag,search_hessian,lambda);
          factored_search_metric.reset(new FactoredModelPreconditioner(search_hessian,lambda,diagonal));
          if (background) {
            factored_search_metric->solve(background->column(), inverse_background);
            inverse_background_scale = background->inverse_scale(lambda, diagonal, inverse_background);
          }
          factored_search_lambda=lambda;
          ++search_metric_factorizations;
        }
        factored_search_metric->solve(g,p);
        if (background) background->correct_metric_solution(inverse_background, inverse_background_scale, p);
        ++search_metric_solves;
      } else {
        const auto diagonal=stabilized_data_diagonal(data_diag,search_hessian,lambda);
        precondition(search_hessian,lambda,g,p,diagonal);
      }
      return;
    }
    if (const char* mode = std::getenv("INV2D_PRECOND")) {
      if (std::string(mode) == "identity") {
        p = g;
        return;
      }
    }
    try {
      if (data_diag.size() == static_cast<size_t>(ne)) precondition(H, lambda, g, p, data_diag);
      else precondition(H, lambda, g, p, gamma_abs);
    } catch (const std::exception&) {
      throw std::runtime_error("preconditioner solve failed");
    }
    const char* tr = std::getenv("INV2D_TRACE");
    const char* deflate_pre = std::getenv("INV2D_DEFLATE_PRE");
    if ((tr != nullptr && tr[0] == '1') || (deflate_pre != nullptr && deflate_pre[0] == '1')) {
      std::vector<double> curve = p;
      deflate_linear(earth.y, earth.z, curve);
      if (tr != nullptr && tr[0] == '1') {
        double pn = 0, cn = 0;
        int im = 0;
        double pinf = 0;
        for (int i = 0; i < ne; ++i) {
          pn += p[static_cast<size_t>(i)] * p[static_cast<size_t>(i)];
          cn += curve[static_cast<size_t>(i)] * curve[static_cast<size_t>(i)];
          if (std::abs(p[static_cast<size_t>(i)]) > pinf) {
            pinf = std::abs(p[static_cast<size_t>(i)]);
            im = i;
          }
        }
        const int id = full[static_cast<size_t>(im)];
        std::fprintf(stderr, "p-linear |p| %.6g |curve| %.6g frac %.3f peak y %.6g z %.6g\n", std::sqrt(pn),
                     std::sqrt(cn), pn > 0.0 ? std::sqrt(cn / pn) : 0.0, mesh.y[static_cast<size_t>(id)],
                     mesh.z[static_cast<size_t>(id)]);
        std::fflush(stderr);
      }
      if (deflate_pre != nullptr && deflate_pre[0] == '1') p.swap(curve);
    }
  };

  Curvature gn_curvature = [&](const std::vector<double>& yy, const std::vector<double>& dir) {
    apply_y(yy);
    auto model_curv = [&]() {
      std::vector<double> vm(static_cast<size_t>(ne));
      for (int i = 0; i < ne; ++i) {
        const int id = full[static_cast<size_t>(i)];
        vm[static_cast<size_t>(i)] = dm_dy(yy[static_cast<size_t>(i)], mesh.rho[static_cast<size_t>(id)],
                                           control.rho_min, control.rho_max) *
                                    dir[static_cast<size_t>(i)];
      }
      if (!total_variation && !gradient_support && !smooth_model && !nonlinear_ps_model) deflate_linear(earth.y, earth.z, vm);
      std::vector<double> hv;
      if (nonlinear_ps_model) {
        // Callback may run at arbitrary trial points; never reuse a nonlinear Hessian from another point.
        std::vector<double> point_m(static_cast<size_t>(ne)), unused_gradient;
        for(int i=0;i<ne;++i)
          point_m[static_cast<size_t>(i)]=std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
        double unused_phi=0;
        ModelHessian point_hessian;
        if (ps_model) ps_regularizer->evaluate(point_m,prior,ps_penalty,unused_phi,unused_gradient,point_hessian);
        else assemble_anchored_soft_l1(earth,point_m,prior,survey.length_m,control.weight_y,control.weight_z,
                                      unused_phi,unused_gradient,point_hessian);
        hessian_times(point_hessian,vm,hv);
      } else hessian_times(H, vm, hv);
      return lambda * dot(vm, hv);
    };
    std::vector<Prediction> base;
    bool same = cache.valid && cache.y.size() == yy.size();
    if (same) {
      for (size_t i = 0; i < yy.size(); ++i) {
        if (yy[i] != cache.y[i]) {
          same = false;
          break;
        }
      }
    }
    if (same) base = cache.pred;
    if (base.empty()) {
      apply_y(yy);
      std::vector<double> unused;
      double phi = 0;
      std::vector<Prediction> pred;
      const int rc = run_data(yy, false, unused, phi, &pred);
      if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
      base = pred;
    }
    double step = 0;
    for (int i = 0; i < ne; ++i) {
      const int id = full[static_cast<size_t>(i)];
      const double chain = dm_dy(yy[static_cast<size_t>(i)], mesh.rho[static_cast<size_t>(id)], control.rho_min,
                                 control.rho_max);
      step = std::max(step, std::abs(dir[static_cast<size_t>(i)] * chain));
    }
    double curv_d = 0;
    if (step > 0.0) {
      const double eps = 1.0e-3 / step;
      std::vector<double> yp = yy;
      for (size_t i = 0; i < yp.size(); ++i) yp[i] += eps * dir[i];
      apply_y(yp);
      std::vector<double> unused;
      double phi = 0;
      std::vector<Prediction> pert;
      const int rc = run_data(yp, false, unused, phi, &pert);
      apply_y(yy);
      if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
      for (size_t d = 0; d < data.size(); ++d) {
        double df = datum_value(pert, data[d]) - datum_value(base, data[d]);
        if (data[d].q == Quantity::PhaseTe || data[d].q == Quantity::PhaseTm) {
          if (df > 90.0) df -= 180.0;
          else if (df <= -90.0) df += 180.0;
        }
        df /= eps;
        curv_d += (df / data[d].sigma) * (df / data[d].sigma);
      }
      curv_d *= 2.0;
    }
    return curv_d + model_curv();
  };

  OptimizeOptions options;
  if (background && (control.coarse_update=="control" || profiled_path)) {
    options.projected_startup_curvature = [&](const auto& point, const auto& direction) {
      apply_y(point);
      const auto model=continuation_model();
      std::vector<double> lifted(model.size(),0.), image, hd;
      for (int i=0;i<ne;++i) lifted[full[i]]=direction[i];
      auto& session=retained_session();
      const auto before=session.jvp_calls();
      const int rc=session.jvp(model,lifted,image,error);
      search_jvp_calls+=session.jvp_calls()-before;
      if (rc) {
        std::fprintf(stderr,"Coarse initial-step tangent fallback: %s\n",error.c_str());
        error.clear();
        return 0.;
      }
      model_product(direction,hd);
      const double result=2.*dot(image,image)+lambda*dot(direction,hd);
      std::fprintf(stderr,"projected startup directional curvature %.15g\n",result);
      return result;
    };
  }
  if (profiled_path) {
    options.continuation_update = [&](const auto& point,const Eval& ev) {
      using Vector=std::vector<double>;
      const double target=data.size()*control.rms_target*control.rms_target;
      const double gap=rows.back().phi_d-target;
      const double fluctuation=std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
      if (!path_cooling_ready || rows.size()<3 || !(gap>fluctuation && gap<=next_path_gap))
        return ContinuationStep{};
      next_path_gap=.5*gap;
      ++path_profiles;
      apply_y(point);
      const auto at=continuation_model();
      auto& session=retained_session();
      double data_value=0.;
      Vector residual,unused;
      std::vector<Prediction> predictions;
      const auto first_forward=session.full_forward_calls();
      const int status=session.evaluate(at,false,data_value,unused,residual,predictions,error);
      data_evaluation_calls+=session.full_forward_calls()-first_forward;
      auto report_fallback = [&] {
        std::fprintf(stderr,"Coarse discrepancy continuation fallback: %s\n",error.c_str());
        error.clear();
      };
      if (status) {
        report_fallback();
        return ContinuationStep{};
      }
      Vector lower(ne),upper(ne);
      for (int i=0;i<ne;++i) {
        lower[i]=std::max(-1.,log_min-point[i]);
        upper[i]=std::min(1.,log_max-point[i]);
      }
      std::vector<Vector> basis,images,metric;
      bool tangent_failed=false;
      auto append = [&](const Vector& covector) {
        Vector axis;
        preconditioner(covector,axis);
        for (int i=0;i<ne;++i)
          if ((lower[i]==0. && axis[i]<0.) || (upper[i]==0. && axis[i]>0.)) axis[i]=0.;
        const double original=dot(axis,axis);
        regional_basis_detail::remove_span(axis,basis);
        const double length=dot(axis,axis);
        if (!regional_basis_detail::independent(length,original)) return false;
        for (double& x:axis) x/=std::sqrt(length);
        Vector lift(at.size(),0.),image,model_image;
        for (int i=0;i<ne;++i) lift[full[i]]=axis[i];
        const auto before=session.jvp_calls();
        const int tangent_status=session.jvp(at,lift,image,error);
        search_jvp_calls+=session.jvp_calls()-before;
        if (tangent_status) {
          tangent_failed=true;
          report_fallback();
          return false;
        }
        model_product(axis,model_image);
        basis.push_back(std::move(axis));
        images.push_back(std::move(image));
        metric.push_back(std::move(model_image));
        return true;
      };
      Vector axis=ev.grad_data;
      for (double& x:axis) x=-x;
      append(axis);
      if (tangent_failed) return ContinuationStep{};
      axis=ev.grad_model;
      for (double& x:axis) x=-x;
      append(axis);
      if (tangent_failed) return ContinuationStep{};
      const double desired=target+.5*(data_value-target);
      const auto budget=static_cast<std::size_t>(curvature_probe_count(ne));
      Vector step;
      double next_lambda=0.;
      while (!basis.empty()) {
        Vector unfit;
        step=closest_discrepancy_step(basis,images,metric,residual,lower,upper,desired,
                                      &ev.grad_model,&unfit,&next_lambda);
        if (!step.empty() || unfit.empty() || basis.size()>=budget) break;
        Vector raw;
        const auto before=session.adjoint_calls();
        const int adjoint_status=session.vjp(at,unfit,raw,error);
        search_adjoint_calls+=session.adjoint_calls()-before;
        if (adjoint_status) {
          report_fallback();
          return ContinuationStep{};
        }
        for (int i=0;i<ne;++i) axis[i]=-raw[full[i]];
        if (!append(axis)) break;
      }
      const double floor=std::numeric_limits<double>::epsilon()*target/phi_unit;
      if (step.empty() || !(next_lambda>=floor && next_lambda<lambda)) return ContinuationStep{};
      Vector model=point,hd;
      for (int i=0;i<ne;++i) {
        model[i]=projected_box_step(point[i],step[i],1.,log_min,log_max);
        step[i]=model[i]-point[i];
      }
      const double model_linear=dot(ev.grad_model,step);
      const double slope=dot(ev.grad_data,step)+next_lambda*model_linear;
      if (!(slope<0.)) return ContinuationStep{};
      model_product(step,hd);
      const double model_change=model_linear+.5*dot(step,hd);
      apply_y(model);
      double trial_value=0.;
      ++path_trials;
      const int rc=run_data(model,false,unused,trial_value,&predictions);
      const bool accepted=!rc && trial_value<=data_value-.5*(data_value-desired) &&
          (trial_value-data_value)+next_lambda*model_change<=1.e-4*slope;
      std::fprintf(stderr,"profiled path iter %d basis %zu lambda %.12g -> %.12g data %.12g -> %.12g predicted %.12g accepted %d\n",
                   rows.back().iter,basis.size(),lambda,next_lambda,data_value,trial_value,desired,accepted);
      if (!accepted) {
        apply_y(point);
        if (rc) report_fallback();
        return ContinuationStep{};
      }
      cache.y=model;
      cache.phi_d=trial_value;
      cache.pred=std::move(predictions);
      cache.with_gradient=false;
      cache.valid=true;
      lambda=next_lambda;
      adaptive_previous_phi=data_value+lambda*rows.back().phi_m;
      ++path_accepts;
      return ContinuationStep{std::move(model),lambda};
    };
  }
  RecycledSubspace recycled(curvature_probe_count(ne));
  std::vector<std::pair<std::size_t,double>> phase_half_periods;
  if (recycle) for (std::size_t i=0;i<data.size();++i)
    if (data[i].q==Quantity::PhaseTe || data[i].q==Quantity::PhaseTm)
      phase_half_periods.emplace_back(i,90./data[i].sigma);
  if (background) {
    std::vector<std::size_t> frequency_index;
    frequency_index.reserve(data.size());
    for (const auto& datum : data) {
      const auto frequency = std::lower_bound(freqs.begin(), freqs.end(), datum.freq_hz);
      frequency_index.push_back(static_cast<std::size_t>(frequency - freqs.begin()));
    }
    auto correction = [&, frequency_index](const auto& point, const Eval& ev,
                        const auto& direction, int iteration, const Preconditioner& cg_inverse) {
      using Vector = std::vector<double>;
      const bool initial_gn = iteration==0 && (efficient_gncg || gn_start_krylov);
      const bool current_step = current_update || full_gncg || initial_gn || recycle;
      if (!current_step && !krylov_update && !iterative_gncg && !use_regions && !use_bands &&
          (ev.restart || ev.lambda != rows.front().lambda))
        return Vector{};
      Vector lower(ne), upper(ne);
      for (int i = 0; i < ne; ++i) {
        lower[i] = std::max(-1., log_min - point[i]);
        upper[i] = std::min(1., log_max - point[i]);
      }
      apply_y(point);
      const auto model = continuation_model();
      auto& session = retained_session();
      const auto weights = current_step ? std::vector<int>(freqs.size(), 1) :
                                          paired_frequency_weights(freqs.size(), iteration % 2 != 0);
      const auto subset = std::count_if(weights.begin(), weights.end(), [](int value) { return value > 0; });
      const double target=data.size()*control.rms_target*control.rms_target;
      const double gap=std::max(0.,rows.back().phi_d-target);
      const bool revisit=ev.lambda!=revisit_lambda || gap<=revisit_gap;
      const double fluctuation=std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
      const double previous_progress=rows.size()>1 ? rows[rows.size()-2].phi_d-rows.back().phi_d : 0.;
      const bool close_to_target=gap<=std::max(previous_progress,fluctuation);
      // The allowance is one full set of frequency tangents per completed
      // full survey. Charge enrichment only, using operator calls, not time.
      const auto profile_frequency_count=amplitude_test ? freqs.size() : subset;
      const bool funded=guarded && revisit && (!amplitude_test || (close_to_target && !amplitude_profile_checks)) &&
          enrichment_frequency_work+profile_frequency_count*(regions->background_count()+active_details.size()+6)
          <=data_evaluation_calls*freqs.size();
      auto apply_tangent = [&](const Vector& d,bool full_survey) {
        Vector lifted(model.size(), 0.), image;
        for (int i = 0; i < ne; ++i) lifted[full[i]] = d[i];
        const auto before = session.jvp_calls();
        const auto started=Clock::now();
        const int rc = full_survey ? session.jvp(model, lifted, image, error) :
                                      session.jvp_selected(model, lifted, weights, image, error);
        const auto count = session.jvp_calls() - before;
        if (control.coarse_update!="control" && count) {
          coarse_tangent_seconds+=std::chrono::duration<double>(Clock::now()-started).count();
          timed_tangents+=count;
        }
        search_jvp_calls += count;
        spectral_tangents += count;
        spectral_frequency_products += count * (full_survey ? freqs.size() : subset);
        if (rc) throw std::runtime_error(error);
        return image;
      };
      auto native_tangent = [&](const Vector& d) {return apply_tangent(d,current_step);};
      adaptive_coarse_detail::TangentCache<decltype(native_tangent)> images(native_tangent,data.size());
      auto tangent=[&](const Vector& d) {return funded && !amplitude_test ? images.image(d) : native_tangent(d);};
      auto data_adjoint = [&](const Vector& w) {
        Vector raw, earth_nodes(ne);
        const auto before = session.adjoint_calls();
        const int rc = session.vjp(model, w, raw, error);
        const auto count = session.adjoint_calls() - before;
        search_adjoint_calls += count;
        spectral_adjoints += count;
        if (rc) throw std::runtime_error(error);
        for (int i = 0; i < ne; ++i) earth_nodes[i] = raw[full[i]];
        return earth_nodes;
      };
      auto normal = [&](const Vector& d) {
        Vector w = tangent(d), hd;
        for (std::size_t i = 0; i < w.size(); ++i) w[i] *= weights[frequency_index[i]];
        const auto raw = data_adjoint(w);
        model_product(d, hd);
        for (int i = 0; i < ne; ++i) hd[i] = ev.lambda * hd[i] + 2. * raw[i];
        return hd;
      };
      auto curvature = [&](const Vector& d) {
        const auto j = tangent(d);
        double sum = 0.;
        for (std::size_t i = 0; i < j.size(); ++i) sum += weights[frequency_index[i]] * j[i] * j[i];
        Vector hd;
        model_product(d, hd);
        return 2. * sum + ev.lambda * dot(d, hd);
      };
      auto inverse = [&](const Vector& rhs) {
        Vector result;
        preconditioner(rhs, result);
        return result;
      };
      if (recycle) {
        // Called only at accepted base points; reads residuals from retained factors with no extra forward solve.
        double value=0.;
        Vector unused,residual;
        std::vector<Prediction> predictions;
        const auto before=session.full_forward_calls();
        if (session.evaluate(model,false,value,unused,residual,predictions,error))
          throw std::runtime_error(error);
        if (session.full_forward_calls()!=before)
          throw std::runtime_error("recycled subspace lost the accepted model factorization");
        recycled.observe(point,residual,ev.lambda,phase_half_periods);
        auto step=recycled.step(ev.grad,direction,lower,upper,ev.lambda,tangent,model_product);
        if (!step.empty()) ++current_proposals;
        return step;
      }
      if (iterative_gncg || initial_gn) {
        const auto before = session.full_forward_calls();
        const bool meter = efficient_gncg && iteration>=2;
        double base_cpu = 0.;
        if (n_forward_cpu && n_adjoint_cpu) base_cpu = forward_cpu/n_forward_cpu + adjoint_cpu/n_adjoint_cpu;
        else if (n_joint_cpu) base_cpu = joint_cpu/n_joint_cpu;
        double product_cpu=0., previous_efficiency=0.;
        auto product = [&](const Vector& d) {
          if (!meter) return normal(d);
          const auto start = std::clock();
          auto action = normal(d);
          product_cpu += static_cast<double>(std::clock()-start)/CLOCKS_PER_SEC;
          return action;
        };
        std::function<bool(double)> stop_after_reduction;
        if (meter && base_cpu>0.) stop_after_reduction = [&](double reduction) {
          const double efficiency = reduction/(base_cpu+product_cpu);
          const bool stop = efficiency<=previous_efficiency;
          previous_efficiency=efficiency;
          return stop;
        };
        auto trial = projected_gncg_direction(point, ev.grad, log_min, log_max, product, cg_inverse,
                                              stop_after_reduction);
        if (meter) {
          if (trial.stopped_by_cost) ++gn_cost_stops;
          std::fprintf(stderr,"gncg CPU budget iter %d base %.9g products %.9g predicted %.12g stopped %d\n",
                       iteration,base_cpu,product_cpu,trial.predicted_reduction,trial.stopped_by_cost);
        }
        if (session.full_forward_calls() != before)
          throw std::runtime_error("projected GNCG lost the accepted model factorization");
        std::fprintf(stderr, "coarse %s iter %d products %d relative_residual %.9g candidate %d\n",
                     control.coarse_update.c_str(), iteration, trial.products, trial.relative_residual,
                     !trial.step.empty());
        if (!trial.step.empty()) ++current_proposals;
        return trial.step;
      }
      if (current_step || krylov_update) {
        CoarseCorrection trial;
        if (krylov_update) {
          auto weight_image = [&](Vector image) {
            for (size_t i = 0; i < image.size(); ++i) image[i] *= std::sqrt(weights[frequency_index[i]]);
            return image;
          };
          auto forward_product = [&](const Vector& d) { return weight_image(tangent(d)); };
          auto adjoint_product = [&](const Vector& w) { return data_adjoint(weight_image(w)); };
          auto penalty = [&](const Vector& d) { Vector hd; model_product(d, hd); return hd; };
          trial = current_krylov_step(ev.grad, direction, lower, upper, ev.lambda,
                                      forward_product, adjoint_product, penalty, inverse);
        } else {
          trial = current_coarse_step(ev.grad, direction, lower, upper, normal, curvature, inverse);
        }
        if (!trial.delta.empty()) {
          ++current_proposals;
          std::fprintf(stderr, "coarse %s correction iter %d predicted %.12g ray %.12g\n",
                       krylov_update ? "paired-krylov" : "full-survey", iteration,
                       trial.predicted_reduction, trial.ray_reduction);
        }
        return trial.delta;
      }
      // Revisit an exhausted space when the discrepancy gap halves, or
      // immediately when cooling changes the quadratic being minimized.
      if ((use_bands || use_regions) && revisit && (!guarded || funded)) {
        if (ev.lambda!=revisit_lambda) revisit_gap=std::numeric_limits<double>::infinity();
        revisit_lambda=ev.lambda;
        double phi=0.;
        Vector raw,residual;
        std::vector<Prediction> predictions;
        const auto adjoints=session.adjoint_calls(), forwards=session.full_forward_calls();
        if (session.evaluate(model,use_bands,phi,raw,residual,predictions,error))
          throw std::runtime_error(error);
        search_adjoint_calls+=session.adjoint_calls()-adjoints;
        if (session.full_forward_calls()!=forwards)
          throw std::runtime_error("coarse subproblem lost the accepted model factorization");
        std::vector<Vector> covectors;
        if (use_bands) {
          for (const auto& block:session.gradient_frequency_bands()) {
            Vector g(ne);
            for (int i=0;i<ne;++i) g[i]=block.at(full[i]);
            covectors.push_back(std::move(g));
          }
        }
        Vector delta(ne);
        for (int i=0;i<ne;++i) delta[i]=point[i]-prior[i];
        auto weight_image=[&](Vector image) {
          for (size_t i=0;i<image.size();++i) image[i]*=std::sqrt(weights[frequency_index[i]]);
          return image;
        };
        auto weighted_tangent=[&](const Vector& d) {
          return amplitude_test ? apply_tangent(d,true) : weight_image(tangent(d));
        };
        auto model_action=[&](const Vector& d) { Vector h; model_product(d,h); return h; };
        const bool allow_detail=regions && (guarded || !detail_attempts || !timed_tangents ||
            (detail_attempts+1)*(regions->background_count()+active_details.size()+1)
              *coarse_tangent_seconds/timed_tangents<=coarse_forward_seconds);
        if (allow_detail) ++detail_attempts;
        CoarseCorrection incumbent;
        if (guarded && !ev.restart && ev.lambda==rows.front().lambda)
          incumbent=correct_coarse_direction(ev.grad,direction,lower,upper,normal,curvature,inverse);
        const auto before_enrichment=spectral_frequency_products;
        const double one_parameter=control.rms_target*control.rms_target*
            (amplitude_test ? 1 : *std::max_element(weights.begin(),weights.end()));
        const double gain_floor=amplitude_test ? fluctuation : one_parameter;
        pending_update=adaptive_coarse_update(ev.grad,ev.grad_data,delta,direction,
            guarded ? incumbent.delta : (iteration==2 ? pilot_direction : Vector{}),
            covectors,lower,upper,amplitude_test ? residual : weight_image(residual),
            regions.get(),active_details,ev.lambda,
            weighted_tangent,model_action,inverse,allow_detail,detail_offset,
            ProtectedRegionalUpdate{guarded,guarded ? gain_floor : 0.,amplitude_test ? target : -1.});
        if (amplitude_test) {
          ++amplitude_profile_checks;
          std::fprintf(stderr,"amplitude profile iter %d free %.12g zero %.12g target %.12g margin %.12g\n",
              iteration,pending_update.profile_free,pending_update.profile_zero,target,fluctuation);
          const auto record_profile=[&](const char* label,const Vector& step) {
            if(step.empty()) return;
            ForwardMesh witness=mesh;
            for(int i=0;i<ne;++i) witness.rho[full[i]]=std::pow(10.,point[i]+step[i]);
            if(!write_mesh(control.output_dir+"/amplitude-"+label+".mesh",witness,error))
              throw std::runtime_error(error);
          };
          record_profile("free",pending_update.profile_free_step);
          record_profile("zero",pending_update.profile_zero_step);
        }
        if (guarded) {
          enrichment_frequency_work+=spectral_frequency_products-before_enrichment;
          revisit_gap=.5*gap;
        }
        if (allow_detail) ++detail_offset;
        band_directions+=pending_update.band_columns;
        pending_joint=!pending_update.delta.empty();
        std::fprintf(stderr,"coarse %s iter %d columns %d bands %d predicted %.8g conditional %.8g\n",
            control.coarse_update.c_str(),iteration,pending_update.tangent_columns,
            pending_update.band_columns,pending_update.predicted_reduction,pending_update.conditional_gain);
        const bool qualified=!guarded || (pending_update.released!=std::numeric_limits<size_t>::max() &&
            pending_update.predicted_reduction>std::max(incumbent.predicted_reduction,incumbent.ray_reduction)+one_parameter);
        bool confirmed=true;
        if (amplitude_test && pending_joint && qualified) {
          const auto before=data_evaluation_calls;
          const auto displaced=[&](const Vector& step) {
            Vector trial=point;
            for(int i=0;i<ne;++i) trial[i]+=step[i];
            return trial;
          };
          const auto free=displaced(pending_update.profile_free_step);
          const auto zero=displaced(pending_update.profile_zero_step);
          Vector unused;
          double free_cost=std::numeric_limits<double>::infinity(), zero_cost=free_cost;
          double p4_free=free_cost,p4_zero=free_cost;
          apply_y(free);
          confirmed=!run_data(free,false,unused,free_cost,nullptr) && free_cost<=target;
          if(confirmed) {
            apply_y(zero);
            confirmed=!run_data(zero,false,unused,zero_cost,nullptr) && zero_cost>target+fluctuation;
          }
          if(confirmed) {
            auto verification_request=request;
            verification_request.work_dir+="_amplitude_p4";
            verification_request.element_orders.assign(mesh.attr.size(),4);
            confirmed=ensure_dir(verification_request.work_dir);
            if(confirmed) {
              // Verification shares the native solver library; close current session before opening a separate-order session
              // to avoid accessing invalidated factors after epoch change.
              continuation_session.reset();
              bands_enabled=false;
              {
                HP3DataSession verification(mesh,data,freqs,verification_request);
                auto check=[&](const Vector& trial,double& result) {
                  apply_y(trial);
                  Vector unused_gradient,residual;
                  std::vector<Prediction> predictions;
                  const auto previous=verification.full_forward_calls();
                  const int rc=verification.evaluate(continuation_model(),false,result,
                                                      unused_gradient,residual,predictions,error);
                  data_evaluation_calls+=verification.full_forward_calls()-previous;
                  if(rc) std::fprintf(stderr,"amplitude P4 verification failed: %s\n",error.c_str());
                  return rc==0;
                };
                confirmed=check(free,p4_free) && p4_free<=target &&
                          check(zero,p4_zero) && p4_zero>target+fluctuation;
              }
              // Normal path restores original-order gradients and band columns before continuing.
              apply_y(point);
              double restored=0.;
              if(run_data(point,true,unused,restored,nullptr)) throw std::runtime_error(error);
            }
          }
          apply_y(point);
          error.clear();
          amplitude_profile_forwards+=data_evaluation_calls-before;
          std::fprintf(stderr,"amplitude verification iter %d free %.12g zero %.12g p4_free %.12g p4_zero %.12g confirmed %d\n",
                       iteration,free_cost,zero_cost,p4_free,p4_zero,confirmed);
        }
        if (pending_joint && qualified && confirmed &&
            (!use_regions || pending_update.predicted_reduction>std::min(.5*gap,fluctuation))) {
          ++joint_proposals;
          return pending_update.delta;
        }
        pending_joint=false;
        if (guarded) return incumbent.delta;
        revisit_gap=.5*gap;
      }
      if (ev.restart || ev.lambda!=rows.front().lambda) return Vector{};
      try {
        auto trial = correct_coarse_direction(ev.grad, direction, lower, upper, normal, curvature, inverse);
        if (!trial.delta.empty())
          std::fprintf(stderr, "coarse current correction predicted %.12g ray %.12g\n",
                       trial.predicted_reduction, trial.ray_reduction);
        return trial.delta;
      } catch (const std::runtime_error& ex) {
        std::fprintf(stderr, "Coarse current-curvature correction fallback: %s\n", ex.what());
        error.clear();
        return Vector{};
      }
    };
    options.initial_projected_gncg = efficient_gncg || gn_start_krylov || recycle;
    if (iterative_gncg || gn_start_krylov || recycle) options.projected_gncg = correction;
    if (!iterative_gncg) options.coarse_correction = [correction](const auto& point, const Eval& ev,
                                                  const auto& direction, int iteration) {
      return correction(point, ev, direction, iteration, Preconditioner{});
    };
    if (current_update || krylov_update || iterative_gncg || recycle) {
      options.coarse_correction_outcome = [&](bool accepted) {
        if (accepted) ++current_accepts;
        else if (recycle) recycled.reject_trial();
      };
    }
    if (use_regions || use_bands) {
      options.retry_coarse_correction=[&]() {
        if (amplitude_test || !pending_joint || !pending_update.retry) return std::vector<double>{};
        auto retry=pending_update.retry();
        pending_update.released=retry.second ? pending_update.detail_candidate : std::numeric_limits<size_t>::max();
        if (guarded && !retry.second) return std::vector<double>{};
        if (!retry.first.empty() && retry.first!=pending_update.delta) {
          ++joint_retries;
          return retry.first;
        }
        return std::vector<double>{};
      };
      options.coarse_correction_outcome=[&](bool accepted) {
        if (accepted && pending_joint) {
          ++joint_accepts;
          if (pending_update.released!=std::numeric_limits<size_t>::max()) {
            active_details.push_back(pending_update.released);
            if (guarded) {
              auto v=background->center(regions->direction(pending_update.released));
              std::vector<double> hv;
              hessian_times(H,v,hv);
              amplitude_profile.add(v,hv);
              profile_changed=true;
            }
            detail_offset=0;
          }
        } else if (use_regions) ++region_rescues;
        pending_joint=false;
        pending_update=AdaptiveCoarseUpdate{};
      };
    }
    if (use_bands && !guarded) {
      options.startup_plane=[&](const auto& point,const Eval& ev,auto ordinary,auto gn) {
        using Vector=std::vector<double>;
        Vector lower(ne),upper(ne);
        for (int i=0;i<ne;++i) {
          lower[i]=std::max(-1.,log_min-point[i]);
          upper[i]=std::min(1.,log_max-point[i]);
          ordinary[i]=std::max(lower[i],std::min(upper[i],ordinary[i]));
          gn[i]=std::max(lower[i],std::min(upper[i],gn[i]));
        }
        apply_y(point);
        const auto model=continuation_model();
        auto& session=retained_session();
        auto image=[&](const Vector& d) {
          Vector lifted(model.size(),0.),j;
          for (int i=0;i<ne;++i) lifted[full[i]]=d[i];
          const auto before=session.jvp_calls();
          if (session.jvp(model,lifted,j,error)) throw std::runtime_error(error);
          search_jvp_calls+=session.jvp_calls()-before;
          return j;
        };
        const auto jl=image(ordinary),jg=image(gn);
        ++startup_planes;
        pilot_direction=joint_coarse_startup_step(ev.grad,lower,upper,ordinary,gn,
            jl,jg,ev.lambda,model_product);
        return pilot_direction;
      };
    }
  }
  options.max_iter = control.max_iter;
  options.unlimited_iterations = control.adaptive && !control.max_iter_explicit;
  options.budget_per_objective = control.adaptive;
  if (control.discrepancy_continuation) {
    options.lbfgs_history=static_cast<size_t>(curvature_probe_count(ne));
    options.lower=log_min;
    options.upper=log_max;
  }
  if (fixed_coarse_metric && algorithm == Algorithm::ModemLbfgs) {
    options.correction_metric = [&](const auto& rhs, auto& answer) {
      if (!correction_metric) correction_metric.reset(new SmoothDualMetric(H));
      correction_metric->solve(rhs, answer);
    };
    options.second_step_correction = [&](const auto& point, const Eval& ev,
                                         const Preconditioner& inverse) -> std::vector<double> {
      // Continue normally once the first step balances data and model terms at comparable scale.
      if (ev.lambda * rows.back().phi_m >= rows.back().phi_d) return {};
      apply_y(point);
      const auto full_model = continuation_model();
      auto& session = retained_session();
      std::vector<double> step(ne, 0.), residual(ne), z;
      std::vector<char> interior(ne);
      for (int i=0; i<ne; ++i) {
        interior[i] = point[i] > log_min && point[i] < log_max;
        residual[i] = interior[i] ? -ev.grad[i] : 0.;
      }
      const double initial_r2 = dot(residual, residual);
      if (!(initial_r2 > 0.) || !std::isfinite(initial_r2)) return {};
      auto apply_inverse = [&]() {
        try {
          inverse(residual, z);
        } catch (const std::exception& ex) {
          std::fprintf(stderr, "Coarse preconditioner fallback: %s\n", ex.what());
          return false;
        }
        for (int i=0; i<ne; ++i) if (!interior[i]) z[i] = 0.;
        return true;
      };
      if (!apply_inverse()) return {};
      auto direction = z;
      double rz = dot(residual, z);
      // Reuse current full-band factors with standard relative residual and CG iteration budget.
      constexpr double relative_tolerance = .1;
      constexpr int max_products = 10;
      constexpr int progress_check = max_products / 3;
      const double stop_r2 = (relative_tolerance * relative_tolerance) * initial_r2;
      double r2 = initial_r2;
      int products = 0;
      while (products < max_products && r2 > stop_r2 && rz > 0. && std::isfinite(rz)) {
        std::vector<double> full_direction(full_model.size(), 0.), data_direction, raw, hd;
        for (int i=0; i<ne; ++i) full_direction[full[i]] = direction[i];
        const auto j0 = session.jvp_calls(), a0 = session.adjoint_calls();
        int rc = session.jvp(full_model, full_direction, data_direction, error);
        if (!rc) rc = session.vjp(full_model, data_direction, raw, error);
        search_jvp_calls += session.jvp_calls() - j0;
        search_adjoint_calls += session.adjoint_calls() - a0;
        if (rc) {
          std::fprintf(stderr, "Coarse GNCG correction fallback: %s\n", error.c_str());
          error.clear();
          return {};
        }
        model_product(direction, hd);
        const double curvature = 2. * dot(data_direction, data_direction) + ev.lambda * dot(direction, hd);
        const double alpha = rz / curvature;
        if (!(alpha > 0.) || !std::isfinite(alpha)) break;
        for (int i=0; i<ne; ++i) {
          step[i] += alpha * direction[i];
          if (interior[i]) residual[i] -= alpha * (2. * raw[full[i]] + ev.lambda * hd[i]);
        }
        ++products;
        r2 = dot(residual, residual);
        if (!std::isfinite(r2)) return {};
        // Allocate an initial Krylov budget before comparing average descent toward the target.
        if (products == progress_check &&
            !cg_progress_within_budget(r2 / initial_r2, relative_tolerance, products, max_products)) {
          ++search_budget_early_exits;
          break;
        }
        if (r2 <= stop_r2 || products == max_products) break;
        if (!apply_inverse()) return {};
        const double next = dot(residual, z);
        if (!(next > 0.) || !std::isfinite(next)) break;
        for (int i=0; i<ne; ++i) direction[i] = z[i] + (next / rz) * direction[i];
        rz = next;
      }
      const double relative_residual = std::sqrt(r2 / initial_r2);
      std::fprintf(stderr, "coarse correction CG count %d relative residual %.6g\n",
                   products, relative_residual);
      // If inner residual target is not met, keep the initial secant and follow L-BFGS.
      if (r2 > stop_r2) return {};
      // Correction solves interior variables only; bound release stays with L-BFGS.
      return step;
    };
  }
  if (algorithm == Algorithm::ModemLbfgs && !control.curvature_path.empty()) {
    Mesh src_earth;
    std::vector<SecantPair> src_pairs;
    std::vector<SecantPair> dst_pairs;
    if (!read_curvature(control.curvature_path, src_earth, src_pairs, error, log10_coordinates) ||
        !prolong_secants(src_earth, src_pairs, earth, dst_pairs, error)) {
      fail(status, 2, error.empty() ? "curvature prolongation failed" : error);
      return 2;
    }
    options.initial_pairs.swap(dst_pairs);
    std::fprintf(stderr, "curvature pairs %zu of %zu\n", options.initial_pairs.size(), src_pairs.size());
    std::fflush(stderr);
  }
  if (direct_discrepancy) {
    double next_gap=std::numeric_limits<double>::infinity();
    options.terminal_update=[&,next_gap](const auto& point,const Eval& ev) mutable {
      using Vector=std::vector<double>;
      const double target=data.size()*control.rms_target*control.rms_target;
      const double gap=rows.back().phi_d-target;
      const double fluctuation=std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
      if ((!minimum_structure && !(gap>0.)) || gap>std::min(fluctuation,next_gap)) return Vector{};
      next_gap=.5*gap;
      ++direct_attempts;
      apply_y(point);
      auto& session=retained_session();
      const auto at=continuation_model();
      const auto start_forwards=session.full_forward_calls();
      double value=0.;
      Vector residual,unused;
      std::vector<Prediction> predictions;
      const int status=session.evaluate(at,false,value,unused,residual,predictions,error);
      const auto recovery=session.full_forward_calls()-start_forwards;
      data_evaluation_calls+=recovery;
      direct_forwards+=recovery;
      if (status) throw std::runtime_error(error);
      Vector lower(ne),upper(ne), direction;
      for (int i=0;i<ne;++i) {
        lower[i]=std::max(-1.,log_min-point[i]);
        upper[i]=std::min(1.,log_max-point[i]);
      }
      std::vector<Vector> basis,images,metric;
      auto append=[&](Vector axis) {
        for (int i=0;i<ne;++i)
          if ((lower[i]==0. && axis[i]<0.) || (upper[i]==0. && axis[i]>0.)) axis[i]=0.;
        const double original=dot(axis,axis);
        regional_basis_detail::remove_span(axis,basis);
        const double norm2=dot(axis,axis);
        if (!regional_basis_detail::independent(norm2,original)) return;
        for (double& x:axis) x/=std::sqrt(norm2);
        Vector lift(at.size(),0.),image,m;
        for (int i=0;i<ne;++i) lift[full[i]]=axis[i];
        const auto before=session.jvp_calls();
        const int rc=session.jvp(at,lift,image,error);
        const auto count=session.jvp_calls()-before;
        search_jvp_calls+=count;
        direct_tangents+=count;
        if (rc) throw std::runtime_error(error);
        if (minimum_structure) model_product(axis,m);
        else hessian_times(H,axis,m);
        basis.push_back(std::move(axis));
        images.push_back(std::move(image));
        metric.push_back(std::move(m));
      };
      Vector downhill=ev.grad_data;
      for (double& x:downhill) x=-x;
      preconditioner(downhill,direction);
      append(std::move(direction));
      append(std::move(downhill));
      if (minimum_structure) {
        Vector smooth=ev.grad_model;
        for (double& x:smooth) x=-x;
        preconditioner(smooth,direction);
        append(std::move(direction));
      }
      double local_target=target*(1.-8.*std::sqrt(std::numeric_limits<double>::epsilon()));
      const auto forward_before=data_evaluation_calls;
      for (int trial=0;trial<2 && local_target>=0.;++trial) {
        Vector delta;
        for (;;) {
          Vector remaining;
          delta=closest_discrepancy_step(basis,images,metric,residual,lower,upper,local_target,
                                        minimum_structure ? &ev.grad_model : nullptr,
                                        minimum_structure ? &remaining : nullptr);
          if (!delta.empty() || remaining.empty() || trial!=0 ||
              basis.size()>=static_cast<size_t>(curvature_probe_count(ne))) break;
          // The current bounded plane cannot fit the data. Pull its unresolved
          // residual back through the same retained Jacobian before adding a column.
          Vector raw,restricted(ne),axis;
          const auto before=session.adjoint_calls();
          const int rc=session.vjp(at,remaining,raw,error);
          search_adjoint_calls+=session.adjoint_calls()-before;
          if (rc) throw std::runtime_error(error);
          for (int i=0;i<ne;++i) restricted[i]=-raw[full[i]];
          preconditioner(restricted,axis);
          const auto size=basis.size();
          append(std::move(axis));
          if (basis.size()==size) break;
        }
        if (delta.empty()) break;
        Vector model=point;
        for (int i=0;i<ne;++i) model[i]=projected_box_step(point[i],delta[i],1.,log_min,log_max);
        if (minimum_structure && gap<=0.) {
          // At a feasible point only spend a survey on a less complex model.
          Vector displacement= model, hd;
          for (int i=0;i<ne;++i) displacement[i]-=point[i];
          model_product(displacement,hd);
          if (!(dot(ev.grad_model,displacement)+.5*dot(displacement,hd)<0.)) break;
        }
        apply_y(model);
        if (run_data(model,false,unused,value,&predictions)) break;
        std::fprintf(stderr,"direct discrepancy iter %d predicted target %.12g actual %.12g required %.12g\n",
                     rows.back().iter,local_target,value,target);
        if (value<=target) {
          cache.y=model;
          cache.phi_d=value;
          cache.pred=std::move(predictions);
          cache.with_gradient=false;
          cache.valid=true;
          direct_forwards+=data_evaluation_calls-forward_before;
          direct_accepted=true;
          reason=kStopAdaptive;
          return model;
        }
        // Absorb measured forward discrepancy in a local linear subproblem and re-verify.
        local_target-=2.*(value-local_target);
      }
      apply_y(point);
      if (data_evaluation_calls>forward_before && run_data(point,true,unused,value,nullptr))
        throw std::runtime_error(error);
      error.clear();
      direct_forwards+=data_evaluation_calls-forward_before;
      return Vector{};
    };
  }
  OptimizeResult out;
  int code = 0;
  std::vector<double> final_y = y;
  // When bandwidth exceeds one decade, MGS inverts the top decade first then all frequencies.
  // Split at f_max / 10; each stage recalibrates lambda and resets its iteration count.
  // Curvature L-BFGS uses all data at once, cooling from lambda=100 on plateau with secant reweighting.
  const std::vector<Datum> all_data = data;
  const std::vector<double> all_freqs = freqs;
  double f_hi = 0;
  for (size_t i = 0; i < all_freqs.size(); ++i) f_hi = std::max(f_hi, all_freqs[i]);
  const double f_cut = f_hi / 10.0;
  bool have_low = false;
  for (size_t i = 0; i < all_freqs.size(); ++i)
    if (all_freqs[i] < f_cut * (1.0 - 1.0e-8)) have_low = true;
  const int nstage = (gradient_support && have_low) ? 2 : 1;
  auto restore_discrepancy_at_handoff = [&](std::vector<double>& current_y, double limit) {
    auto session_failure = [&]() {
      if (!control.discrepancy_handoff) throw std::runtime_error(error);
      std::fprintf(stderr,"Fine handoff correction exited, resuming standard optimization: %s\n",error.c_str());
      error.clear();
      return false;
    };
    auto& session=retained_session();
    const auto initial_model=continuation_model();
    double initial_phi=0.;
    std::vector<double> raw_gradient,residual;
    std::vector<Prediction> predicted;
    const auto initial_forwards=session.full_forward_calls();
    int rc=session.evaluate(initial_model,false,initial_phi,raw_gradient,residual,predicted,error);
    data_evaluation_calls+=session.full_forward_calls()-initial_forwards;
    if (rc) return session_failure();
    cache.y=current_y;cache.phi_d=initial_phi;cache.pred=predicted;
    cache.with_gradient=false;cache.valid=true;
    if (initial_phi<=limit) {
      objective(current_y,true,false);
      initial_data_target_only=true;
      reason=kStopAdaptive;
      out.y=current_y;
      optimality << "# initial data target met; stationarity not evaluated\n";
      return true;
    }
    const auto first_adjoint=session.adjoint_calls();
    rc=session.evaluate(initial_model,true,initial_phi,raw_gradient,residual,predicted,error);
    data_with_gradient_calls+=session.adjoint_calls()-first_adjoint;
    if (rc) return session_failure();
    if (raw_gradient.size()!=mesh.rho.size()) throw std::runtime_error("handoff correction gradient size mismatch");
    // Rayleigh scale of current residual normalizes the data metric; directions share one factorization
    // and are orthogonalized in data space so subsequent directions do not duplicate misfit reduction.
    std::vector<double> gradient(ne);
    auto restrict_gradient = [&]() {
      for (int i=0;i<ne;++i) gradient[i]=-raw_gradient[full[i]];
    };
    restrict_gradient();
    const double gamma=adaptive_search_gamma(dot(gradient,gradient),initial_phi,lambda,hmax,0.);
    const std::vector<double> diagonal(ne,gamma);
    std::vector<double> direction(initial_model.size(),0.), response(residual.size(),0.);
    const auto initial_residual=residual;
    std::vector<std::vector<double>> basis, images;
    const double lo=std::log10(control.rho_min), hi=std::log10(control.rho_max);
    const double target_phi=static_cast<double>(data.size())*control.rms_target*control.rms_target;
    // Leave a margin for intrinsic normalized misfit variance before handing off.
    const double strict_prediction=target_phi*(1.-8.*std::sqrt(std::numeric_limits<double>::epsilon()));
    double target=control.discrepancy_handoff
        ? strict_prediction
        : target_phi/(1.+std::sqrt(2./data.size()));
    const int max_directions=std::max(1,curvature_probe_count(static_cast<int>(data.size()))/2);
    bool reachable=false;
    for (int k=0;k<max_directions;++k) {
      std::vector<double> active, v(initial_model.size(),0.), j;
      precondition(H,lambda,gradient,active,diagonal);
      for (int i=0;i<ne;++i) {
        const int id=full[i];
        if ((initial_model[id]<=lo && active[i]<0.) ||
            (initial_model[id]>=hi && active[i]>0.)) continue;
        v[id]=active[i];
      }
      const auto tangent_before=session.jvp_calls();
      rc=session.jvp(initial_model,v,j,error);
      handoff_jvp_calls+=session.jvp_calls()-tangent_before;
      if (rc) return session_failure();
      for (size_t c=0;c<images.size();++c) {
        const double coefficient=dot(images[c],j);
        for (size_t i=0;i<j.size();++i) j[i]-=coefficient*images[c][i];
        for (int id:full) v[id]-=coefficient*basis[c][id];
      }
      const double q=dot(j,j);
      if (!(q>0.) || !std::isfinite(q)) break;
      const double slope=2.*dot(residual,j);
      if (!(slope<0.)) break;
      const double crossing=linearized_discrepancy_step(dot(residual,residual),target,slope,q);
      const double coefficient=crossing>0. ? crossing : -.5*slope/q;
      for (int id:full) direction[id]+=coefficient*v[id];
      for (size_t i=0;i<j.size();++i) {
        response[i]+=coefficient*j[i];
        residual[i]+=coefficient*j[i];
      }
      if (crossing>0.) { reachable=true; break; }
      if (k+1==max_directions) break;
      const double norm=std::sqrt(q);
      for (int id:full) v[id]/=norm;
      for (double& value:j) value/=norm;
      basis.push_back(std::move(v));
      images.push_back(std::move(j));
      const auto adjoint_before=session.adjoint_calls();
      rc=session.vjp(initial_model,residual,raw_gradient,error);
      data_with_gradient_calls+=session.adjoint_calls()-adjoint_before;
      if (rc) return session_failure();
      restrict_gradient();
    }
    if (!reachable && !control.discrepancy_handoff && dot(residual,residual)<=strict_prediction) {
      // Keep a direction that fits this grid even if its predicted improvement
      // cannot also pay for the next grid's discretization change.
      target=strict_prediction;
      reachable=true;
      std::fprintf(stderr,"handoff testing actual target without intergrid reserve\n");
    }
    if (!reachable) {
      std::fprintf(stderr,"handoff projected RMS could not reach target: %.9g\n",
                   std::sqrt(dot(residual,residual)/data.size()));
      return false;
    }
    double max_step=std::numeric_limits<double>::infinity();
    for (int id:full) {
      if (direction[id]>0.) max_step=std::min(max_step,(hi-initial_model[id])/direction[id]);
      if (direction[id]<0.) max_step=std::min(max_step,(lo-initial_model[id])/direction[id]);
    }
    double slope=2.*dot(initial_residual,response);
    double quadratic=dot(response,response);
    double step=linearized_discrepancy_step(initial_phi,target,slope,quadratic);
    std::fprintf(stderr,"handoff linearized phi %.15g target %.15g slope %.15g curvature %.15g step %.15g box %.15g jvp %zu\n",
                 initial_phi,target,slope,quadratic,step,max_step,handoff_jvp_calls);
    std::vector<double> initial_model_gradient;
    if (control.discrepancy_handoff) {
      std::vector<double> deviation(ne);
      for (int i=0;i<ne;++i) deviation[i]=initial_model[full[i]]-prior[i];
      hessian_times(H,deviation,initial_model_gradient);
    }
    // Project components independently. At the first trial compute J times the
    // actual displacement if clipping changes the linearized response.
    for (int trial=0;trial<2 && step>0. && std::isfinite(step);++trial) {
      std::vector<double> candidate=initial_model;
      int clipped=0;
      for (int v:full) {
        candidate[v]=projected_box_step(initial_model[v],direction[v],step,lo,hi);
        clipped+=candidate[v]==lo || candidate[v]==hi;
      }
      // Reconstruct candidate in the caller's coordinates so forward and written models match.
      std::vector<double> candidate_y(ne);
      for (int i=0;i<ne;++i) {
        const int id=full[i];
        if (log10_coordinates) candidate_y[i]=candidate[id];
        else {
          candidate_y[i]=y_from_rho(std::pow(10.,candidate[id]),control.rho_min,control.rho_max);
          candidate[id]=std::log10(rho_stable(candidate_y[i],control.rho_min,control.rho_max));
        }
      }
      if (trial==0 && step>max_step) {
        std::vector<double> displacement(initial_model.size(),0.), image;
        for (int v:full) displacement[v] = (candidate[v]-initial_model[v])/step;
        const auto tangent_before=session.jvp_calls();
        rc=session.jvp(initial_model,displacement,image,error);
        handoff_jvp_calls+=session.jvp_calls()-tangent_before;
        if (rc) return session_failure();
        slope=2.*dot(initial_residual,image);
        quadratic=dot(image,image);
        const double linear_phi=initial_phi+step*(slope+step*quadratic);
        std::fprintf(stderr,"handoff projected linear phi %.15g clipped %d\n",linear_phi,clipped);
        if (!(linear_phi<initial_phi)) break;
      }
      double phi=0.;
      if (control.discrepancy_handoff) {
        // Final JVP complete; fine-grid trial uses standard forward without retaining factors.
        if (trial==0) continuation_session.reset();
        apply_y(candidate_y);
        std::vector<double> unused;
        rc=run_data(candidate_y,false,unused,phi,&predicted);
        apply_y(current_y);
      } else {
        const auto before=session.full_forward_calls();
        rc=session.evaluate(candidate,false,phi,raw_gradient,residual,predicted,error);
        data_evaluation_calls+=session.full_forward_calls()-before;
      }
      if (rc) return session_failure();
      std::fprintf(stderr,"handoff real trial step %.15g phi %.15g limit %.15g clipped %d\n",step,phi,limit,clipped);
      double weighted_change=phi-initial_phi;
      if (control.discrepancy_handoff) {
        std::vector<double> displacement(ne), curvature_change;
        for (int i=0;i<ne;++i) displacement[i]=candidate[full[i]]-initial_model[full[i]];
        hessian_times(H,displacement,curvature_change);
        weighted_change+=lambda*(dot(initial_model_gradient,displacement)+.5*dot(displacement,curvature_change));
        std::fprintf(stderr,"terminal handoff weighted objective change %.15g\n",weighted_change);
      }
      if (phi<=limit && (!control.discrepancy_handoff || weighted_change<0.)) {
        objective(current_y,true,false);
        current_y=std::move(candidate_y);
        cache.y=current_y;cache.phi_d=phi;cache.pred=std::move(predicted);
        cache.with_gradient=false;cache.valid=true;
        objective(current_y,true,false);
        reason=kStopAdaptive;
        ++handoff_projection_steps;
        out.y=current_y;
        out.iterations=1;
        std::fprintf(stderr,"handoff discrepancy projection %.9g -> %.9g\n",
                     std::sqrt(initial_phi/data.size()),std::sqrt(phi/data.size()));
        return true;
      }
      if (phi>=initial_phi) break;
      const double linear_phi=initial_phi+step*(slope+step*quadratic);
      // On the terminal mesh use the measured nonlinear defect to give the
      // corrected trial a margin proportional to its actual prediction error.
      const double defect=phi-linear_phi;
      const double corrected_target=target==strict_prediction
          ? std::max(0.,target-std::max(0.,defect)) : target;
      const double next=linearized_discrepancy_step(initial_phi,corrected_target,
          slope+defect/step,quadratic);
      if (!(next>step)) break;
      step=next;
    }
    return false;
  };
  try {
    for (int stage = 0; stage < nstage && code == 0 && !control.postfit_only; ++stage) {
      if (stage == 0 && nstage > 1) {
        data.clear();
        for (size_t i = 0; i < all_data.size(); ++i) {
          if (all_data[i].freq_hz + 1.0e-8 * std::max(1.0, f_cut) >= f_cut) data.push_back(all_data[i]);
        }
        freqs = frequencies_of(data);
      } else {
        data = all_data;
        freqs = all_freqs;
      }
      if (data.empty()) throw std::runtime_error("no data in this frequency band");
      lambda_balanced = false;
      have_model = false;
      have_rms_base = false;
      rms_since_lambda.clear();
      small_run = 0;
      have_lambda = false;
      cache.valid = false;
      reason.clear();
      gamma_abs = -1.0;
      if (stage > 0) options.initial_pairs.clear();
      double fmin = data[0].freq_hz;
      for (size_t i = 1; i < data.size(); ++i) fmin = std::min(fmin, data[i].freq_hz);
      std::fprintf(stderr, "band stage %d n %zu f >= %.6g\n", stage, data.size(), fmin);
      std::fflush(stderr);
      // First-crossing accepts data discrepancy only. Test it before paying for
      // an adjoint/probe batch, especially after a mesh handoff. Joint/exact
      // certificates and constrained refinement retain their full gradient path.
      bool initial_target = false;
      const bool project_handoff=control.discrepancy_handoff ||
          (control.discrepancy_continuation && !control.lambda_auto);
      if (project_handoff) apply_y(y);
      const long double tau = control.discrepancy_handoff ? 0.L : std::sqrt(std::numeric_limits<float>::epsilon());
      const long double limit = static_cast<long double>(data.size()) * control.rms_target *
          control.rms_target * (1+tau) * (1+tau);
      if (control.adaptive && !control.data_exact && !control.solve_before_refine &&
          (!control.postfit_refine || dual_mode_postfit) && !project_handoff) {
        apply_y(y);
        std::vector<double> unused;
        double phi = 0;
        std::vector<Prediction> pred;
        const int rc = run_data(y, false, unused, phi, &pred);
        if (rc != 0) throw std::runtime_error(error.empty() ? "initial forward solve failed" : error);
        cache.y = y; cache.phi_d = phi; cache.pred = pred;
        cache.with_gradient = false; cache.valid = true;
        const long double strict=static_cast<long double>(data.size())*control.rms_target*control.rms_target;
        initial_target = phi <= (direct_discrepancy ? strict : limit);
        if (minimum_structure && initial_target) {
          // A feasible checkpoint can still contain reducible structure.
          for (int i=0;i<ne && initial_target;++i)
            initial_target = std::log10(mesh.rho[full[i]]) == prior[i];
        }
      }
      if (initial_target) {
        objective(y, true, false);  // records actual model/data values, no fake gradient
        initial_data_target_only = true;
        reason = kStopAdaptive;
        out = OptimizeResult{};
        out.y = y;
        optimality << "# initial data target met; stationarity not evaluated\n";
        optimality.flush();
      } else {
        const bool restored=project_handoff && restore_discrepancy_at_handoff(y,static_cast<double>(limit));
        if (control.discrepancy_handoff) continuation_session.reset();
        if (!restored) optimize(algorithm, objective, preconditioner, y, options, out, gn_curvature);
      }
      y = finish_with_occam ? occam_final_y : out.y;
      final_y = y;
      status.iterations += out.iterations;
      if (out.failed || out.no_descent) {
        code = 2;
        reason = "line search failed to decrease objective";
      } else if (reason.empty()) {
        reason = kStopIter;
      }
    }
  } catch (const std::exception& ex) {
    code = 2;
    reason = ex.what();
    if (!have_eval) {
      fail(status, 2, reason);
      return 2;
    }
    final_y = accepted_y;
    status.iterations = static_cast<int>(rows.size() > 0 ? rows.size() - 1 : 0);
  }
  ConstrainedResult postfit;
  bool postfit_executed=false;
  int postfit_diagonal_refreshes=0;
  int postfit_covariance_columns=0;
  std::size_t postfit_forward_calls=0,postfit_adjoint_calls=0,postfit_jvp_calls=0;
  double postfit_initial_phi_d=0,postfit_initial_phi_m=0;
  std::array<double,2> postfit_modal_rms{};
  bool have_postfit_modal_rms=false,postfit_modes_feasible=false;
  Hp3Verdict final_checkpoint_certificate=Hp3Verdict::unresolved;
  Hp3Verdict last_trial_certificate=Hp3Verdict::unresolved;
  int certificate_attempt=0;
  bool phase_one_executed=false;
  Hp3PhaseOneResult phase_one;
  const long double postfit_tau=std::sqrt(std::numeric_limits<float>::epsilon());
  const long double postfit_limit=static_cast<long double>(data.size())*control.rms_target*control.rms_target*
      (1+postfit_tau)*(1+postfit_tau);
  if (control.postfit_refine && code == 0) {
    invert_detail::PostfitContext pf_ctx{
        control, status, mesh, earth, full, ne, data, freqs, all_data, all_freqs,
        survey, request, H, prior, ps_regularizer, smooth_model, certified_postfit,
        dual_mode_postfit, log10_coordinates, diag_probes, lambda, phi_unit,
        postfit_limit, code, reason, error, adaptive_final_stationary,
        optimality_evaluated, final_y, accepted_y, have_eval, accepted_pred, rows, data_evaluation_calls,
        data_with_gradient_calls, probe_adjoint_columns, postfit, postfit_executed,
        postfit_diagonal_refreshes, postfit_covariance_columns, postfit_forward_calls,
        postfit_adjoint_calls, postfit_jvp_calls, postfit_initial_phi_d,
        postfit_initial_phi_m, postfit_modal_rms, have_postfit_modal_rms,
        postfit_modes_feasible, final_checkpoint_certificate, last_trial_certificate,
        certificate_attempt, phase_one_executed, phase_one,
        [&](const std::vector<double>& yy) { apply_y(yy); },
        [&](const std::vector<double>& yy, bool wg, std::vector<double>& dg, double& pd,
            std::vector<Prediction>* pr, int np, std::vector<double>* nd, bool kf,
            std::vector<std::vector<double>>* npr, std::vector<double>* rlg,
            std::vector<std::vector<double>>* rnp) {
          return run_data(yy, wg, dg, pd, pr, np, nd, kf, npr, rlg, rnp);
        }};
    if (invert_detail::run_postfit_refinement(pf_ctx) != 0) return 2;
  }
  if (!postfit_executed) apply_y(final_y);
  if (reduced) {
    std::vector<char> clipped;
    if (!apply_log10_pull(pull, mesh, fine_mesh, control.rho_min, control.rho_max, clipped, error) ||
        !write_mesh(control.output_dir + "/forward_model.mesh", fine_mesh, error)) {
      fail(status, 2, error.empty() ? "failed to write fine-mesh model" : error);
      return 2;
    }
  }
  if (rows.empty() || accepted_pred.empty()) {
    fail(status, 2, reason.empty() ? "no forward evaluation completed" : reason);
    return 2;
  }
  const double last_rms = rows.back().rms;
  const long double discrepancy_tolerance=(minimum_structure || control.discrepancy_handoff) ? 0.L : std::sqrt(std::numeric_limits<float>::epsilon());
  const long double accepted_phi=static_cast<long double>(data.size())*control.rms_target*control.rms_target*
                                 (1+discrepancy_tolerance)*(1+discrepancy_tolerance);
  const bool accepted_discrepancy_target=control.adaptive && !control.data_exact &&
      (dual_mode_postfit ? have_postfit_modal_rms && postfit_modes_feasible : rows.back().phi_d<=accepted_phi);
  if (code == 0 && !control.data_exact && !(control.adaptive ? accepted_discrepancy_target : last_rms < control.rms_target)) {
    reason += "\n";
    reason += kMiss;
    if (minimum_structure || control.discrepancy_handoff) code = 2;
  }
  std::vector<double> pred_v(data.size(), 0.0);
  for (size_t i = 0; i < data.size(); ++i) {
    const Prediction* p = match_prediction(accepted_pred, data[i].x_m, data[i].freq_hz);
    if (p == nullptr || !internal_value(*p, data[i].q, pred_v[i])) {
      fail(status, 2, "predicted data does not match observations");
      return 2;
    }
  }
  if ((control.algorithm == "lbfgs" &&
       !write_curvature(control.output_dir + "/curvature.txt", earth, out.pairs, error, log10_coordinates)) ||
      !write_mesh(control.output_dir + "/model.mesh", mesh, error) ||
      !write_predicted_list(control.data_path, accepted_pred, control.output_dir + "/predicted.dat", error) ||
      !write_rms_file(control.output_dir + "/rms.txt", data, pred_v, error) ||
      !write_iteration_file(control.output_dir + "/iteration.txt", control.algorithm, rows, reason, error)) {
    fail(status, 2, error.empty() ? "failed to write output" : error);
    return 2;
  }
  status.code = code;
  status.rms = rms(data, pred_v);
  status.stop = reason;
  status.message = reason;
  if (control.adaptive) {
    std::ofstream state(control.output_dir + "/adaptive_state.json");
    const bool modal_metrics=!postfit.history.empty() && postfit.history.back().metrics_available;
    state << std::setprecision(17)
          << "{\n  \"converged\": " << (code == 0 && (postfit.converged || reason == kStopAdaptive || reason == kStopAdaptiveJoint ||
              reason == "adaptive noise-free: total and data first-order checks satisfied") ? "true" : "false")
          << ",\n  \"data_error\": \"" << (control.data_exact ? "exact" : "sigma") << "\""
          << ",\n  \"model_term\": \"" << control.model << "\""
          << ",\n  \"regularization_domain\": \"" << control.regularization_domain << "\""
          << ",\n  \"regularization_field\": \"" << (ps_model ? "ps" : "p1") << "\""
          << ",\n  \"regularization_curvature_stabilization\": \"" << (curvature_stabilized_model ? (control.regularization_curvature_scale=="survey" ? "survey_length_squared_full_ps_hessian" : "parent_diameter_squared_full_ps_hessian") : "none") << "\""
          << ",\n  \"model_curvature_kind\": \"" << (ps_support_model ? "psd_majorizer" : "exact_m_hessian") << "\""
          << ",\n  \"regularization_quadrature\": \"" << (ps_model ? ((nonlinear_ps_model || control.regularization_domain == "survey") ? "ps_micro_adaptive_gauss4_8" : "ps_micro_exact") : "p1_exact") << "\""
          << ",\n  \"stopping_criterion\": \"" << (dual_mode_postfit ? "constrained_model_te_tm" : control.postfit_refine ? "constrained_model" : (control.data_exact ? "stationarity" : (control.solve_before_refine ? "discrepancy_and_weighted_stationarity" : "discrepancy"))) << "\""
          << ",\n  \"data_target_met\": " << (control.data_exact ? "null" :
              accepted_discrepancy_target ? "true" : "false")
          << ",\n  \"optimality_evaluated\": " << (optimality_evaluated ? "true" : "false")
          << ",\n  \"initial_data_target_only\": " << (initial_data_target_only ? "true" : "false")
          << ",\n  \"forward_discretization\": \"" << control.forward_discretization << "\""
          << ",\n  \"optimality_met\": " << (adaptive_final_stationary ? "true" : "false")
          << ",\n  \"solve_before_refine\": " << (control.solve_before_refine ? "true" : "false")
          << ",\n  \"handoff_ready\": " << (!control.data_exact && accepted_discrepancy_target && adaptive_final_stationary ? "true" : "false")
          << ",\n  \"postfit_search_metric\": \"" << (certified_postfit ? "interval_box_trust_common_margin" : dual_mode_postfit ? "exact_ps_model_metric_two_mode_sqp" : control.postfit_search == "feasible_arc" ? "minimum_norm_trial_normal_feasible_arc_v5" : control.postfit_search == "structured_filtered" ? "structured_exact_model_filter_probe_covariance_data_lbfgs" : control.postfit_search == "model_metric" ? "exact_model_metric_feasible_sqp" : (smooth_model?"structured_exact_model_probe_covariance_data_lbfgs":"powell_damped_lagrangian_lbfgs")) << "\""
          << ",\n  \"postfit_exact_model_precheck\": " << (control.postfit_search=="structured_filtered"?"true":"false")
          << ",\n  \"curvature_probe_counter\": \"mixed_radix_splitmix64_v1\""
          << ",\n  \"postfit_covariance_columns\": " << postfit_covariance_columns
          << ",\n  \"postfit_data_metric_base\": \"" << (dual_mode_postfit || control.postfit_search == "model_metric" ? "not_used" : "jacobi_plus_probe_covariance") << "\""
          << ",\n  \"postfit_bfgs_memory\": " << (!dual_mode_postfit && control.postfit_search != "model_metric" ? static_cast<int>(std::ceil(std::log2(ne+1.))) : 0)
          << ",\n  \"postfit_globalization\": \"" << (certified_postfit ? "interval_te_tm_and_ps_armijo" : dual_mode_postfit ? "strict_te_tm_with_joint_normal_correction" : control.postfit_search == "feasible_arc" ? "tangent_retaining_minimum_norm_trial_normal_soc" : "repeated_normal_restoration") << "\""
          << ",\n  \"postfit_search\": \"" << control.postfit_search << "\""
          << ",\n  \"postfit_enabled\": " << (control.postfit_refine ? "true" : "false")
          << ",\n  \"postfit_only\": " << (control.postfit_only ? "true" : "false")
          << ",\n  \"postfit_converged\": " << (postfit.converged ? "true" : "false")
          << ",\n  \"postfit_gradient_reference\": " << postfit.gradient_reference
          << ",\n  \"postfit_objective_reference\": " << postfit.objective_reference
          << ",\n  \"postfit_diagonal_refreshes\": " << postfit_diagonal_refreshes
          << ",\n  \"postfit_tolerance\": " << (dual_mode_postfit ? std::sqrt(std::numeric_limits<double>::epsilon())
              : std::sqrt(std::numeric_limits<float>::epsilon()))
          << ",\n  \"postfit_constraint_limit\": ";
    if (dual_mode_postfit) state << "null";
    else state << static_cast<double>(postfit_limit);
    state
          << ",\n  \"postfit_initial_phi_d\": " << postfit_initial_phi_d
          << ",\n  \"postfit_initial_phi_m\": " << postfit_initial_phi_m
          << ",\n  \"postfit_forward_calls\": " << postfit_forward_calls
          << ",\n  \"postfit_adjoint_calls\": " << postfit_adjoint_calls
          << ",\n  \"postfit_jvp_calls\": " << postfit_jvp_calls
          << ",\n  \"postfit_restoration_gradient_callbacks\": " << postfit.restoration_gradient_evaluations
          << ",\n  \"postfit_raw_evaluations\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.raw_evaluations))
          << ",\n  \"postfit_normal_evaluations\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.normal_evaluations))
          << ",\n  \"postfit_quadratic_rejections\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.quadratic_precheck_rejections))
          << ",\n  \"postfit_rejected_chains\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.rejected_chains))
          << ",\n  \"postfit_iterations\": " << (postfit.history.empty()?0:postfit.history.back().iteration)
          << ",\n  \"postfit_evaluations\": " << postfit.evaluations
          << ",\n  \"postfit_multiplier\": ";
    if (dual_mode_postfit) state << "null";
    else state << (postfit.history.empty()?0:postfit.history.back().multiplier);
    state << ",\n  \"postfit_q_kkt\": ";
    if (dual_mode_postfit && !modal_metrics) state << "null";
    else state << (postfit.history.empty()?0:postfit.history.back().kkt);
    state << ",\n  \"postfit_q_complementarity\": ";
    if (dual_mode_postfit && !modal_metrics) state << "null";
    else state << (postfit.history.empty()?0:postfit.history.back().complementarity);
    state << ",\n  \"postfit_final_phi_d\": " << rows.back().phi_d
          << ",\n  \"postfit_final_phi_m\": " << rows.back().phi_m;
    if (certified_postfit) {
      state << ",\n  \"postfit_certificate\": \""
            << certificate_label(final_checkpoint_certificate)
            << "\",\n  \"postfit_last_trial_certificate\": \""
            << certificate_label(last_trial_certificate)
            << "\",\n  \"postfit_certificate_attempts\": " << certificate_attempt;
      state << ",\n  \"phase_one_status\": \""
            << (phase_one_executed ? (phase_one.feasible ? "dual_target_verified" : "unresolved") : "not_run")
            << "\",\n  \"phase_one_steps\": " << phase_one.steps
            << ",\n  \"phase_one_excess_lower\": ";
      if(phase_one_executed && std::isfinite(phase_one.excess.lower))state<<phase_one.excess.lower;
      else state<<"null";
      state << ",\n  \"phase_one_excess_upper\": ";
      if(phase_one_executed && std::isfinite(phase_one.excess.upper))state<<phase_one.excess.upper;
      else state<<"null";
    }
    if (dual_mode_postfit) {
      state << ",\n  \"postfit_status\": \"" << (postfit.converged ? (certified_postfit ? "approximate_first_order_stationary" :
                 "first_order_stationary") : "unresolved")
            << "\"" << ",\n  \"postfit_mode_target_met\": " << (postfit_modes_feasible ? "true" : "false")
            << ",\n  \"postfit_rms_te\": ";
      if (have_postfit_modal_rms) state << postfit_modal_rms[0]; else state << "null";
      state << ",\n  \"postfit_rms_tm\": ";
      if (have_postfit_modal_rms) state << postfit_modal_rms[1]; else state << "null";
      state << ",\n  \"postfit_multiplier_te\": ";
      if (modal_metrics) state << postfit.history.back().mode_multipliers[0]; else state << "null";
      state << ",\n  \"postfit_multiplier_tm\": ";
      if (modal_metrics) state << postfit.history.back().mode_multipliers[1]; else state << "null";
    }
    state
          << ",\n  \"rms_target\": " << control.rms_target
          << ",\n  \"data_target_tolerance\": " << static_cast<double>(discrepancy_tolerance)
          << ",\n  \"numeric_data_phi\": " << numeric_data_phi
          << ",\n  \"data_reference_phi\": " << std::max(0.0, adaptive_data_reference)
          << ",\n  \"initial_data_gradient_squared\": " << std::max(0.0, adaptive_initial_data_g2)
          << ",\n  \"preconditioner\": \"" << (control.probe_covariance_search ? "experimental_ps_model_plus_low_rank_probe_gn" : "data_diag_gn") << "\""
          << ",\n  \"stopping_metric\": \"" << (certified_postfit ? "hp3_interval_box_projected_l2_kkt_te_tm" : dual_mode_postfit ? "full_box_projected_ps_dual_kkt_te_tm" : control.postfit_refine ? "projected_raw_m_gradient_norm_relative_to_fixed_initial_reference" : (control.solve_before_refine ? "global_initial_h1_dual_projected_raw_m" : curvature_stabilized_model ? "level_initial_regularizer_dual_projected_raw_m" : "initial_gradient_energy")) << "\""
          << ",\n  \"stationarity_interpretation\": \"" << (certified_postfit ? "upper_bounds_in_full_log10_ps_space_with_fixed_roughness_scale" :
              control.solve_before_refine ? "relative_regularizer_dual_energy_fixed_coarsest_initial_reference_not_full_gn_or_kkt;non_nested_spaces_may_differ" : curvature_stabilized_model ? "fixed_regularizer_dual_level_initial_reference_for_cooling_not_full_gn_or_kkt" : "legacy_initial_gradient_reference") << "\""
          << ",\n  \"profiled_coarse_gauss_newton\": " << (background ? "true" : "false")
          << ",\n  \"coarse_update\": \"" << control.coarse_update << "\""
          << ",\n  \"gncg_cost_stops\": " << gn_cost_stops
          << ",\n  \"coarse_current_proposals\": " << current_proposals
          << ",\n  \"coarse_current_accepts\": " << current_accepts
          << ",\n  \"coarse_joint_proposals\": " << joint_proposals
          << ",\n  \"coarse_joint_accepts\": " << joint_accepts
          << ",\n  \"coarse_joint_retries\": " << joint_retries
          << ",\n  \"coarse_startup_planes\": " << startup_planes
          << ",\n  \"coarse_band_directions\": " << band_directions
          << ",\n  \"coarse_region_releases\": " << active_details.size()
          << ",\n  \"coarse_region_detail_attempts\": " << detail_attempts
          << ",\n  \"coarse_amplitude_profile_checks\": " << amplitude_profile_checks
          << ",\n  \"coarse_amplitude_profile_forwards\": " << amplitude_profile_forwards
          << ",\n  \"minimum_structure_finish\": " << (minimum_structure ? "true" : "false")
          << ",\n  \"coarse_direct_discrepancy_attempts\": " << direct_attempts
          << ",\n  \"coarse_path_profiles\": " << path_profiles
          << ",\n  \"coarse_path_trials\": " << path_trials
          << ",\n  \"coarse_path_accepts\": " << path_accepts
          << ",\n  \"coarse_direct_discrepancy_forwards\": " << direct_forwards
          << ",\n  \"coarse_direct_discrepancy_tangents\": " << direct_tangents
          << ",\n  \"coarse_direct_discrepancy_accepted\": " << (direct_accepted ? "true" : "false")
          << ",\n  \"coarse_region_extra_frequency_tangents\": " << enrichment_frequency_work
          << ",\n  \"coarse_region_rescues\": " << region_rescues
          << ",\n  \"coarse_structure_active\": " << (structure_active ? "true" : "false")
          << ",\n  \"spectral_tangents\": " << spectral_tangents
          << ",\n  \"spectral_adjoints\": " << spectral_adjoints
          << ",\n  \"spectral_frequency_products\": " << spectral_frequency_products
          << ",\n  \"lambda_cooling_gate\": \"" << (control.discrepancy_continuation ?
              "noise_limited_with_model_tradeoff_or_search_metric_dominance" : "regularization_dominates_inner_residual") << "\""
          << ",\n  \"early_cooling_steps\": " << early_cooling_steps
          << ",\n  \"acquisition_lbfgs_history\": " << options.lbfgs_history
          << ",\n  \"handoff_projection_steps\": " << handoff_projection_steps
          << ",\n  \"projected_value_trials\": " << out.projected_value_trials
          << ",\n  \"projected_rejected_trials\": " << out.projected_rejected_trials
          << ",\n  \"acquisition_jvp_calls\": " << handoff_jvp_calls
          << ",\n  \"search_jvp_calls\": " << search_jvp_calls
          << ",\n  \"search_adjoint_calls\": " << search_adjoint_calls
          << ",\n  \"search_budget_early_exits\": " << search_budget_early_exits
          << ",\n  \"second_step_corrected\": " << (out.second_step_corrected ? "true" : "false")
          << ",\n  \"search_metric_factorizations\": " << search_metric_factorizations
          << ",\n  \"search_metric_solves\": " << search_metric_solves
          << ",\n  \"stationarity_reference_energy\": " << stationarity_reference_energy
          << ",\n  \"stationarity_reference_objective\": " << stationarity_reference_objective
          << ",\n  \"stationarity_reference_origin\": \"" << (curvature_stabilized_model ? (stationarity_reference_energy>=0 ? "level_initial_accepted" : "not_evaluated") : !control.solve_before_refine ? "not_applicable" : (control.stationarity_reference_energy>=0 ? "inherited_derived" : "coarsest_initial_accepted")) << "\""
          << ",\n  \"probe_covariance_search_experimental\": " << (control.probe_covariance_search ? "true" : "false")
          << ",\n  \"initial_gradient_energy\": " << std::max(0.0, adaptive_initial_gradient_energy)
          << ",\n  \"initial_objective_reference\": " << std::max(0.0, adaptive_initial_objective_reference)
          << ",\n  \"data_evaluation_calls\": " << data_evaluation_calls
          << ",\n  \"data_with_gradient_calls\": " << data_with_gradient_calls
          << ",\n  \"probe_refresh_calls\": " << probe_refresh_calls
          << ",\n  \"probe_adjoint_columns\": " << probe_adjoint_columns
          << ",\n  \"evaluation_count_unit\": \"full_survey_data_gradient_calls_excluding_cache_not_native_frequency_factorizations\""
          << ",\n  \"cheap_probe_refreshes\": " << adaptive_probe_refreshes
          << ",\n  \"cheap_probe_covariance_columns\": " << adaptive_raw_probe_columns.size()
          << ",\n  \"cheap_probe_spd_floor\": " << adaptive_probe_floor
          << ",\n  \"data_diagonal_probes\": " << diag_probes
          << ",\n  \"data_diagonal_refresh_accepted_steps\": " << (control.discrepancy_continuation ? 0 : diag_probes)
          << ",\n  \"max_iter_per_objective\": " << (options.unlimited_iterations ? "null" : std::to_string(control.max_iter))
          << ",\n  \"iteration_budget_mode\": \"" << (options.unlimited_iterations ? "convergence" : "resource") << "\""
          << ",\n  \"n_data\": " << data.size() << ",\n  \"phi_unit\": " << phi_unit
          << ",\n  \"lambda_final\": " << lambda
          << ",\n  \"alpha_final\": " << lambda * phi_unit / static_cast<double>(data.size())
          << ",\n  \"optimality_tolerance\": " << std::sqrt(std::numeric_limits<float>::epsilon()) << "\n}\n";
    if (!state) {
      fail(status, 2, "failed to write adaptive state");
      return 2;
    }
  }
  return code;
}
}
