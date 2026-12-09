// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include "inv2d/hessian.hpp"
#include <memory>
namespace inv2d {
// Positive-down survey coordinates; finite, strictly increasing x chain.
struct PSSurveyDomain { std::vector<double> survey_x,survey_z; };
enum class PSGradientPenalty { Squared, SoftL1, Support, SquaredWithCurvature, SoftL1Majorizer, RobustCurvature };
enum class PSCurvatureScale { MeshDiameter, SurveyLength };
// Shares the exact Powell-Sabin basis and one-ring gradient Jacobian with forward modeling.
// Integrates smooth L2 deviation and gradient terms accurately; soft_l1 replaces only the gradient penalty.
// quadrature_order=0 uses adaptive error-controlled quadrature (tol = sqrt(eps_double)).
// Positive orders are for fixed-rule convergence tests; -1 tightens tolerance to eps_double^(2/3).
// Verification hooks only; not exposed as runtime control parameters.
class PSRegularization {
 public:
  PSRegularization(const Mesh&,double length,double weight_y,double weight_z,int quadrature_order=0,
                   const PSSurveyDomain* survey=nullptr,bool build_curvature=false,
                   PSCurvatureScale curvature_scale=PSCurvatureScale::MeshDiameter,
                   bool cache_micro_hessians=false);
  // Energy of a constant +1 log10-rho shift, including survey mass weighting.
  double unit_shift_energy() const;
  ~PSRegularization();
  PSRegularization(const PSRegularization&)=delete;
  PSRegularization& operator=(const PSRegularization&)=delete;
  void smooth_hessian(ModelHessian&) const;
  void roughness_hessian(ModelHessian&) const;
  // H1 + sum_K h_K^2 integral_K ||D^2 delta||_F^2; h_K is the parent diameter.
  // Exact PS microtriangle integral, including mixed derivatives; cached once.
  // This mesh-scale stabilization introduces no geological length or weight.
  void stabilized_hessian(ModelHessian&) const;
  void evaluate(const std::vector<double>& m,const std::vector<double>& prior,bool soft_l1,
                double& phi,std::vector<double>& grad,ModelHessian& hessian,bool with_hessian=true) const;
  // Support returns exact objective/gradient and a PSD tangent quadratic majorizer (not exact Hessian).
  // SoftL1Majorizer preserves convex SoftL1 objective/gradient and returns a lagged-diffusivity majorizer.
  // RobustCurvature adds robust Frobenius curvature penalty using cached micro-triangle Hessians.
  // psi(q) = q/(1+q) with majorizer weight psi'(q) = 1/(1+q)^2 scaled by survey length L.
  void evaluate(const std::vector<double>& m,const std::vector<double>& prior,PSGradientPenalty penalty,
                double& phi,std::vector<double>& grad,ModelHessian& curvature,bool with_curvature=true) const;
 private:
  struct Data;
  std::unique_ptr<Data> data_;
};
}
