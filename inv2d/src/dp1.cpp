// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/dp1.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
namespace inv2d {
namespace {
const double kGauss[5] = {-0.906179845939, -0.538469310106, 0.0, 0.538469310106, 0.906179845939};
void add_entry(std::map<std::pair<int, int>, double>& trip, int i, int j, double v) {
  if (v == 0.0) return;
  trip[std::make_pair(i, j)] += v;
}
void finish_hessian(int n, const std::map<std::pair<int, int>, double>& trip, ModelHessian& out) {
  out.n = n;
  out.row_ptr.assign(static_cast<size_t>(n + 1), 0);
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    ++out.row_ptr[static_cast<size_t>(it->first.first + 1)];
  }
  for (int i = 0; i < n; ++i) out.row_ptr[static_cast<size_t>(i + 1)] += out.row_ptr[static_cast<size_t>(i)];
  out.col.assign(trip.size(), 0);
  out.value.assign(trip.size(), 0.0);
  std::vector<int> cursor = out.row_ptr;
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    const int pos = cursor[static_cast<size_t>(it->first.first)]++;
    out.col[static_cast<size_t>(pos)] = it->first.second;
    out.value[static_cast<size_t>(pos)] = it->second;
  }
}
int slot_of(const int id[3], int v) {
  for (int k = 0; k < 3; ++k)
    if (id[k] == v) return k;
  return -1;
}
struct EdgeSide {
  int tri = -1;
  int slot_lo = -1;
  int slot_hi = -1;
  double area = 0;
};
}
void dp1_barycentric(int q, double& l0, double& l1, double& l2) {
  if (q < 0 || q >= 25) throw std::invalid_argument("quad");
  const int i = q / 5;
  const int j = q % 5;
  l0 = (1.0 + kGauss[i]) * (1.0 + kGauss[j]) * 0.25;
  l1 = (1.0 + kGauss[i]) * (1.0 - kGauss[j]) * 0.25;
  l2 = 1.0 - l0 - l1;
}
void dp1_slope(double y0, double z0, double y1, double z1, double y2, double z2, double m0, double m1, double m2,
               double& dy, double& dz, double& area) {
  const double twice = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
  area = 0.5 * std::abs(twice);
  if (!(area > 0.0)) {
    dy = 0;
    dz = 0;
    area = 0;
    return;
  }
  dy = ((z1 - z2) * m0 + (z2 - z0) * m1 + (z0 - z1) * m2) / twice;
  dz = ((y2 - y1) * m0 + (y0 - y2) * m1 + (y1 - y0) * m2) / twice;
}
bool dp1_station_dof(const std::vector<int>& tri, const std::vector<int>& attr, int node, int& tri_earth, int& local) {
  tri_earth = -1;
  local = -1;
  if (node < 0 || tri.size() % 3 != 0 || attr.size() != tri.size() / 3) return false;
  int earth = 0;
  const int ntri = static_cast<int>(attr.size());
  for (int t = 0; t < ntri; ++t) {
    if (attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      if (tri[static_cast<size_t>(3 * t + k)] == node) {
        tri_earth = earth;
        local = k;
        return true;
      }
    }
    ++earth;
  }
  return false;
}
bool dp1_owners(const std::vector<int>& tri, const std::vector<int>& attr, int nnode, std::vector<int>& earth_tri,
                std::vector<int>& local, std::string& error) {
  earth_tri.assign(static_cast<size_t>(nnode), -1);
  local.assign(static_cast<size_t>(nnode), -1);
  if (nnode < 1 || tri.size() % 3 != 0 || attr.size() != tri.size() / 3) {
    error = "DP1 ownership does not match mesh";
    return false;
  }
  int earth = 0;
  const int ntri = static_cast<int>(attr.size());
  for (int t = 0; t < ntri; ++t) {
    if (attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      const int id = tri[static_cast<size_t>(3 * t + k)];
      if (id < 0 || id >= nnode) {
        error = "DP1 ownership node out of bounds";
        return false;
      }
      if (earth_tri[static_cast<size_t>(id)] < 0) {
        earth_tri[static_cast<size_t>(id)] = earth;
        local[static_cast<size_t>(id)] = k;
      }
    }
    ++earth;
  }
  error.clear();
  return true;
}
bool dp1_paint(const ForwardMesh& mesh, const RectBlock* blocks, int nblock, double background_rho,
               std::vector<double>& m, std::string& error) {
  if (!(background_rho > 0.0) || !std::isfinite(background_rho)) {
    error = "background resistivity must be positive";
    return false;
  }
  if (nblock < 0 || (nblock > 0 && blocks == nullptr) || mesh.tri.size() % 3 != 0 ||
      mesh.attr.size() != mesh.tri.size() / 3 || mesh.y.size() != mesh.z.size()) {
    error = "DP1 assignment does not match mesh";
    return false;
  }
  m.clear();
  const int ntri = static_cast<int>(mesh.attr.size());
  const int nnode = static_cast<int>(mesh.y.size());
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    double cy = 0, cz = 0;
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= nnode) {
        error = "DP1 assignment node out of bounds";
        return false;
      }
      cy += mesh.y[static_cast<size_t>(id[k])];
      cz += mesh.z[static_cast<size_t>(id[k])];
    }
    const int block = owning_block(cy / 3.0, cz / 3.0, blocks, nblock);
    const double rho = block >= 0 ? blocks[block].rho : background_rho;
    if (!(rho > 0.0) || !std::isfinite(rho)) {
      error = "DP1 assigned resistivity must be positive";
      return false;
    }
    const double log10_rho = std::log10(rho);
    m.push_back(log10_rho);
    m.push_back(log10_rho);
    m.push_back(log10_rho);
  }
  if (m.empty()) {
    error = "mesh contains no earth triangles";
    return false;
  }
  error.clear();
  return true;
}
double dp1_unit(const Mesh& mesh, double length_m, double jump_s) {
  if (!(length_m > 0.0) || !(jump_s > 0.0) || mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) {
    throw std::invalid_argument("length");
  }
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  const double inv_l2 = 1.0 / (length_m * length_m);
  double phi = 0;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k)
      if (id[k] < 0 || id[k] >= n) throw std::invalid_argument("index");
    const double y0 = mesh.y[static_cast<size_t>(id[0])];
    const double z0 = mesh.z[static_cast<size_t>(id[0])];
    const double y1 = mesh.y[static_cast<size_t>(id[1])];
    const double z1 = mesh.z[static_cast<size_t>(id[1])];
    const double y2 = mesh.y[static_cast<size_t>(id[2])];
    const double z2 = mesh.z[static_cast<size_t>(id[2])];
    const double twice = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
    const double area = 0.5 * std::abs(twice);
    if (area > 0.0) phi += area * inv_l2;
  }
  const double hyp = std::sqrt(jump_s * jump_s + 1.0);
  return phi * (hyp - jump_s);
}
void assemble_dp1(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double length_m,
                  double weight_y, double weight_z, double jump_s, double& phi, std::vector<double>& grad,
                  ModelHessian& out) {
  if (!(length_m > 0.0)) throw std::invalid_argument("length");
  if (!(jump_s > 0.0)) throw std::invalid_argument("jump");
  if (mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) throw std::invalid_argument("size");
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  const int n = 3 * ntri;
  if (static_cast<int>(m.size()) != n || m_ref.size() != m.size()) throw std::invalid_argument("size");
  const double ly2 = (length_m * weight_y) * (length_m * weight_y);
  const double lz2 = (length_m * weight_z) * (length_m * weight_z);
  const double inv_l2 = 1.0 / (length_m * length_m);
  phi = 0;
  grad.assign(static_cast<size_t>(n), 0.0);
  std::map<std::pair<int, int>, double> trip;
  std::map<std::pair<int, int>, EdgeSide> open_edge;
  std::set<std::pair<int, int>> used_edge;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k)
      if (id[k] < 0 || id[k] >= nnode) throw std::invalid_argument("index");
    const double y0 = mesh.y[static_cast<size_t>(id[0])];
    const double z0 = mesh.z[static_cast<size_t>(id[0])];
    const double y1 = mesh.y[static_cast<size_t>(id[1])];
    const double z1 = mesh.z[static_cast<size_t>(id[1])];
    const double y2 = mesh.y[static_cast<size_t>(id[2])];
    const double z2 = mesh.z[static_cast<size_t>(id[2])];
    const double twice = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
    const double area = 0.5 * std::abs(twice);
    if (!(area > 0.0)) continue;
    const double dny[3] = {(z1 - z2) / twice, (z2 - z0) / twice, (z0 - z1) / twice};
    const double dnz[3] = {(y2 - y1) / twice, (y0 - y2) / twice, (y1 - y0) / twice};
    const int base = 3 * t;
    double my = 0, mz = 0;
    double d[3];
    for (int k = 0; k < 3; ++k) {
      const double mk = m[static_cast<size_t>(base + k)];
      d[k] = mk - m_ref[static_cast<size_t>(base + k)];
      my += mk * dny[k];
      mz += mk * dnz[k];
    }
    const double q = ly2 * my * my + lz2 * mz * mz;
    const double weight = area * inv_l2;
    // Unsaturated (A/L^2)*q = A|grad m|^2 penalizes steep intra-element slopes while leaving constants free.
    const double pref = weight;
    phi += weight * q;
    // Smooth L1 at vertices: behaves linearly (~|Delta|) rather than quadratically for large contrasts.
    // Cap secant curvature at 2 (quadratic curvature) so small delta does not freeze the initial step.
    const double wvert = weight / 3.0;
    for (int a = 0; a < 3; ++a) {
      const double da = d[a];
      const double hyp = std::sqrt(jump_s * jump_s + da * da);
      phi += wvert * (hyp - jump_s);
      const double secant = 1.0 / hyp;
      const double prior_h = secant < 2.0 ? secant : 2.0;
      grad[static_cast<size_t>(base + a)] +=
          pref * (2.0 * ly2 * my * dny[a] + 2.0 * lz2 * mz * dnz[a]) + wvert * (da / hyp);
      for (int b = 0; b < 3; ++b) {
        const double h = pref * (2.0 * ly2 * dny[a] * dny[b] + 2.0 * lz2 * dnz[a] * dnz[b]);
        add_entry(trip, base + a, base + b, h);
      }
      add_entry(trip, base + a, base + a, wvert * prior_h);
    }
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va == vb) continue;
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      if (used_edge.count(key) != 0) throw std::invalid_argument("edge shared by more than two triangles");
      const int slot_lo = slot_of(id, va);
      const int slot_hi = slot_of(id, vb);
      if (slot_lo < 0 || slot_hi < 0) throw std::invalid_argument("index");
      std::map<std::pair<int, int>, EdgeSide>::iterator it = open_edge.find(key);
      if (it == open_edge.end()) {
        EdgeSide side;
        side.tri = t;
        side.slot_lo = slot_lo;
        side.slot_hi = slot_hi;
        side.area = area;
        open_edge.insert(std::make_pair(key, side));
        continue;
      }
      const EdgeSide first = it->second;
      open_edge.erase(it);
      used_edge.insert(key);
      const int t_plus = first.tri < t ? first.tri : t;
      const int t_minus = first.tri < t ? t : first.tri;
      const int plus_lo = first.tri < t ? first.slot_lo : slot_lo;
      const int plus_hi = first.tri < t ? first.slot_hi : slot_hi;
      const int minus_lo = first.tri < t ? slot_lo : first.slot_lo;
      const int minus_hi = first.tri < t ? slot_hi : first.slot_hi;
      const double area_plus = first.tri < t ? first.area : area;
      const double area_minus = first.tri < t ? area : first.area;
      const int ia0 = 3 * t_plus + plus_lo;
      const int ia1 = 3 * t_plus + plus_hi;
      const int ib0 = 3 * t_minus + minus_lo;
      const int ib1 = 3 * t_minus + minus_hi;
      const double d0 = m[static_cast<size_t>(ia0)] - m[static_cast<size_t>(ib0)];
      const double d1 = m[static_cast<size_t>(ia1)] - m[static_cast<size_t>(ib1)];
      // Turnover is set to data-error scale so fragmented half-decade jumps cannot
      // undercut sharp true interfaces at lambda = phi_d / phi_1.
      const double jump2 = (d0 * d0 + d0 * d1 + d1 * d1) / 3.0;
      const double scale2 = jump_s * jump_s;
      const double jden = jump2 + scale2;
      const double dsdj = scale2 / (jden * jden);
      const double w = (area_plus + area_minus) * 0.5 * inv_l2;
      phi += w * (jump2 / jden);
      const double g0 = w * dsdj * (2.0 * d0 + d1) / 3.0;
      const double g1 = w * dsdj * (2.0 * d1 + d0) / 3.0;
      grad[static_cast<size_t>(ia0)] += g0;
      grad[static_cast<size_t>(ia1)] += g1;
      grad[static_cast<size_t>(ib0)] -= g0;
      grad[static_cast<size_t>(ib1)] -= g1;
      const double h00 = w * dsdj * (2.0 / 3.0);
      const double h01 = w * dsdj * (1.0 / 3.0);
      const int ip[2] = {ia0, ia1};
      const int im[2] = {ib0, ib1};
      const double hh[2][2] = {{h00, h01}, {h01, h00}};
      for (int p = 0; p < 2; ++p) {
        for (int s = 0; s < 2; ++s) {
          add_entry(trip, ip[p], ip[s], hh[p][s]);
          add_entry(trip, im[p], im[s], hh[p][s]);
          add_entry(trip, ip[p], im[s], -hh[p][s]);
          add_entry(trip, im[p], ip[s], -hh[p][s]);
        }
      }
    }
  }
  finish_hessian(n, trip, out);
}
int dp1_chain_sigma(const std::vector<int>& tri, const std::vector<int>& attr, const std::vector<double>& m,
                    const std::vector<double>& dquad, const std::vector<double>& dvert, std::vector<double>& grad,
                    std::string& error) {
  if (tri.size() % 3 != 0 || attr.size() != tri.size() / 3) {
    error = "DP1 chain-rule mesh mismatch";
    return 1;
  }
  const int ntri = static_cast<int>(attr.size());
  int n_earth = 0;
  for (int t = 0; t < ntri; ++t)
    if (attr[static_cast<size_t>(t)] >= 0) ++n_earth;
  if (static_cast<int>(m.size()) != 3 * n_earth) {
    error = "DP1 unknown count mismatch";
    return 1;
  }
  if (static_cast<int>(dquad.size()) != ntri * 25) {
    error = "quadrature samples and derivatives mismatch";
    return 1;
  }
  std::vector<int> owner, loc;
  if (!dp1_owners(tri, attr, static_cast<int>(dvert.size()), owner, loc, error)) return 1;
  grad.assign(m.size(), 0.0);
  const double chain = -std::log(10.0);
  int earth = 0;
  for (int t = 0; t < ntri; ++t) {
    if (attr[static_cast<size_t>(t)] < 0) continue;
    const double* mm = &m[static_cast<size_t>(3 * earth)];
    for (int q = 0; q < 25; ++q) {
      double l0, l1, l2;
      dp1_barycentric(q, l0, l1, l2);
      const double mv = l0 * mm[0] + l1 * mm[1] + l2 * mm[2];
      const double sigma = std::pow(10.0, -mv);
      const double g = dquad[static_cast<size_t>(t * 25 + q)] * chain * sigma;
      if (!std::isfinite(g)) {
        error = "DP1 gradient is non-finite";
        return 1;
      }
      grad[static_cast<size_t>(3 * earth)] += g * l0;
      grad[static_cast<size_t>(3 * earth + 1)] += g * l1;
      grad[static_cast<size_t>(3 * earth + 2)] += g * l2;
    }
    ++earth;
  }
  for (size_t i = 0; i < dvert.size(); ++i) {
    if (dvert[i] == 0.0) continue;
    const int e = owner[i];
    const int k = loc[i];
    if (e < 0 || k < 0) continue;
    const double mv = m[static_cast<size_t>(3 * e + k)];
    const double sigma = std::pow(10.0, -mv);
    const double g = dvert[i] * chain * sigma;
    if (!std::isfinite(g)) {
      error = "DP1 gradient is non-finite";
      return 1;
    }
    grad[static_cast<size_t>(3 * e + k)] += g;
  }
  error.clear();
  return 0;
}
bool dp1_flatten(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double jump_s,
                 std::vector<double>& out) {
  out = m;
  if (!(jump_s > 0.0) || mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) return false;
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  if (static_cast<int>(m.size()) != 3 * ntri || m_ref.size() != m.size()) return false;
  std::vector<double> mean(static_cast<size_t>(ntri), 0.0), ref(static_cast<size_t>(ntri), 0.0),
      area(static_cast<size_t>(ntri), 0.0);
  std::vector<char> hot(static_cast<size_t>(ntri), 0);
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k)
      if (id[k] < 0 || id[k] >= nnode) return false;
    const double twice = (mesh.y[static_cast<size_t>(id[1])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[2])] - mesh.z[static_cast<size_t>(id[0])]) -
                         (mesh.y[static_cast<size_t>(id[2])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[1])] - mesh.z[static_cast<size_t>(id[0])]);
    area[static_cast<size_t>(t)] = 0.5 * std::abs(twice);
    for (int k = 0; k < 3; ++k) {
      mean[static_cast<size_t>(t)] += m[static_cast<size_t>(3 * t + k)];
      ref[static_cast<size_t>(t)] += m_ref[static_cast<size_t>(3 * t + k)];
    }
    mean[static_cast<size_t>(t)] /= 3.0;
    ref[static_cast<size_t>(t)] /= 3.0;
    if (area[static_cast<size_t>(t)] > 0.0 && std::abs(mean[static_cast<size_t>(t)] - ref[static_cast<size_t>(t)]) >= 1.0)
      hot[static_cast<size_t>(t)] = 1;
  }
  std::vector<int> parent(static_cast<size_t>(ntri));
  for (int t = 0; t < ntri; ++t) parent[static_cast<size_t>(t)] = t;
  auto find = [&](int t) {
    int p = t;
    while (parent[static_cast<size_t>(p)] != p) p = parent[static_cast<size_t>(p)];
    while (t != p) {
      const int next = parent[static_cast<size_t>(t)];
      parent[static_cast<size_t>(t)] = p;
      t = next;
    }
    return p;
  };
  std::map<std::pair<int, int>, int> open_edge;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va == vb) continue;
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, int>::iterator it = open_edge.find(key);
      if (it == open_edge.end()) {
        open_edge.insert(std::make_pair(key, t));
        continue;
      }
      const int other = it->second;
      open_edge.erase(it);
      if (!hot[static_cast<size_t>(t)] || !hot[static_cast<size_t>(other)]) continue;
      if (std::abs(mean[static_cast<size_t>(t)] - mean[static_cast<size_t>(other)]) > 1.0) continue;
      const int a = find(t);
      const int b = find(other);
      if (a != b) parent[static_cast<size_t>(a)] = b;
    }
  }
  std::map<int, std::vector<int>> group;
  for (int t = 0; t < ntri; ++t) {
    if (!hot[static_cast<size_t>(t)]) continue;
    group[find(t)].push_back(t);
  }
  bool changed = false;
  for (std::map<int, std::vector<int>>::const_iterator it = group.begin(); it != group.end(); ++it) {
    const std::vector<int>& members = it->second;
    if (members.size() < 2) continue;
    double lo = mean[static_cast<size_t>(members[0])];
    double hi = lo;
    double wsum = 0, msum = 0;
    for (size_t i = 0; i < members.size(); ++i) {
      const double mu = mean[static_cast<size_t>(members[i])];
      lo = std::min(lo, mu);
      hi = std::max(hi, mu);
      const double w = area[static_cast<size_t>(members[i])];
      wsum += w;
      msum += w * mu;
    }
    if (!(hi - lo > jump_s) || !(wsum > 0.0)) continue;
    const double value = msum / wsum;
    for (size_t i = 0; i < members.size(); ++i) {
      for (int k = 0; k < 3; ++k) out[static_cast<size_t>(3 * members[i] + k)] = value;
    }
    changed = true;
  }
  return changed;
}
bool dp1_depth_below_ground(const ForwardMesh& mesh, std::vector<double>& depth, std::string& error) {
  depth.clear();
  error.clear();
  if (mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0 || mesh.attr.size() != mesh.tri.size() / 3) {
    error = "incomplete mesh file";
    return false;
  }
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  std::map<std::pair<int, int>, std::pair<int, int>> edge;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va < 0 || vb < 0 || va >= nnode || vb >= nnode || va == vb) {
        error = "triangle vertex index out of bounds";
        return false;
      }
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, std::pair<int, int>>::iterator it = edge.find(key);
      if (it == edge.end()) edge.insert(std::make_pair(key, std::make_pair(t, -1)));
      else if (it->second.second < 0) it->second.second = t;
    }
  }
  std::vector<char> on_ground(static_cast<size_t>(nnode), 0);
  for (std::map<std::pair<int, int>, std::pair<int, int>>::const_iterator it = edge.begin(); it != edge.end(); ++it) {
    if (it->second.second < 0) continue;
    const bool air_a = mesh.attr[static_cast<size_t>(it->second.first)] < 0;
    const bool air_b = mesh.attr[static_cast<size_t>(it->second.second)] < 0;
    if (air_a == air_b) continue;
    on_ground[static_cast<size_t>(it->first.first)] = 1;
    on_ground[static_cast<size_t>(it->first.second)] = 1;
  }
  std::vector<std::pair<double, double>> raw;
  for (int i = 0; i < nnode; ++i) {
    if (!on_ground[static_cast<size_t>(i)]) continue;
    raw.push_back(std::make_pair(mesh.y[static_cast<size_t>(i)], mesh.z[static_cast<size_t>(i)]));
  }
  std::sort(raw.begin(), raw.end());
  std::vector<double> ys, zs;
  for (size_t i = 0; i < raw.size(); ++i) {
    if (!ys.empty() && std::abs(raw[i].first - ys.back()) <= 1.0e-3) {
      zs.back() = std::min(zs.back(), raw[i].second);
      continue;
    }
    ys.push_back(raw[i].first);
    zs.push_back(raw[i].second);
  }
  if (ys.size() < 2) {
    error = "mesh contains no surface interface";
    return false;
  }
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    double cy = 0, cz = 0;
    for (int k = 0; k < 3; ++k) {
      cy += mesh.y[static_cast<size_t>(id[k])];
      cz += mesh.z[static_cast<size_t>(id[k])];
    }
    cy /= 3.0;
    cz /= 3.0;
    double gz = zs.front();
    if (cy >= ys.back()) gz = zs.back();
    else if (cy > ys.front()) {
      const std::vector<double>::iterator hi = std::upper_bound(ys.begin(), ys.end(), cy);
      const int b = static_cast<int>(hi - ys.begin());
      const int a = b - 1;
      const double span = ys[static_cast<size_t>(b)] - ys[static_cast<size_t>(a)];
      const double w = span > 0.0 ? (cy - ys[static_cast<size_t>(a)]) / span : 0.0;
      gz = zs[static_cast<size_t>(a)] + w * (zs[static_cast<size_t>(b)] - zs[static_cast<size_t>(a)]);
    }
    depth.push_back(cz - gz);
  }
  if (depth.empty()) {
    error = "mesh contains no earth triangles";
    return false;
  }
  return true;
}
int dp1_half_peak(const Mesh& mesh, const std::vector<double>& grad, const std::vector<double>& m,
                  const std::vector<double>& prior, double jump_s, double z_min, int sign, std::vector<int>& triangles,
                  const std::vector<double>* below, bool include_offset) {
  triangles.clear();
  if ((sign != 1 && sign != -1) || !(jump_s > 0.0)) return 0;
  if (mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) return 0;
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  if (static_cast<int>(grad.size()) != 3 * ntri || m.size() != grad.size() || prior.size() != m.size()) return 0;
  if (below != nullptr && static_cast<int>(below->size()) != ntri) return 0;
  std::vector<std::vector<int>> nbr(static_cast<size_t>(ntri));
  std::map<std::pair<int, int>, int> open_edge;
  std::vector<double> directed(static_cast<size_t>(ntri), 0.0), depth(static_cast<size_t>(ntri), 0.0);
  std::vector<char> near(static_cast<size_t>(ntri), 0);
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    double gz = 0, gm = 0, gp = 0, gg = 0;
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= nnode) return 0;
      gz += mesh.z[static_cast<size_t>(id[k])];
      gm += m[static_cast<size_t>(3 * t + k)];
      gp += prior[static_cast<size_t>(3 * t + k)];
      gg += grad[static_cast<size_t>(3 * t + k)];
    }
    depth[static_cast<size_t>(t)] = below != nullptr ? (*below)[static_cast<size_t>(t)] : gz / 3.0;
    near[static_cast<size_t>(t)] = std::abs(gm / 3.0 - gp / 3.0) <= jump_s ? 1 : 0;
    directed[static_cast<size_t>(t)] = static_cast<double>(sign) * gg / 3.0;
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va == vb) continue;
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, int>::iterator it = open_edge.find(key);
      if (it == open_edge.end()) {
        open_edge.insert(std::make_pair(key, t));
        continue;
      }
      const int other = it->second;
      open_edge.erase(it);
      nbr[static_cast<size_t>(t)].push_back(other);
      nbr[static_cast<size_t>(other)].push_back(t);
    }
  }
  double peak = 0;
  bool have = false;
  for (int t = 0; t < ntri; ++t) {
    if (!(include_offset || near[static_cast<size_t>(t)]) || !(depth[static_cast<size_t>(t)] > z_min)) continue;
    if (directed[static_cast<size_t>(t)] > peak) {
      peak = directed[static_cast<size_t>(t)];
      have = true;
    }
  }
  if (!have || !(peak > 0.0)) return 0;
  const double floor = 0.5 * peak;
  std::vector<char> mask(static_cast<size_t>(ntri), 0), seen(static_cast<size_t>(ntri), 0);
  for (int t = 0; t < ntri; ++t)
    mask[static_cast<size_t>(t)] = (include_offset || near[static_cast<size_t>(t)]) &&
                                   depth[static_cast<size_t>(t)] > z_min && directed[static_cast<size_t>(t)] > floor;
  std::vector<int> best;
  for (int seed = 0; seed < ntri; ++seed) {
    if (!mask[static_cast<size_t>(seed)] || seen[static_cast<size_t>(seed)]) continue;
    std::vector<int> comp;
    std::vector<int> queue(1, seed);
    seen[static_cast<size_t>(seed)] = 1;
    for (size_t q = 0; q < queue.size(); ++q) {
      const int t = queue[q];
      comp.push_back(t);
      const std::vector<int>& nb = nbr[static_cast<size_t>(t)];
      for (size_t i = 0; i < nb.size(); ++i) {
        const int other = nb[i];
        if (!mask[static_cast<size_t>(other)] || seen[static_cast<size_t>(other)]) continue;
        seen[static_cast<size_t>(other)] = 1;
        queue.push_back(other);
      }
    }
    if (comp.size() > best.size()) best.swap(comp);
  }
  triangles.swap(best);
  return static_cast<int>(triangles.size());
}
int dp1_components(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double jump_s,
                   std::vector<Dp1Component>& out) {
  out.clear();
  if (!(jump_s > 0.0) || mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) return 0;
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  if (static_cast<int>(m.size()) != 3 * ntri || m_ref.size() != m.size()) return 0;
  std::vector<double> mean(static_cast<size_t>(ntri), 0.0), ref(static_cast<size_t>(ntri), 0.0),
      area(static_cast<size_t>(ntri), 0.0), dev(static_cast<size_t>(ntri), 0.0);
  std::vector<std::vector<int>> nbr(static_cast<size_t>(ntri));
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k)
      if (id[k] < 0 || id[k] >= nnode) return 0;
    const double twice = (mesh.y[static_cast<size_t>(id[1])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[2])] - mesh.z[static_cast<size_t>(id[0])]) -
                         (mesh.y[static_cast<size_t>(id[2])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[1])] - mesh.z[static_cast<size_t>(id[0])]);
    area[static_cast<size_t>(t)] = 0.5 * std::abs(twice);
    for (int k = 0; k < 3; ++k) {
      mean[static_cast<size_t>(t)] += m[static_cast<size_t>(3 * t + k)];
      ref[static_cast<size_t>(t)] += m_ref[static_cast<size_t>(3 * t + k)];
    }
    mean[static_cast<size_t>(t)] /= 3.0;
    ref[static_cast<size_t>(t)] /= 3.0;
    dev[static_cast<size_t>(t)] = mean[static_cast<size_t>(t)] - ref[static_cast<size_t>(t)];
  }
  std::map<std::pair<int, int>, int> open_edge;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va == vb) continue;
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, int>::iterator it = open_edge.find(key);
      if (it == open_edge.end()) {
        open_edge.insert(std::make_pair(key, t));
        continue;
      }
      const int other = it->second;
      open_edge.erase(it);
      nbr[static_cast<size_t>(t)].push_back(other);
      nbr[static_cast<size_t>(other)].push_back(t);
    }
  }
  std::vector<int> peaks;
  for (int t = 0; t < ntri; ++t) {
    if (!(area[static_cast<size_t>(t)] > 0.0) || !(std::abs(dev[static_cast<size_t>(t)]) > jump_s)) continue;
    bool higher = false;
    const std::vector<int>& nb = nbr[static_cast<size_t>(t)];
    for (size_t i = 0; i < nb.size(); ++i) {
      if (std::abs(dev[static_cast<size_t>(nb[i])]) > std::abs(dev[static_cast<size_t>(t)]) + jump_s) higher = true;
    }
    if (!higher) peaks.push_back(t);
  }
  std::sort(peaks.begin(), peaks.end(), [&](int a, int b) {
    return std::abs(dev[static_cast<size_t>(a)]) > std::abs(dev[static_cast<size_t>(b)]);
  });
  std::vector<char> claimed(static_cast<size_t>(ntri), 0);
  for (size_t p = 0; p < peaks.size(); ++p) {
    const int seed = peaks[p];
    if (claimed[static_cast<size_t>(seed)]) continue;
    const double peak_m = mean[static_cast<size_t>(seed)];
    Dp1Component g;
    std::vector<int> queue(1, seed);
    claimed[static_cast<size_t>(seed)] = 1;
    for (size_t q = 0; q < queue.size(); ++q) {
      const int t = queue[q];
      g.triangles.push_back(t);
      g.area += area[static_cast<size_t>(t)];
      g.mean += area[static_cast<size_t>(t)] * mean[static_cast<size_t>(t)];
      g.ref += area[static_cast<size_t>(t)] * ref[static_cast<size_t>(t)];
      const std::vector<int>& nb = nbr[static_cast<size_t>(t)];
      for (size_t i = 0; i < nb.size(); ++i) {
        const int other = nb[i];
        if (claimed[static_cast<size_t>(other)]) continue;
        if (!(std::abs(dev[static_cast<size_t>(other)]) > jump_s)) continue;
        const double dist_peak = std::abs(mean[static_cast<size_t>(other)] - peak_m);
        const double dist_ref = std::abs(dev[static_cast<size_t>(other)]);
        if (!(dist_peak < dist_ref)) continue;
        claimed[static_cast<size_t>(other)] = 1;
        queue.push_back(other);
      }
    }
    if (!(g.area > 0.0)) continue;
    g.mean /= g.area;
    g.ref /= g.area;
    out.push_back(g);
  }
  std::sort(out.begin(), out.end(), [](const Dp1Component& a, const Dp1Component& b) {
    return std::abs(a.mean - a.ref) > std::abs(b.mean - b.ref);
  });
  if (out.size() > 6) out.resize(6);
  return static_cast<int>(out.size());
}
void dp1_bound_map(double m, double lo, double hi, double& used, double& penalty, double& dpenalty) {
  if (m < lo) {
    const double gap = lo - m;
    used = lo;
    penalty = gap * gap;
    dpenalty = -2.0 * gap;
    return;
  }
  if (m > hi) {
    const double gap = m - hi;
    used = hi;
    penalty = gap * gap;
    dpenalty = 2.0 * gap;
    return;
  }
  used = m;
  penalty = 0.0;
  dpenalty = 0.0;
}
}
