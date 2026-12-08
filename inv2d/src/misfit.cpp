#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include <cmath>
#include <stdexcept>
namespace inv2d {
double data_term(const std::vector<Datum>& data, const std::vector<double>& predicted) {
  if (data.size() != predicted.size()) throw std::invalid_argument("size");
  double s = 0.0;
  for (size_t i = 0; i < data.size(); ++i) {
    const bool phase = data[i].q == Quantity::PhaseTe || data[i].q == Quantity::PhaseTm;
    const double numer = phase ? phase_delta(data[i].value, predicted[i]) : data[i].value - predicted[i];
    const double r = numer / data[i].sigma;
    s += r * r;
  }
  return s;
}
double rms(const std::vector<Datum>& data, const std::vector<double>& predicted) {
  if (data.empty()) throw std::invalid_argument("empty");
  return std::sqrt(data_term(data, predicted) / static_cast<double>(data.size()));
}
}
