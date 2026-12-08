#pragma once
#include "inv2d/datum.hpp"
#include <vector>
namespace inv2d {
double data_term(const std::vector<Datum>& data, const std::vector<double>& predicted);
double rms(const std::vector<Datum>& data, const std::vector<double>& predicted);
}
