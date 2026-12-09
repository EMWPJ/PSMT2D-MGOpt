// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include "inv2d/datum.hpp"
#include <string>
#include <vector>
namespace inv2d {
struct SurveyStatus {
  bool ok;
  std::string reason;
  double length_m;
  int n_station;
  int n_data;
};
SurveyStatus check_survey(const std::vector<Datum>& data, const std::vector<double>& mesh_station_x_m);
}