// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include "inv2d/datum.hpp"
#include "inv2d/forward.hpp"
#include <string>
#include <vector>
namespace inv2d {
std::vector<Datum> read_modem_list(const std::string& path, std::string& error);
// Writes predicted responses preserving input ModEM format, units, headers, and ignored blocks.
bool write_predicted_list(const std::string& observation_path, const std::vector<Prediction>& predicted,
                          const std::string& output_path, std::string& error);
}
