// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include "inv2d/datum.hpp"
#include <vector>
namespace inv2d {
double data_term(const std::vector<Datum>& data, const std::vector<double>& predicted);
double rms(const std::vector<Datum>& data, const std::vector<double>& predicted);
}
