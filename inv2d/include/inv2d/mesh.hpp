// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include <vector>
namespace inv2d {
// Earth-only triangulation (y along profile, z positive downward).
struct Mesh {
  std::vector<double> y;
  std::vector<double> z;
  std::vector<int> tri;
};
}
