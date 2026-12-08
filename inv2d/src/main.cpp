// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert.hpp"
#include <cstdlib>
#include <iostream>
#include <string>
int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: inv2d <control_file>\n";
    return 2;
  }
  const char* env = std::getenv("INV2D_MT2D_LIB");
  inv2d::InvertStatus status;
  const int code = inv2d::invert_control(argv[1], env == nullptr ? std::string() : std::string(env), status);
  if (code == 0) {
    std::cout << status.stop << "\nrms " << status.rms << "\n";
  } else if (!status.message.empty()) {
    std::cerr << status.message << "\n";
  }
  return code;
}
