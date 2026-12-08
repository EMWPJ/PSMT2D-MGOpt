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
