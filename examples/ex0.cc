
#include "mdecpp.h"

using mdecpp::SMatrix;

int main(int argc, char const* argv[]) {
  SMatrix<double, 4, 4> A1;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      A1(i, j) = static_cast<double>(i * 4 + j);
    }
  }
  A1.Print();

  SMatrix<double, 4, 4> A2;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      A2(i, j) = static_cast<double>(i * 4 + j);
    }
  }
  A2.Print();
  return 0;
}
