// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/uarray.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <fstream>
#include <type_traits>
#include "generic/array/uarray.h"
#include "generic/device/forall.h"

namespace mdecpp {

template <typename T>
void UArray<T>::Print(std::ostream& os, int width) const {
  os << '[';
  for (int i = 0; i < size_; i++) {
    PPrint(os, data_[i]);
    if (i != GetSize() - 1) os << ", ";
  }
  os << ']' << '\n';
}

template <typename T>
void UArray<T>::Save(std::ostream& os, int fmt) const {
  if (fmt == 0) {
    os << size_ << '\n';
  }
  for (int i = 0; i < size_; i++) {
    os << operator[](i) << '\n';
  }
}

template <typename T>
void UArray<T>::Load(std::istream& in, int fmt) {
  if (fmt == 0) {
    int new_size;
    in >> new_size;
    SetSize(new_size);
  }
  for (int i = 0; i < size_; i++) {
    in >> operator[](i);
  }
}

template <typename T>
T UArray<T>::Max() const {
  MDECPP_ASSERT(size_ > 0, "UArray is empty with size " << size_);

  T max = operator[](0);
  for (int i = 1; i < size_; i++) {
    if (max < operator[](i)) {
      max = operator[](i);
    }
  }

  return max;
}

template <typename T>
T UArray<T>::Min() const {
  MDECPP_ASSERT(size_ > 0, "UArray is empty with size " << size_);

  T min = operator[](0);
  for (int i = 1; i < size_; i++) {
    if (operator[](i) < min) {
      min = operator[](i);
    }
  }

  return min;
}

// Partial Sum
template <typename T>
void UArray<T>::PartialSum() {
  T sum = static_cast<T>(0);
  for (int i = 0; i < size_; i++) {
    sum += operator[](i);
    operator[](i) = sum;
  }
}

template <typename T>
void UArray<T>::Abs() {
  static_assert(std::is_arithmetic<T>::value, "Use with arithmetic types!");
  const bool use_dev = UseDevice();
  const int N = size_;
  auto y = ReadWrite(use_dev);
  mdecpp::ForallSwitch(use_dev, N,
                    [=] MDECPP_HOST_DEVICE(int i) { y[i] = std::abs(y[i]); });
}

// Sum
template <typename T>
T UArray<T>::Sum() const {
  T sum = static_cast<T>(0);
  for (int i = 0; i < size_; i++) {
    sum += operator[](i);
  }

  return sum;
}

template <typename T>
int UArray<T>::IsSorted() const {
  T val_prev = operator[](0), val;
  for (int i = 1; i < size_; i++) {
    val = operator[](i);
    if (val < val_prev) {
      return 0;
    }
    val_prev = val;
  }

  return 1;
}

template class UArray<char>;
template class UArray<int>;
template class UArray<real_t>;

}  // namespace mdecpp
