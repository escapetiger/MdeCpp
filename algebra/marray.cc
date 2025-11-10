// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/marray.cc
// Author: Yi Cai
// ============================================================================

#include "algebra/marray.h"

namespace mdecpp {

template <typename T, typename ShapeType, typename LayoutPolicy>
void MArray<T, ShapeType, LayoutPolicy>::PrintImpl(std::ostream& os, int axis,
                                                   int offset,
                                                   int indent) const {
  const int limit = PrintFlag<T>::kLimit;
  int size = span_.Extent(axis);
  int ellipsis_start = limit / 2;
  int ellipsis_end = size - (limit / 2);
  if (axis == Rank() - 1) {
    os << "[";
    for (int i = 0; i < size; ++i) {
      if (size > limit && i == ellipsis_start) {
        os << "...";
        i = ellipsis_end - 1;
      } else {
        MdeCppPrint(os, memory_[offset + i]);
        if (i < size - 1) os << ", ";
      }
    }
    os << "]";
  } else {
    os << "[";
    int stride = 1;
    for (int i = axis + 1; i < Rank(); ++i) {
      stride *= span_.Extent(i);
    }
    for (int i = 0; i < size; ++i) {
      if (size > limit && i == ellipsis_start) {
        i = ellipsis_end - 1;
        if (i > 0) {
          os << ",\n";
          for (int j = 0; j < indent + 1; ++j) {
            os << ' ';
          }
          os << "...\n";
          for (int j = 0; j < indent + 1; ++j) {
            os << ' ';
          }
        }
      } else {
        if (i > 0) {
          os << ",\n";
          for (int j = 0; j < indent + 1; ++j) {
            os << ' ';
          }
        }
      }
      PrintImpl(os, axis + 1, offset + i * stride, indent + 1);
    }
    os << "]";
  }
  if (axis == 0) os << "\n";
}

template <typename T, typename ShapeType, typename LayoutPolicy>
void MArray<T, ShapeType, LayoutPolicy>::Save(std::ostream& out,
                                              int fmt) const {
  if (fmt == 0) {
    out << Rank() << " ";
    for (int i = 0; i < Rank(); ++i) {
      out << Extent(i) << " ";
    }
    out << std::endl;
  }

  const T* data = HostRead();
  for (int i = 0; i < Size(); ++i) {
    out << data[i];
    if (i < Size() - 1) out << " ";
  }
  out << std::endl;
}

template <typename T, typename ShapeType, typename LayoutPolicy>
void MArray<T, ShapeType, LayoutPolicy>::Load(std::istream& in, int fmt) {
  if (fmt == 0) {
    int rank;
    in >> rank;
    MDECPP_ASSERT(rank == Rank(), "rank mismatch");

    if constexpr (ShapeType::DynamicRank() > 0) {
      int extents[Rank()];
      for (int i = 0; i < Rank(); ++i) {
        in >> extents[i];
      }
      if constexpr (Rank() == 1) {
        SetShape(shape_type(extents[0]));
      } else if constexpr (Rank() == 2) {
        SetShape(shape_type(extents[0], extents[1]));
      } else if constexpr (Rank() == 3) {
        SetShape(shape_type(extents[0], extents[1], extents[2]));
      }
    }
  }

  T* data = HostWrite();
  for (int i = 0; i < Size(); ++i) {
    in >> data[i];
  }
}

// Explicit template instantiations for common types
#define MDECPP_MAKE_DYNAMIC_MARRAY_INSTANTIATIONS(Type, Suffix) \
  template class MArray<Type, Shape<kDynamicExtent>>;        \
  template class MArray<Type, Shape<kDynamicExtent, kDynamicExtent>>;

#define MDECPP_MAKE_STATIC_MARRAY_INSTANTIATIONS(Type, Suffix, Size) \
  template class MArray<Type, Shape<Size>>;                       \
  template class MArray<Type, Shape<Size, Size>>;

// Generate instantiations of dynamic-size arrays
MDECPP_MAKE_DYNAMIC_MARRAY_INSTANTIATIONS(int, i)
MDECPP_MAKE_DYNAMIC_MARRAY_INSTANTIATIONS(real_t, r)

// Generate instantiations of static-size arrays
MDECPP_MAKE_STATIC_MARRAY_INSTANTIATIONS(int, i, 1)
MDECPP_MAKE_STATIC_MARRAY_INSTANTIATIONS(int, i, 2)
MDECPP_MAKE_STATIC_MARRAY_INSTANTIATIONS(int, i, 3)
MDECPP_MAKE_STATIC_MARRAY_INSTANTIATIONS(real_t, r, 1)
MDECPP_MAKE_STATIC_MARRAY_INSTANTIATIONS(real_t, r, 2)
MDECPP_MAKE_STATIC_MARRAY_INSTANTIATIONS(real_t, r, 3)

}  // namespace mdecpp
