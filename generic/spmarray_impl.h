// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/spmarray_impl.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GENERIC_SPMARRAY_IMPL_H_
#define MDECPP_GENERIC_SPMARRAY_IMPL_H_

/// @file spmarray_impl.h
/// @brief Implementation of SparseMArray methods
///
/// This file contains the implementations of SparseMArray member functions.
/// It should be included at the end of spmarray.h.

#include "generic/spmarray.h"

namespace mdecpp {

// ==========================================================================
// Sparse-Specific Interface Implementation
// ==========================================================================

template <typename T, typename Shape, typename Layout>
void SparseMArray<T, Shape, Layout>::Reserve(int capacity) {
  values_.Reserve(capacity);
  map_.Reserve(capacity);
}

template <typename T, typename Shape, typename Layout>
void SparseMArray<T, Shape, Layout>::Clear() {
  values_.DeleteAll();
  map_.Clear();
}

template <typename T, typename Shape, typename Layout>
void SparseMArray<T, Shape, Layout>::Insert(const UArray<int>& indices,
                                            const T& value) {
  const int rank = GetRank();
  MDECPP_ASSERT(indices.GetSize() == rank,
                "Indices size must match array rank");

  // Validate indices
  const int* idx_data = indices.HostRead();
  for (int d = 0; d < rank; ++d) {
    MDECPP_ASSERT(idx_data[d] >= 0 && idx_data[d] < GetExtent(d),
                  "Index out of bounds");
  }

  // Only SparseLayoutStride (COO) supports direct insertion
  if constexpr (std::is_same<Layout, SparseLayoutStride>::value) {
    const int nnz = map_.GetNNZ();
    for (int d = 0; d < rank; ++d) {
      map_.GetIndices(d).Append(idx_data[d]);
    }
    values_.Append(value);
    map_.SetNNZ(nnz + 1);
  } else {
    MDECPP_VERIFY(
        false,
        "Direct insertion only supported for SparseLayoutStride (COO). "
        "Use SetFromTuples() or convert from COO format.");
  }
}

template <typename T, typename Shape, typename Layout>
void SparseMArray<T, Shape, Layout>::Insert(int row, int col, const T& value) {
  MDECPP_ASSERT(GetRank() == 2, "2D Insert() requires rank == 2");
  UArray<int> indices({row, col});
  Insert(indices, value);
}

template <typename T, typename Shape, typename Layout>
template <typename Iterator>
void SparseMArray<T, Shape, Layout>::SetFromTuples(Iterator begin,
                                                   Iterator end) {
  // Clear existing data
  Clear();

  // Count tuples
  const int num_tuples = std::distance(begin, end);
  if (num_tuples == 0) {
    return;
  }

  const int rank = GetRank();

  // For COO format, directly append tuples
  if constexpr (std::is_same<Layout, SparseLayoutStride>::value) {
    Reserve(num_tuples);
    for (auto it = begin; it != end; ++it) {
      MDECPP_ASSERT(it->indices.GetSize() == rank,
                    "Tuple indices size must match array rank");
      const int* idx_data = it->indices.HostRead();
      for (int d = 0; d < rank; ++d) {
        map_.GetIndices(d).Append(idx_data[d]);
      }
      values_.Append(it->value);
    }
    map_.SetNNZ(num_tuples);
  } else {
    // For compressed formats, convert from tuples
    std::vector<SparseTuple<T>> tuples(begin, end);
    std::sort(tuples.begin(), tuples.end());

    // Allocate storage
    Reserve(num_tuples);
    values_.SetSize(num_tuples);

    // Build compressed format
    if constexpr (std::is_same<Layout, SparseLayoutRight>::value) {
      // Compress first dimension
      const int outer_extent = GetExtent(0);
      auto& outer_ptr = map_.GetOuterPtr();
      outer_ptr.SetSize(outer_extent + 1);

      // Count non-zeros per outer index
      for (int i = 0; i <= outer_extent; ++i) {
        outer_ptr[i] = 0;
      }
      for (const auto& t : tuples) {
        outer_ptr[t.indices[0] + 1]++;
      }

      // Cumulative sum
      for (int i = 1; i <= outer_extent; ++i) {
        outer_ptr[i] += outer_ptr[i - 1];
      }

      // Fill inner indices and values
      for (int d = 1; d < rank; ++d) {
        map_.GetInnerIndices(d - 1).SetSize(num_tuples);
      }

      for (const auto& t : tuples) {
        const int idx = outer_ptr[t.indices[0]]++;
        for (int d = 1; d < rank; ++d) {
          map_.GetInnerIndices(d - 1)[idx] = t.indices[d];
        }
        values_[idx] = t.value;
      }

      // Restore outer pointers
      for (int i = outer_extent; i > 0; --i) {
        outer_ptr[i] = outer_ptr[i - 1];
      }
      outer_ptr[0] = 0;

    } else if constexpr (std::is_same<Layout, SparseLayoutLeft>::value) {
      // Compress last dimension - sort by last index first
      std::sort(tuples.begin(), tuples.end(),
                [rank](const SparseTuple<T>& a, const SparseTuple<T>& b) {
                  // Compare last dimension first, then rest
                  if (a.indices[rank - 1] != b.indices[rank - 1]) {
                    return a.indices[rank - 1] < b.indices[rank - 1];
                  }
                  return a.indices < b.indices;
                });

      const int outer_extent = GetExtent(rank - 1);
      auto& outer_ptr = map_.GetOuterPtr();
      outer_ptr.SetSize(outer_extent + 1);

      // Count non-zeros per outer index (last dimension)
      for (int i = 0; i <= outer_extent; ++i) {
        outer_ptr[i] = 0;
      }
      for (const auto& t : tuples) {
        outer_ptr[t.indices[rank - 1] + 1]++;
      }

      // Cumulative sum
      for (int i = 1; i <= outer_extent; ++i) {
        outer_ptr[i] += outer_ptr[i - 1];
      }

      // Fill inner indices (first rank-1 dimensions) and values
      for (int d = 0; d < rank - 1; ++d) {
        map_.GetInnerIndices(d).SetSize(num_tuples);
      }

      for (const auto& t : tuples) {
        const int idx = outer_ptr[t.indices[rank - 1]]++;
        for (int d = 0; d < rank - 1; ++d) {
          map_.GetInnerIndices(d)[idx] = t.indices[d];
        }
        values_[idx] = t.value;
      }

      // Restore outer pointers
      for (int i = outer_extent; i > 0; --i) {
        outer_ptr[i] = outer_ptr[i - 1];
      }
      outer_ptr[0] = 0;
    }

    map_.SetNNZ(num_tuples);
    map_.SetCompressed(true);
  }
}

template <typename T, typename Shape, typename Layout>
void SparseMArray<T, Shape, Layout>::Finalize() {
  if constexpr (std::is_same<Layout, SparseLayoutStride>::value) {
    // Sort COO tuples
    const int nnz = GetNNZ();
    if (nnz == 0) return;

    const int rank = GetRank();

    // Create index array for sorting
    std::vector<int> sort_indices(nnz);
    for (int i = 0; i < nnz; ++i) {
      sort_indices[i] = i;
    }

    // Get references to index arrays
    std::vector<const UArray<int>*> index_refs(rank);
    for (int d = 0; d < rank; ++d) {
      index_refs[d] = &map_.GetIndices(d);
    }

    // Sort indices based on lexicographic ordering of all dimensions
    std::sort(sort_indices.begin(), sort_indices.end(), [&](int i, int j) {
      for (int d = 0; d < rank; ++d) {
        const int idx_i = (*index_refs[d])[i];
        const int idx_j = (*index_refs[d])[j];
        if (idx_i != idx_j) {
          return idx_i < idx_j;
        }
      }
      return false;  // Equal indices
    });

    // Reorder all arrays
    std::vector<UArray<int>> new_indices(rank);
    for (int d = 0; d < rank; ++d) {
      new_indices[d].SetSize(nnz);
    }
    UArray<T> new_values(nnz);

    for (int i = 0; i < nnz; ++i) {
      const int old_idx = sort_indices[i];
      for (int d = 0; d < rank; ++d) {
        new_indices[d][i] = map_.GetIndices(d)[old_idx];
      }
      new_values[i] = values_[old_idx];
    }

    // Update map and values
    for (int d = 0; d < rank; ++d) {
      map_.GetIndices(d) = new_indices[d];
    }
    values_ = new_values;

    // TODO: Sum duplicates if needed

    map_.SetCompressed(true);
  }
}

template <typename T, typename Shape, typename Layout>
void SparseMArray<T, Shape, Layout>::Compress() {
  Finalize();
}

// ==========================================================================
// Format Conversion Implementation
// ==========================================================================

template <typename T, typename Shape, typename Layout>
template <typename TargetLayout>
SparseMArray<T, Shape, TargetLayout> SparseMArray<T, Shape, Layout>::ToLayout()
    const {
  const int rank = GetRank();
  const int nnz = GetNNZ();

  // Create COO tuples from current format
  std::vector<SparseTuple<T>> tuples;
  tuples.reserve(nnz);

  if constexpr (std::is_same<Layout, SparseLayoutStride>::value) {
    // From COO - extract indices
    for (int k = 0; k < nnz; ++k) {
      UArray<int> indices(rank);
      int* idx_data = indices.HostWrite();
      for (int d = 0; d < rank; ++d) {
        idx_data[d] = map_.GetIndices(d)[k];
      }
      tuples.emplace_back(indices, values_[k]);
    }
  } else if constexpr (std::is_same<Layout, SparseLayoutRight>::value) {
    // From compressed first dimension
    const auto& outer_ptr = map_.GetOuterPtr();
    const int outer_extent = GetExtent(0);

    for (int i = 0; i < outer_extent; ++i) {
      for (int k = outer_ptr[i]; k < outer_ptr[i + 1]; ++k) {
        UArray<int> indices(rank);
        int* idx_data = indices.HostWrite();
        idx_data[0] = i;
        for (int d = 1; d < rank; ++d) {
          idx_data[d] = map_.GetInnerIndices(d - 1)[k];
        }
        tuples.emplace_back(indices, values_[k]);
      }
    }
  } else if constexpr (std::is_same<Layout, SparseLayoutLeft>::value) {
    // From compressed last dimension
    const auto& outer_ptr = map_.GetOuterPtr();
    const int outer_extent = GetExtent(rank - 1);

    for (int j = 0; j < outer_extent; ++j) {
      for (int k = outer_ptr[j]; k < outer_ptr[j + 1]; ++k) {
        UArray<int> indices(rank);
        int* idx_data = indices.HostWrite();
        for (int d = 0; d < rank - 1; ++d) {
          idx_data[d] = map_.GetInnerIndices(d)[k];
        }
        idx_data[rank - 1] = j;
        tuples.emplace_back(indices, values_[k]);
      }
    }
  }

  // Build target format
  SparseMArray<T, Shape, TargetLayout> result(GetShape());
  result.SetFromTuples(tuples.begin(), tuples.end());
  return result;
}

}  // namespace mdecpp

#endif  // MDECPP_GENERIC_SPMARRAY_IMPL_H_
