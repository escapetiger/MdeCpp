#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include "mde/utils/index_iterator.h"
#include "mde/utils/index_map.h"

namespace mde {

TEST(TestIndexIterator, Iteration2D) {
  // ---- generate ----
  const int dim = 2;
  int bound[2] = {2, 3};
  int result[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}};

  IndexIterator<int> iter(2, bound);
  EXPECT_EQ(iter.Limit(), 6);
  EXPECT_EQ(iter.Rank(), 2);
  for (iter.Reset(); !iter.Exhausted(); iter.Increment()) {
    auto index = iter.Index();
    for (int d = 0; d < dim; d++) {
      EXPECT_EQ(index[d], result[iter.Count()][d]);
    }
  }
}

TEST(TestStackIndexIterator, Iteration2D) {
  // ---- generate ----
  const int dim = 2;
  int bound[2] = {2, 3};
  int result[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}};

  StackIndexIterator<int, 2> iter(bound);
  EXPECT_EQ(iter.Limit(), 6);
  EXPECT_EQ(iter.Rank(), 2);
  for (iter.Reset(); !iter.Exhausted(); iter.Increment()) {
    auto index = iter.Index();
    for (int d = 0; d < dim; d++) {
      EXPECT_EQ(index[d], result[iter.Count()][d]);
    }
  }
}

}  // namespace mde
