#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include "mde/utils/index_map.h"

namespace mde {

TEST(TestIndexMap, Index2D_C) {
  int index[2] = {1, 2};
  int bound[2] = {3, 4};
  int count = 6;
  IndexMap<int, 'C'> map(2, bound);
  EXPECT_EQ((map.Forward(2, index)), count);
  map.Backward(2, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
}

TEST(TestIndexMap, Index3D_C) {
  int index[3] = {1, 2, 3};
  int bound[3] = {4, 5, 6};
  int count = 45;
  IndexMap<int, 'C'> map(3, bound);
  EXPECT_EQ((map.Forward(3, index)), count);
  map.Backward(3, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
  EXPECT_EQ(index[2], 3);
}

TEST(TestIndexMap, Index2D_F) {
  int index[2] = {1, 2};
  int bound[2] = {3, 4};
  int count = 7;
  IndexMap<int, 'F'> map(2, bound);
  EXPECT_EQ((map.Forward(2, index)), count);
  map.Backward(2, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
}

TEST(TestIndexMap, Index3D_F) {
  int index[3] = {1, 2, 3};
  int bound[3] = {4, 5, 6};
  int count = 69;
  IndexMap<int, 'F'> map(3, bound);
  EXPECT_EQ((map.Forward(3, index)), count);
  map.Backward(3, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
  EXPECT_EQ(index[2], 3);
}

TEST(TestLinfIndexMap, Index2D_C) {
  int index[2] = {1, 2};
  int bound = 4;
  int count = 6;
  LinfIndexMap<int, 'C'> map(bound);
  EXPECT_EQ((map.Forward(2, index)), count);
  map.Backward(2, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
}

TEST(TestLinfIndexMap, Index3D_C) {
  int index[3] = {1, 2, 3};
  int bound = 5;
  int count = 38;
  LinfIndexMap<int, 'C'> map(bound);
  EXPECT_EQ((map.Forward(3, index)), count);
  map.Backward(3, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
  EXPECT_EQ(index[2], 3);
}

TEST(TestLinfIndexMap, Index2D_F) {
  int index[2] = {1, 2};
  int bound = 4;
  int count = 9;
  LinfIndexMap<int, 'F'> map(bound);
  EXPECT_EQ((map.Forward(2, index)), count);
  map.Backward(2, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
}

TEST(TestLinfIndexMap, Index3D_F) {
  int index[3] = {1, 2, 3};
  int bound = 5;
  int count = 86;
  LinfIndexMap<int, 'F'> map(bound);
  EXPECT_EQ((map.Forward(3, index)), count);
  map.Backward(3, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 2);
  EXPECT_EQ(index[2], 3);
}

TEST(TestL1IndexMap, Index3D_C) {
  int index[3] = {1, 1, 0};
  int bound = 3;
  int count = 8;
  L1IndexMap<int, 'C'> map(bound);
  EXPECT_EQ((map.Forward(3, index)), count);
  map.Backward(3, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 1);
  EXPECT_EQ(index[2], 0);
}

TEST(TestL1IndexMap, Index3D_F) {
  int index[3] = {1, 1, 0};
  int bound = 3;
  int count = 5;
  L1IndexMap<int, 'F'> map(bound);
  EXPECT_EQ((map.Forward(3, index)), count);
  map.Backward(3, count, index);
  EXPECT_EQ(index[0], 1);
  EXPECT_EQ(index[1], 1);
  EXPECT_EQ(index[2], 0);
}


}  // namespace mde
