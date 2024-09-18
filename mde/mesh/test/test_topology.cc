#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include "mde/mesh/topology.h"

namespace mde {

namespace mesh {

TEST(Topology, CreationByConnections) {
  Topology<int> G;
  G.Init(6, 3);
  G.Set(1, 1);
  G.Set(1, 2);
  G.Set(2, 1);
  G.Set(3, 2);
  G.Set(2, 3);
  G.Set(4, 3);
  G.Set(5, 4);
  G.Finalize();
  EXPECT_EQ(G.GetRow(1), std::vector<int>({1, 2}));

  Topology<int> H;
  std::vector<Connection<int>> connList;
  connList.push_back(Connection<int>(1, 1));
  connList.push_back(Connection<int>(1, 2));
  connList.push_back(Connection<int>(2, 1));
  connList.push_back(Connection<int>(3, 2));
  connList.push_back(Connection<int>(2, 3));
  connList.push_back(Connection<int>(4, 3));
  connList.push_back(Connection<int>(5, 4));
  H.MakeFromList(6, connList);
  EXPECT_EQ(H.GetRow(1), std::vector<int>({1, 2}));

  Topology<int> Gt;
  Transpose(G, &Gt);
}
}  // namespace mesh

}  // namespace mde
