#include "mdecpp.h"

int main(int argc, char const* argv[]) {
  // 1. Set the MDECPP device
  mdecpp::Device device("cpu");  // Try "cpu", "omp", "cuda"
  device.Print();

  // 2. Create an mdecpp::Array of doubles
  const int N = 10;
  mdecpp::VectorXr data(N);

  // 3. Initialize the array on the host
  for (int i = 0; i < N; i++) {
    data[i] = i;
  }
  data.GetMemory().PrintFlags();
  data.Print();

  // Access device memory for writing
  mdecpp::real_t* d_ptr = data.ReadWrite(true);
  mdecpp::Forall(N, [=] MDECPP_HOST_DEVICE(int i) { d_ptr[i] *= 2.0; });
  data.GetMemory().PrintFlags();

  // Access host data (implicitly synchronizes)
  const mdecpp::real_t* h_ptr =
      data.Read(false);  // host pointer, now synchronized
  data.GetMemory().PrintFlags();
  data.Print();
  return 0;
}
