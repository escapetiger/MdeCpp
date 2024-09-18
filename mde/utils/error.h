/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-19
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-19
 */

#ifndef MDE_UTILS_ERROR_H_
#define MDE_UTILS_ERROR_H_

#include <iomanip>
#include <iostream>
#include <sstream>

namespace mde {

template <typename _T> void Warning(_T msg) {
  if (msg) {
    std::cout << "\n\n" << msg << std::endl;
  }
}

template <typename _T> void Error(_T msg) {
  if (msg) {
    std::cerr << "\n\n" << msg << "\n";
  }
  abort();
}

}  // namespace mde

#define MDE_LOCATION                                                          \
  "\n ... in function: " << __PRETTY_FUNCTION__                               \
                         << "\n ... in file: " << __FILE__ << ':' << __LINE__ \
                         << '\n'

#define MDE_MESSAGE(MSG, FN)                                   \
  {                                                            \
    std::ostringstream msg_stream;                             \
    msg_stream << std::setprecision(16);                       \
    msg_stream << std::setiosflags(std::ios_base::scientific); \
    msg_stream << MSG << MDE_LOCATION;                         \
    mde::FN(msg_stream.str().c_str());                         \
  }

#define MDE_ERROR(MSG) MDE_MESSAGE("Error: " << MSG, Error)

#define MDE_WARNING(MSG) MDE_MESSAGE("Warning: " << MSG, Warning)

#define MDE_THROW(X, EXCEPTION) \
  if ((X)) {                    \
    throw EXCEPTION;            \
  }

#define MDE_VERIFY(X, MSG)                                                     \
  if (!(X)) {                                                                  \
    MDE_MESSAGE("Verification failed: (" << (X) << ") is false\n --> " << MSG, \
                Error);                                                        \
  }
// Use this when X is only used is in ASSERTs
#define MDE_CONTRACT_VAR(X) \
  if (false && (&X) + 1) {  \
  }

#ifndef MDE_DEBUG
#define MDE_ASSERT(X, MSG)
#else
#define MDE_ASSERT(X, MSG)                                                  \
  if (!(X)) {                                                               \
    MDE_MESSAGE("Assertion failed: (" << (X) << ") is false\n --> " << MSG, \
                Error);                                                     \
  }
#endif

#endif  // MDE_UTILS_ERROR_H_
