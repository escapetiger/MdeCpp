/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-19
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-19
 */

#ifndef MDE_UTILS_STATIC_ASSERT_H_
#define MDE_UTILS_STATIC_ASSERT_H_

#include <string>

namespace mde {

#define MDE_STATIC_ASSERT(X, MSG) static_assert(X, MSG);

#define MDE_STATIC_ASSERT_LOWER_BOUND(X, LOWER) \
  MDE_STATIC_ASSERT((X >= LOWER), #X " >= " #LOWER " not satisfied")

#define MDE_STATIC_ASSERT_STRICT_LOWER_BOUND(X, LOWER) \
  MDE_STATIC_ASSERT((X > LOWER), #X " > " #LOWER " not satisfied")

#define MDE_STATIC_ASSERT_UPPER_BOUND(X, UPPER) \
  MDE_STATIC_ASSERT((X <= UPPER), #X " <= " #UPPER " not satisfied")

#define MDE_STATIC_ASSERT_STRICT_UPPER_BOUND(X, UPPER) \
  MDE_STATIC_ASSERT((X < UPPER), #X " < " #UPPER " not satisfied")

#define MDE_STATIC_ASSERT_BOUND(X, LOWER, UPPER) \
  MDE_STATIC_ASSERT((X < UPPER) && (X >= LOWER), \
                    #LOWER " <= " #X " < " #UPPER " not satisfied")

}  // namespace mde

#endif  // MDE_UTILS_STATIC_ASSERT_H_
