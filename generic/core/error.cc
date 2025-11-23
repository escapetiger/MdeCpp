// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/error.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "generic/core/globals.h"
#include "generic/core/error.h"

namespace mdecpp {

#ifdef MDECPP_USE_EXCEPTION
const char* ErrorException::what() const throw() { return msg.c_str(); }

static ErrorAction mdecpp_error_action = kErrorThrow;
#else
static ErrorAction mdecpp_error_action = kErrorAbort;
#endif

void SetErrorAction(ErrorAction action) {
  // Check if 'action' is valid.
  switch (action) {
    case kErrorAbort:
      break;
    case kErrorThrow:
#ifdef MDECPP_USE_EXCEPTION
      break;
#else
      Error(
          "SetErrorAction: kErrorThrow requires the build "
          "option MDECPP_USE_EXCEPTION=YES");
      return;
#endif
    default:
      mdecpp::merr << "\n\nset_error_action: invalid action: " << action << '\n';
      Error();
      return;
  }
  mdecpp_error_action = action;
}

ErrorAction GetErrorAction() { return mdecpp_error_action; }

namespace internal {

// defined in globals.cc
extern bool mout_initialized;
extern bool merr_initialized;

}  // namespace internal

void Error(const char* msg) {
  std::ostream& os = internal::merr_initialized ? mdecpp::merr : std::cerr;

  if (msg) {
    os << "\n\n" << msg << '\n';
  }

#ifdef MDECPP_USE_EXCEPTION
  if (mdecpp_error_action == kErrorThrow) {
    throw ErrorException(msg);
  }
#endif
  std::abort();
}

void Warning(const char* msg) {
  std::ostream& os = internal::mout_initialized ? mdecpp::mout : std::cout;
  if (msg) {
    os << "\n\n" << msg << std::endl;
  }
}

}  // namespace mdecpp
