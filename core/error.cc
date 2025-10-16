// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/error.cc
// Author: Yi Cai
// ============================================================================

#include "core/globals.h"
#include "core/error.h"

namespace mde {

#ifdef MDE_USE_EXCEPTIONS
const char* ErrorException::what() const throw() { return msg.c_str(); }

static ErrorAction mde_error_action = kErrorThrow;
#else
static ErrorAction mde_error_action = kErrorAbort;
#endif

void MdeSetErrorAction(ErrorAction action) {
  // Check if 'action' is valid.
  switch (action) {
    case kErrorAbort:
      break;
    case kErrorThrow:
#ifdef MDE_USE_EXCEPTIONS
      break;
#else
      MdeError(
          "set_error_action: kErrorThrow requires the build "
          "option MDE_USE_EXCEPTIONS=YES");
      return;
#endif
    default:
      mde::merr << "\n\nset_error_action: invalid action: " << action << '\n';
      MdeError();
      return;
  }
  mde_error_action = action;
}

ErrorAction MdeGetErrorAction() { return mde_error_action; }

namespace internal {
// defined in globals.cc
extern bool mde_mout_initialized;
extern bool mde_merr_initialized;
}  // namespace internal

void MdeError(const char* msg) {
  std::ostream& os = internal::mde_merr_initialized ? mde::merr : std::cerr;

  if (msg) {
    os << "\n\n" << msg << '\n';
  }

#ifdef MDE_USE_EXCEPTIONS
  if (mde_error_action == kErrorThrow) {
    throw ErrorException(msg);
  }
#endif
  std::abort();
}

void MdeWarning(const char* msg) {
  std::ostream& os = internal::mde_mout_initialized ? mde::mout : std::cout;
  if (msg) {
    os << "\n\n" << msg << std::endl;
  }
}

}  // namespace mde
