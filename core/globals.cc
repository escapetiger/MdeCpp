// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/globals.cc
// Author: Yi Cai
// ============================================================================

#include "core/globals.h"
#include <stdio.h>
#include <dirent.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <string>
#include <sstream>

namespace mde {

OutStream mout(std::cout);
OutStream merr(std::cerr);

namespace internal {
bool mde_mout_initialized = false;
bool mde_merr_initialized = false;
}  // namespace internal

void OutStream::Enable() {
  if (!IsEnabled()) {
    rdbuf(rdbuf_);
    tie(tie_);
  }
}

void OutStream::Disable() {
  if (IsEnabled()) {
    rdbuf_ = rdbuf(NULL);
    tie_ = tie(NULL);
  }
}

std::string MdeMakeFilename(const std::string &prefix, const int myid,
                            const std::string suffix, const int width) {
  std::stringstream fname;
  fname << prefix << std::setw(width) << std::setfill('0') << myid << suffix;
  return fname.str();
}

int MdeMkdir(const char *dir) {
  struct stat st = {0};

  int ret = 0;

  if (stat(dir, &st) == -1) {
    ret = mkdir(dir, 0700);
  }

  return ret;
}

int MdeRmdir(const char *path) {
  DIR *d = opendir(path);
  size_t path_len = strlen(path);
  int r = -1;

  if (d) {
    struct dirent *p;

    r = 0;
    while (!r && (p = readdir(d))) {
      int r2 = -1;
      char *buf;
      size_t len;

      /* Skip the names "." and ".." as we don't want to recurse on them. */
      if (!strcmp(p->d_name, ".") || !strcmp(p->d_name, "..")) continue;

      len = path_len + strlen(p->d_name) + 2;
      buf = reinterpret_cast<char *>(malloc(len));

      if (buf) {
        struct stat statbuf;

        snprintf(buf, len, "%s/%s", path, p->d_name);
        if (!stat(buf, &statbuf)) {
          if (S_ISDIR(statbuf.st_mode))
            r2 = MdeRmdir(buf);
          else
            r2 = unlink(buf);
        }
        free(buf);
      }
      r = r2;
    }
    closedir(d);
  }

  if (!r) r = rmdir(path);

  return r;
}

const char *GetEnv(const char *name) { return getenv(name); }

}  // namespace mde
