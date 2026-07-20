// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/timeline.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MESH_TIMELINE_H_
#define MDECPP_MESH_TIMELINE_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"

namespace mdecpp {

template <FloatingPoint T>
class TimelineBase {
 public:
  explicit TimelineBase(T final) : final_(final) {
    MDECPP_VERIFY(final >= T(0), "Final time must be nonnegative");
    Reset();
  }

  T GetFinal() const { return final_; }
  T GetNow() const { return now_; }
  int GetCount() const { return count_; }

  void Reset() {
    now_ = T(0);
    count_ = 1;
  }

  bool IsBefore(T time) const { return now_ - Tolerance() <= time; }

  static constexpr T Tolerance() { return T(1e-14); }

 protected:
  T final_;
  T now_ = T(0);
  int count_ = 1;
};

template <FloatingPoint T>
class StaticTimeline : public TimelineBase<T> {
 public:
  using Base = TimelineBase<T>;

  explicit StaticTimeline(const DVector<T>& nodes)
      : Base(GetFinalTime(nodes)) {
    SetNodes(nodes);
  }

  StaticTimeline(int n_steps, T final) : Base(final) {
    MDECPP_VERIFY(n_steps > 0, "Number of time steps must be positive");
    DVector<T> nodes(n_steps + 1);
    T* data = nodes.HostWrite();
    const T dt = final / T(n_steps);
    for (int i = 0; i <= n_steps; ++i) data[i] = T(i) * dt;
    SetNodes(nodes);
  }

  const DVector<T>& GetNodes() const { return nodes_; }

  int GetNTotalTimeSteps() const {
    return nodes_.GetSize() > 0 ? nodes_.GetSize() - 1 : 0;
  }

  T GetStepSize() const {
    if (IsExhausted()) return std::numeric_limits<T>::quiet_NaN();
    const T* nodes = nodes_.HostRead();
    return nodes[this->count_] - nodes[this->count_ - 1];
  }

  bool IsExhausted() const { return this->count_ >= nodes_.GetSize(); }

  void Reset() {
    Base::Reset();
    if (nodes_.GetSize() > 0) {
      this->now_ = nodes_.HostRead()[0];
    }
  }

  void Advance() {
    MDECPP_VERIFY(!IsExhausted(), "Cannot advance beyond the final time");
    ++this->count_;
    this->now_ = nodes_.HostRead()[this->count_ - 1];
  }

 private:
  DVector<T> nodes_;

  static T GetFinalTime(const DVector<T>& nodes) {
    MDECPP_VERIFY(nodes.GetSize() > 0, "Time nodes must be nonempty");
    return nodes.HostRead()[nodes.GetSize() - 1];
  }

  void SetNodes(const DVector<T>& nodes) {
    MDECPP_VERIFY(nodes.GetSize() > 0, "Time nodes must be nonempty");
    const T* src = nodes.HostRead();
    for (int i = 1; i < nodes.GetSize(); ++i) {
      MDECPP_VERIFY(src[i] > src[i - 1],
                    "Time nodes must be strictly ascending");
    }

    nodes_.SetShape(DShape<1>(nodes.GetSize() + 1));
    T* dst = nodes_.HostWrite();
    for (int i = 0; i < nodes.GetSize(); ++i) dst[i] = src[i];
    dst[nodes.GetSize()] = std::numeric_limits<T>::infinity();
    this->final_ = src[nodes.GetSize() - 1];
    this->now_ = src[0];
    this->count_ = 1;
  }
};

template <FloatingPoint T>
class DynamicTimeline : public TimelineBase<T> {
 public:
  using Base = TimelineBase<T>;

  explicit DynamicTimeline(T final, int n_steps = 1)
      : Base(final), n_steps_(n_steps) {
    MDECPP_VERIFY(n_steps > 0, "Tracked step count must be positive");
    Reset();
  }

  int GetNSteps() const { return n_steps_; }
  T GetNext() const { return next_; }
  T GetStepSize() const { return step_size_queue_.HostRead()[0]; }

  const DVector<T>& GetStepSizeQueue() const { return step_size_queue_; }
  const DVector<T>& GetOldStepSizeQueue() const { return old_step_size_queue_; }

  bool IsExhausted() const {
    return this->now_ >= this->final_ - Base::Tolerance();
  }

  bool HasStepSizeChanged() const {
    if (this->count_ == 1) return true;
    const T* step = step_size_queue_.HostRead();
    const T* old = old_step_size_queue_.HostRead();
    for (int i = 0; i < step_size_queue_.GetSize(); ++i) {
      if (step[i] != old[i]) return true;
    }
    return false;
  }

  void Reset() {
    Base::Reset();
    next_ = this->now_;
    step_size_queue_.SetShape(DShape<1>(n_steps_ + 1));
    old_step_size_queue_.SetShape(DShape<1>(n_steps_ + 1));
    step_size_queue_ = T(0);
    old_step_size_queue_ = T(0);
  }

  void SetTimeStep(T dt) {
    MDECPP_VERIFY(dt > T(0), "Time step must be positive");
    SetStepSize(std::min(dt, this->final_ - this->now_));
  }

  void SetTimeStep(T h, T c, T p = T(1)) {
    MDECPP_VERIFY(h > T(0), "Mesh measure must be positive");
    MDECPP_VERIFY(c > T(0), "Step-size coefficient must be positive");
    MDECPP_VERIFY(p > T(0), "Step-size exponent must be positive");
    const T effective_p = std::max(T(n_steps_) / T(this->count_), p);
    SetTimeStep(c * std::pow(h, effective_p));
  }

  void Advance() {
    MDECPP_VERIFY(!IsExhausted(), "Cannot advance beyond the final time");
    this->now_ += step_size_queue_.HostRead()[0];
    ++this->count_;

    old_step_size_queue_ = step_size_queue_;
    T* step = step_size_queue_.HostReadWrite();
    const T tail = step[step_size_queue_.GetSize() - 1];
    for (int i = step_size_queue_.GetSize() - 1; i > 0; --i) {
      step[i] = step[i - 1];
    }
    step[0] = tail;
    next_ = this->now_ + step[0];
  }

 private:
  int n_steps_;
  T next_ = T(0);
  DVector<T> old_step_size_queue_;
  DVector<T> step_size_queue_;

  void SetStepSize(T dt) {
    T* step = step_size_queue_.HostReadWrite();
    step[0] = std::max(T(0), dt);
    next_ = this->now_ + step[0];
  }
};

}  // namespace mdecpp

#endif  // MDECPP_MESH_TIMELINE_H_
