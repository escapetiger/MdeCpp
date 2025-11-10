// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/timer.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_TIMER_H_
#define MDECPP_TIMER_H_

/// @file timer.h
/// @brief High-resolution performance timing utilities
///
/// This module provides a Timer class for accurate performance measurement
/// using C++11 chrono steady_clock. Features include:
/// - High-resolution start/stop timing
/// - Multiple time delta recording (up to 128 measurements)
/// - Average, total, and last time queries
/// - Time compression for accumulated measurements
/// - Configurable output units (seconds or milliseconds)
///
/// @par Example - Basic timing:
/// @code
/// mdecpp::Timer timer;
/// timer.Start();
/// // ... code to measure ...
/// double elapsed = timer.Stop();
/// mdecpp::mout << "Elapsed: " << elapsed << " seconds\n";
/// @endcode
///
/// @par Example - Multiple measurements:
/// @code
/// mdecpp::Timer timer;
/// for (int i = 0; i < 100; ++i) {
///   timer.Start();
///   // ... operation ...
///   timer.Stop();
/// }
/// mdecpp::mout << "Average: " << timer.AverageTime() << " seconds\n";
/// mdecpp::mout << "Total: " << timer.TotalTime() << " seconds\n";
/// @endcode
///
/// @par Example - Pretty printing with units:
/// @code
/// timer.Print(std::cout, "Operation completed", mdecpp::kMilliSecond);
/// // Output: "Operation completed: 123.45 ms"
/// @endcode

#include <chrono>
#include <string>

#include "generic/globals.h"

namespace mdecpp {

/// @brief Time unit for timer output
///
/// Specifies the unit for time reporting in Print() and TotalTime().
/// - kSecond: Report time in seconds
/// - kMilliSecond: Report time in milliseconds
enum TimeUnit { kSecond = 0, kMilliSecond = 1 };

/// @brief High-resolution timer for performance measurement
///
/// Timer uses std::chrono::steady_clock for monotonic time measurement,
/// ensuring accurate performance profiling even across system time changes.
/// It can record up to 128 time deltas between Start/Stop pairs and provides
/// statistics like average, total, and last measurement.
///
/// @par Thread Safety:
/// Timer is NOT thread-safe. Use separate Timer instances per thread.
///
/// @par Example - Benchmarking a function:
/// @code
/// void benchmark() {
///   mdecpp::Timer timer;
///   const int N = 1000;
///   for (int i = 0; i < N; ++i) {
///     timer.Start();
///     expensive_operation();
///     timer.Stop();
///   }
///   timer.Print(mdecpp::mout, "Operation stats");
///   mdecpp::mout << "Min iteration: " << timer.LastTime() << " s\n";
/// }
/// @endcode
class Timer {
 private:
  using Duration = std::chrono::duration<double>;
  using Clock = std::chrono::steady_clock;
  using TimePoint = std::chrono::steady_clock::time_point;
  static constexpr int kNTimeDeltas = 128;

 public:
  /// @brief Construct a timer with zero offset
  ///
  /// Creates a new Timer ready for Start/Stop measurements.
  /// The internal time delta buffer is initialized but empty.
  Timer() : offset_(0) {}

  /// @brief Start timing measurement
  ///
  /// Records the current time point. Call Stop() to compute elapsed time.
  /// Multiple Start/Stop cycles can be chained to record up to 128 deltas.
  ///
  /// @par Example:
  /// @code
  /// timer.Start();
  /// compute();
  /// timer.Stop();
  /// @endcode
  void Start() { start_time_ = Clock::now(); }

  /// @brief Stop timing and record elapsed time
  ///
  /// Computes the time elapsed since the last Start() call and stores
  /// it in the internal buffer. Returns the elapsed time in seconds.
  ///
  /// @return Elapsed time in seconds since last Start()
  ///
  /// @par Example:
  /// @code
  /// timer.Start();
  /// do_work();
  /// double t = timer.Stop();  // t = elapsed time in seconds
  /// @endcode
  double Stop();

  /// @brief Compute average of all recorded time deltas
  ///
  /// Returns the mean of all Start/Stop measurements recorded so far.
  /// Requires at least one Stop() call.
  ///
  /// @return Average time in seconds across all measurements
  ///
  /// @par Example:
  /// @code
  /// for (int i = 0; i < 100; ++i) {
  ///   timer.Start(); work(); timer.Stop();
  /// }
  /// double avg = timer.AverageTime();  // Mean of 100 measurements
  /// @endcode
  double AverageTime() { return TotalTime() / static_cast<double>(offset_); }

  /// @brief Compute total of all recorded time deltas
  ///
  /// Sums all Start/Stop measurements and converts to the specified unit.
  ///
  /// @param unit Time unit for output (kSecond or kMilliSecond)
  /// @return Total accumulated time in the specified unit
  ///
  /// @par Example:
  /// @code
  /// double total_sec = timer.TotalTime(mdecpp::kSecond);
  /// double total_ms = timer.TotalTime(mdecpp::kMilliSecond);
  /// @endcode
  double TotalTime(int unit = kSecond);

  /// @brief Get the most recent time delta
  ///
  /// Returns the elapsed time from the last Stop() call.
  ///
  /// @return Last recorded time delta in seconds
  ///
  /// @par Example:
  /// @code
  /// timer.Start(); work(); timer.Stop();
  /// double last = timer.LastTime();  // Time of most recent measurement
  /// @endcode
  double LastTime() { return time_deltas_[offset_ - 1]; }

  /// @brief Copy all time deltas to an external array
  ///
  /// Copies the internal time delta buffer to the provided array.
  /// The caller must ensure the array has sufficient capacity.
  ///
  /// @param result Pointer to array receiving time deltas (must have size ≥ offset)
  ///
  /// @par Example:
  /// @code
  /// double deltas[128];
  /// timer.AccumulateTime(deltas);
  /// // deltas[0..offset-1] now contains all recorded times
  /// @endcode
  void AccumulateTime(double *result);

  /// @brief Compress all time deltas into a single sum
  ///
  /// Replaces all recorded time deltas with their sum in the first position
  /// and resets offset to 1. Useful for reducing memory usage while preserving
  /// the total time.
  ///
  /// @par Example:
  /// @code
  /// // After many measurements:
  /// timer.Compress();  // Now offset=1, time_deltas_[0] = sum of all previous
  /// @endcode
  void Compress();

  /// @brief Print formatted timing message
  ///
  /// Outputs a message with the total time in the specified unit.
  /// Format: "msg: X.XX [unit]"
  ///
  /// @param os Output stream
  /// @param msg Message prefix
  /// @param unit Time unit (kSecond or kMilliSecond)
  ///
  /// @par Example:
  /// @code
  /// timer.Print(std::cout, "Computation time", mdecpp::kMilliSecond);
  /// // Output: "Computation time: 123.45 ms"
  /// @endcode
  void Print(std::ostream &os, std::string msg, int unit = kSecond);

 private:
  TimePoint start_time_;
  TimePoint stop_time_;
  double time_deltas_[kNTimeDeltas];
  int offset_;
};

}  // namespace mdecpp

#endif  // MDECPP_TIMER_H_
