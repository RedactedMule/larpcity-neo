// A/B recording priority (upstream #3751, #227 and #346). Synthetic
// operations keep the unit runner and all other OS threads unchanged.
#include <array>
#include <optional>
#include <string_view>

#include "check.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/record_priority.h"

using namespace larp;
namespace rt = larp::gpu::list::detail;

namespace {

struct SimThreads {
  static constexpr int highest = 2;
  std::array<int, 4> values{0, -1, 2, 15};
  usize worker = 0;
  int queries = 0, changes = 0, open = 0, fail_sets = 0;
  bool unreadable = false, fail_copy = false, exited = false;

  std::optional<int> priority(usize id) {
    ++queries;
    if (unreadable) return std::nullopt;
    return values[id ? id - 1 : worker];
  }
  usize keep_current() {
    if (fail_copy) return 0;
    ++open;
    return worker + 1;
  }
  bool set(usize id, int priority_value) {
    if (fail_sets > 0) {
      --fail_sets;
      return false;
    }
    ++changes;
    values[id - 1] = priority_value;
    return true;
  }
  bool ended(usize) const { return exited; }
  void close(usize) { --open; }
};

}  // namespace

TEST(gpu_record_timing_requires_explicit_ab) {
  using gpu::perf_flags::record_priority_ab;
  CHECK(!record_priority_ab(std::nullopt));
  for (auto value : {"", "off", "0", "1", "on", "true", "always", "abx"}) CHECK(!record_priority_ab(value));
  CHECK(record_priority_ab("ab"));
  CHECK(record_priority_ab(" AB\r\n"));
  CHECK(rt::record_line(rt::RecordWindow::None).empty());
  CHECK(rt::record_line(rt::RecordWindow::Invalid).empty());
  CHECK(rt::record_line(rt::RecordWindow::RestoreFailed).empty());
  CHECK(rt::record_line(rt::RecordWindow::Raised) ==
        "recording threads (LARP_OPT_RECORD_PRIORITY=ab): raised over the frames of the line above, "
        "as the title made them from now");
  CHECK(rt::record_line(rt::RecordWindow::Original) ==
        "recording threads (LARP_OPT_RECORD_PRIORITY=ab): as the title made them over the frames of "
        "the line above, raised from now");
}

TEST(gpu_record_timing_restores_idle_workers_at_the_boundary_and_on_exit) {
  SimThreads ops;
  rt::RecordTiming timing;
  std::array<u64, 4> observed{};
  timing.recording(ops, observed[0]);
  CHECK(ops.queries == 0);
  CHECK(timing.advance(ops) == rt::RecordWindow::None);
  const auto before = ops.values;
  for (usize i = 0; i < observed.size(); ++i) {
    ops.worker = i;
    timing.recording(ops, observed[i]);
    timing.recording(ops, observed[i]);
  }
  CHECK(ops.queries == 4 && ops.changes == 2 && ops.open == 2);
  CHECK(ops.values[0] == 2 && ops.values[1] == 2 && ops.values[2] == 2 && ops.values[3] == 15);
  CHECK(timing.advance(ops) == rt::RecordWindow::Raised);
  CHECK(ops.values == before && ops.open == 0);
  ops.worker = 1;
  timing.recording(ops, observed[1]);
  CHECK(ops.values == before && timing.advance(ops) == rt::RecordWindow::Original);
  timing.recording(ops, observed[1]);
  CHECK(ops.values[1] == 2);
  ops.fail_sets = 1;
  CHECK(timing.finish(ops));
  CHECK(ops.values == before && ops.open == 0);
  u64 late = 0;
  timing.recording(ops, late);
  CHECK(timing.advance(ops) == rt::RecordWindow::None && ops.values == before);
}

TEST(gpu_record_timing_failed_restore_stops_measurement_and_keeps_the_handle_to_retry) {
  SimThreads ops;
  rt::RecordTiming timing;
  u64 observed = 0;
  CHECK(timing.advance(ops) == rt::RecordWindow::None);
  timing.recording(ops, observed);
  ops.fail_sets = 1;
  CHECK(timing.advance(ops) == rt::RecordWindow::RestoreFailed);
  CHECK(ops.open == 1 && ops.values[0] == 2);
  CHECK(timing.advance(ops) == rt::RecordWindow::None);
  CHECK(ops.open == 0 && ops.values[0] == 0);
  timing.recording(ops, observed);
  CHECK(ops.values[0] == 0 && timing.finish(ops));
}

TEST(gpu_record_timing_rejects_failed_or_interrupted_changes) {
  for (int scenario = 0; scenario < 4; ++scenario) {
    SimThreads ops;
    rt::RecordTiming timing;
    u64 observed = 0;
    CHECK(timing.advance(ops) == rt::RecordWindow::None);
    ops.unreadable = scenario == 0;
    ops.fail_copy = scenario == 1;
    ops.fail_sets = scenario == 2 ? 1 : 0;
    timing.recording(ops, observed);
    if (scenario == 3) ops.values[0] = 15;
    CHECK(timing.advance(ops) == rt::RecordWindow::Invalid);
    CHECK(ops.values[0] == (scenario == 3 ? 15 : 0));
    CHECK(ops.open == 0 && timing.finish(ops));
  }
}

TEST(gpu_record_timing_exited_worker_is_never_restored_by_reused_id) {
  SimThreads ops;
  rt::RecordTiming timing;
  u64 observed = 0;
  CHECK(timing.advance(ops) == rt::RecordWindow::None);
  timing.recording(ops, observed);
  ops.exited = true;
  CHECK(timing.finish(ops));
  CHECK(ops.changes == 1 && ops.open == 0);
}

TEST(gpu_record_timing_reports_a_persistent_restore_failure_on_exit) {
  SimThreads ops;
  rt::RecordTiming timing;
  u64 observed = 0;
  CHECK(timing.advance(ops) == rt::RecordWindow::None);
  timing.recording(ops, observed);
  ops.fail_sets = 2;
  CHECK(!timing.finish(ops));
  CHECK(ops.open == 0 && ops.fail_sets == 0);
}
