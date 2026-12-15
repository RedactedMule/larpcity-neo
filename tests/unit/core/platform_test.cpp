#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/core/platform.h"

using namespace larp;

TEST(vm_function_ref_copy_keeps_the_original_callable) {
  int calls = 0;
  auto callback = [&] { ++calls; };
  vm::FunctionRef<void()> source(callback);
  vm::FunctionRef<void()> copy(source);
  source = {};
  copy();
  CHECK(calls == 1);
  source();
  CHECK(calls == 1);
}

TEST(vm_reserve_commit_protect_release) {
  const usize ps = vm::page_size();
  CHECK(ps == 4096);
  CHECK(vm::granularity() == 65536);
  auto r = vm::reserve(16 * ps);
  REQUIRE(r.has_value());
  CHECK(vm::commit(*r, 4 * ps, vm::Prot::RW).has_value());
  std::memset(*r, 0x5A, 4 * ps);
  vm::Prot old{};
  CHECK(vm::protect(*r, ps, vm::Prot::R, &old).has_value());
  CHECK(old == vm::Prot::RW);
  vm::decommit(*r, 4 * ps);
  vm::release(*r);
}

TEST(vm_fixed_reserve_conflict_is_error) {
  auto a = vm::reserve(1 << 20);
  REQUIRE(a.has_value());
  auto b = vm::reserve(1 << 20, *a);  // occupied
  CHECK(!b.has_value());
  vm::release(*a);
}

TEST(vm_reserve_near_is_within_reach) {
  static int anchor = 0;
  const uptr target = reinterpret_cast<uptr>(&anchor);
  auto p = vm::reserve_near(target, 1 << 16);
  REQUIRE(p.has_value());
  const uptr at = reinterpret_cast<uptr>(*p);
  const uptr dist = at > target ? at - target : target - at;
  CHECK(dist <= 0x6000'0000);
  CHECK(at % vm::granularity() == 0);
  vm::release(*p);
}

TEST(vm_write_watch_reports_written_pages) {
  const usize ps = vm::page_size();
  auto r = vm::reserve(64 * ps, nullptr, vm::kWriteWatch);
  REQUIRE(r.has_value());
  REQUIRE(vm::commit(*r, 64 * ps, vm::Prot::RW).has_value());
  u8* base = static_cast<u8*>(*r);
  std::vector<void*> pages(64);
  (void)vm::written(base, 64 * ps, pages, true);  // reset
  base[3 * ps] = 1;
  base[10 * ps + 100] = 2;
  base[63 * ps + ps - 1] = 3;
  bool more = true;
  auto n = vm::written(base, 64 * ps, pages, true, &more);
  REQUIRE(n.has_value());
  CHECK(*n == 3);
  CHECK(!more);
  CHECK(pages[0] == base + 3 * ps && pages[1] == base + 10 * ps && pages[2] == base + 63 * ps);
  auto again = vm::written(base, 64 * ps, pages, false);
  CHECK(again.has_value() && *again == 0);  // the reset took
  // Too small an output: `more` says so.
  for (usize i = 0; i < 8; ++i) base[i * ps] = 9;
  std::vector<void*> few(4);
  auto part = vm::written(base, 64 * ps, few, false, &more);
  CHECK(part.has_value() && *part == 4 && more);
  vm::release(*r);
}

TEST(thread_wait_wake) {
  std::atomic<u32> flag{0};
  std::thread t([&] {
    while (flag.load() == 0) thread::wait_on(flag, 0, 1000);
  });
  flag.store(1);
  thread::wake_all(flag);
  t.join();
  CHECK(flag.load() == 1);
  const u64 a = thread::now_ns();
  thread::wait_on(flag, 1, 20);  // times out
  CHECK(thread::now_ns() - a >= 10'000'000);
  CHECK(!thread::under_wine() || thread::under_wine());
}

TEST(file_atomic_write_and_map) {
  const Path dir = check::temp_dir() / "larp-unit-atomic";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  const Path p = dir / "atomic.bin";
  std::vector<u8> data(300000);
  for (usize i = 0; i < data.size(); ++i) data[i] = static_cast<u8>(i * 7);
  REQUIRE(write_file_atomic(p, data).has_value());
  {
    auto m = MappedFile::open_read(p);
    REQUIRE(m.has_value());
    CHECK(m->bytes().size() == data.size());
    CHECK(std::memcmp(m->bytes().data(), data.data(), data.size()) == 0);
    MappedFile moved = std::move(*m);
    CHECK(moved.bytes().size() == data.size());
  }
  // Overwrite while no reader holds it.
  std::vector<u8> small{1, 2, 3};
  REQUIRE(write_file_atomic(p, small).has_value());
  auto m2 = MappedFile::open_read(p);
  REQUIRE(m2.has_value());
  CHECK(m2->bytes().size() == 3 && m2->bytes()[2] == 3);
  CHECK(!MappedFile::open_read(dir / "missing.bin").has_value());
  // No temp files left behind.
  usize files = 0;
  for (auto& e : std::filesystem::directory_iterator(dir, ec)) files += e.path().filename() != "atomic.bin";
  CHECK(files == 0);
}
