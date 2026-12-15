// larp_hle_bench: what the runtime's own optimisations cost and give, each measured with its switch off (the
// old path) and on, in one process (larp/hle/perf_switch.h has the switches).
//
//   larp_hle_bench --scratch <dir> [--only audio|storage|store] [--file-mb N] [--seconds N]
//
// audio    the time XApuEnqueueCommand and XDspSubmitCommand take on the caller's thread (the title's mixer,
//          5.33 ms a quantum), a second of play: the decode and the convolution inline, then on the
//          connection's worker (LARP_AUDIO_DECODE_THREAD). The convolution is the runtime's own; the packet
//          decoder is a stand-in of about a real one's cost (the tool does not link the Rust Opus), said in
//          the table.
// storage  N threads reading 64 KiB pieces of one large file at once, through one handle (the old path) and
//          through a handle a read (LARP_DSTORAGE_WORKER_HANDLES). The file is in the system's cache after
//          the first pass, so this is the cost of sharing the handle, not the drive's speed.
// store    a zlib-only request through a queue: inflated every time, or read from the decoded-result store
//          (LARP_DSTORAGE_STORE_ZLIB).
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/platform.h"
#include "larp/hle/modules/apu.h"
#include "larp/hle/modules/dsp.h"
#include "larp/hle/modules/dstorage.h"
#include "larp/hle/modules/dstorage/store.h"
#include "larp/hle/perf_switch.h"

using namespace larp;
namespace apu = larp::hle::apu;
namespace dsp = larp::hle::dsp;
namespace ds = larp::hle::dstorage;
namespace perfsw = larp::hle::perfsw;

namespace {

double now_ms() { return thread::ticks_to_ns(thread::ticks()) / 1e6; }

u32 lcg(u32& seed) {
  seed = seed * 1'664'525u + 1'013'904'223u;
  return seed;
}

// ---- audio

// A stand-in decoder: 960 frames a packet through a two-pole filter per channel, about the arithmetic of a
// 20 ms packet of a real codec (the table says what it measured a packet).
struct Stand {
  u32 channels;
  u32 seed = 7;
  double z1[2] = {}, z2[2] = {};
};
void* stand_create(u32 channels) { return new Stand{channels}; }
void stand_destroy(void* d) { delete static_cast<Stand*>(d); }
bool stand_reset(void* d) {
  *static_cast<Stand*>(d) = Stand{static_cast<Stand*>(d)->channels};
  return true;
}
i32 stand_decode(void* d, const u8* packet, usize len, f32* pcm, usize max_frames) {
  Stand& s = *static_cast<Stand*>(d);
  if (len < 2 || max_frames < 960) return -1;
  for (int pass = 0; pass < 6; ++pass) {
    for (usize i = 0; i < 960; ++i) {
      for (u32 c = 0; c < s.channels; ++c) {
        const double x = static_cast<double>(static_cast<i32>(lcg(s.seed) >> 8) % 4096) / 4096.0 + packet[1] * 1e-4;
        const double y = x + 1.6 * s.z1[c] - 0.8 * s.z2[c];
        s.z2[c] = s.z1[c];
        s.z1[c] = y * 0.999;
        pcm[i * s.channels + c] = static_cast<f32>(std::tanh(y * 0.05));
      }
    }
  }
  return 960;
}
constexpr apu::Decoder kStand{&stand_create, &stand_destroy, &stand_reset, &stand_decode};

struct AudioRow {
  double caller_ms = 0, caller_longest_us = 0, worker_ms = 0, wait_mean_us = 0, wait_longest_us = 0, wall_ms = 0;
  u64 calls = 0;
  u64 check = 0;
  bool on_worker = false;
};

// `packets` packets on each of `streams` stereo streams, a round at a time (one packet a stream, then the
// round's results), as a mixer's quantum does.
AudioRow apu_run(bool worker, u32 streams, u32 packets) {
  perfsw::audio_decode_thread.force(worker);
  apu::set_decoder(kStand);
  AudioRow row;
  apu::ConnectOutput out{};
  const apu::ConnectInput in{apu::kDecodeOpus, streams, 4, 0x400000, 0, 0};
  apu::Connection* c = nullptr;
  if (apu::XApuConnect(&in, &out, &c) != 0) {
    std::printf("apu: connect failed\n");
    return row;
  }
  row.on_worker = apu::detail::on_worker(c);
  u8* const base = static_cast<u8*>(out.memory);
  apu::ApuResult r{};
  for (u32 s = 0; s < streams; ++s) {
    apu::Activate a{};
    a.id = apu::CommandId{apu::kActivate, s, s, 0, 0};
    a.channels = 2;
    a.start_pitch = 1.0f;
    apu::XApuEnqueueCommand(c, &a.id, nullptr);
    while (apu::XApuDequeueResult(c, &r) != 0) YieldProcessor();
  }
  (void)apu::detail::take_figures();
  const double start = now_ms();
  u32 seed = 3;
  for (u32 p = 0; p < packets; ++p) {
    for (u32 s = 0; s < streams; ++s) {
      u8* const packet = base + s * 16;
      packet[0] = 1;
      packet[1] = static_cast<u8>(lcg(seed) >> 24);
      apu::Process cmd{};
      cmd.id = apu::CommandId{apu::kProcess, s, p, 0, 0};
      cmd.frame_count = 0xFFFFFFFFu;
      cmd.input = packet;
      cmd.input_length = 2;
      cmd.output = base + 0x1000 + usize{s} * 960 * 8;
      cmd.output_length = 960 * 8;
      apu::XApuEnqueueCommand(c, &cmd.id, nullptr);
    }
    for (u32 s = 0; s < streams; ++s) {
      while (apu::XApuDequeueResult(c, &r) != 0) YieldProcessor();
      if (r.output != nullptr && r.output_length >= 8) {
        u64 word = 0;
        std::memcpy(&word, r.output + r.output_length - 8, 8);
        row.check = (row.check ^ word) * 0x0100'0000'01b3ull + r.frames;
      }
    }
  }
  row.wall_ms = now_ms() - start;
  const apu::detail::Figures f = apu::detail::take_figures();
  row.calls = u64{packets} * streams;
  row.caller_ms = f.caller_ms;
  row.caller_longest_us = f.caller_longest_us;
  row.worker_ms = f.worker_ms;
  row.wait_mean_us = f.wait_mean_us;
  row.wait_longest_us = f.wait_longest_us;
  apu::XApuDisconnect(c);
  apu::set_decoder({});
  perfsw::audio_decode_thread.force(std::nullopt);
  return row;
}

AudioRow dsp_run(bool worker, u32 streams, u32 blocks, u32 ir_blocks) {
  perfsw::audio_decode_thread.force(worker);
  AudioRow row;
  alignas(64) static char memory[0x10000];
  dsp::Dsp* connection = nullptr;
  if (dsp::XDspConnectWithMaximumStreamLimit(memory, 0x10000, 2, streams, 2, &connection) != 0) {
    std::printf("dsp: connect failed\n");
    return row;
  }
  row.on_worker = dsp::detail::on_worker(connection);
  struct One {
    std::vector<float> ir, in, out;
    const dsp::Status* status = nullptr;
    dsp::Stream* stream = nullptr;
  };
  std::vector<One> s(streams);
  u32 seed = 11;
  for (One& one : s) {
    one.ir.resize(usize{2048} * ir_blocks);
    for (float& x : one.ir) x = static_cast<float>(static_cast<i32>(lcg(seed) >> 8) % 1000) * 1e-5f;
    one.in.resize(dsp::kBlockSize);
    one.out.resize(dsp::kBlockSize);
    dsp::StreamDesc desc{};
    desc.kind = dsp::kConvolution;
    desc.frames = 0x400;
    desc.channels = 1;
    desc.ir_floats = static_cast<u32>(one.ir.size());
    desc.ir = one.ir.data();
    if (dsp::XDspActivate(connection, &desc, &one.status, &one.stream) != 0) {
      std::printf("dsp: activate failed\n");
      return row;
    }
  }
  (void)dsp::detail::take_figures();
  const double start = now_ms();
  for (u32 b = 0; b < blocks; ++b) {
    for (One& one : s) {
      for (float& x : one.in) x = static_cast<float>(static_cast<i32>(lcg(seed) >> 8) % 2000) * 5e-4f;
      dsp::Command command{};
      command.gains[0] = command.gains[1] = 0.5f;
      command.input = one.in.data();
      command.output = one.out.data();
      dsp::XDspSubmitCommand(one.stream, &command, nullptr);
    }
    for (One& one : s) {
      while (dsp::detail::load_completed(*one.status) != b + 1) YieldProcessor();
      u64 word = 0;
      std::memcpy(&word, one.out.data() + 500, 8);
      row.check = (row.check ^ word) * 0x0100'0000'01b3ull;
    }
  }
  row.wall_ms = now_ms() - start;
  const dsp::detail::Figures f = dsp::detail::take_figures();
  row.calls = u64{blocks} * streams;
  row.caller_ms = f.caller_ms;
  row.caller_longest_us = f.caller_longest_us;
  row.worker_ms = f.worker_ms;
  row.wait_mean_us = f.wait_mean_us;
  row.wait_longest_us = f.wait_longest_us;
  for (One& one : s) dsp::XDspDeactivate(one.stream);
  dsp::XDspDisconnect(connection);
  perfsw::audio_decode_thread.force(std::nullopt);
  return row;
}

void audio_line(const char* what, const AudioRow& r, double per_second) {
  const double scale = r.calls == 0 ? 0.0 : per_second / static_cast<double>(r.calls);
  std::printf("%-34s %-7s %8llu %10.2f %10.1f %10.2f %9.0f %9.0f  %016llx\n", what, r.on_worker ? "worker" : "inline",
              static_cast<unsigned long long>(r.calls), r.caller_ms * scale, r.caller_longest_us, r.worker_ms * scale,
              r.wait_mean_us, r.wait_longest_us, static_cast<unsigned long long>(r.check));
}

void audio() {
  std::printf("\naudio: time on the caller's thread (the title's mixer), scaled to a second of play\n");
  std::printf("%-34s %-7s %8s %10s %10s %10s %9s %9s  %s\n", "case", "path", "calls", "caller", "longest", "worker",
              "queued", "queued", "check");
  std::printf("%-34s %-7s %8s %10s %10s %10s %9s %9s\n", "", "", "", "ms/s", "call us", "ms/s", "mean us", "max us");
  // Upstream's logs: 250 to 705 convolution blocks a second; a stream is 46.9 blocks a second.
  struct DspCase {
    const char* name;
    u32 streams, ir_blocks;
    double per_second;
  };
  for (const DspCase& c : {DspCase{"dsp 6 streams, 0.7 s response", 6, 16, 6 * 46.875},
                           DspCase{"dsp 15 streams, 0.7 s response", 15, 16, 15 * 46.875},
                           DspCase{"dsp 15 streams, 2.7 s response", 15, 64, 15 * 46.875}}) {
    for (int rep = 0; rep < 2; ++rep) {
      for (const bool worker : {false, true}) {
        const AudioRow r = dsp_run(worker, c.streams, 400, c.ir_blocks);
        if (rep == 1) audio_line(c.name, r, c.per_second);
      }
    }
  }
  // 50 packets a second a stream.
  struct ApuCase {
    const char* name;
    u32 streams;
  };
  for (const ApuCase& c : {ApuCase{"apu 16 streams of packets", 16}, ApuCase{"apu 64 streams of packets", 64}}) {
    for (int rep = 0; rep < 2; ++rep) {
      for (const bool worker : {false, true}) {
        const AudioRow r = apu_run(worker, c.streams, 300);
        if (rep == 1) {
          audio_line(c.name, r, c.streams * 50.0);
          if (!worker)
            std::printf("    (the stand-in decoder: %.1f us a packet)\n", r.caller_ms * 1000.0 / static_cast<double>(r.calls));
        }
      }
    }
  }
  std::printf("  check: the same on both paths of a case (the last samples of every result, hashed)\n");
}

// ---- storage

void storage(const std::filesystem::path& scratch, u64 file_mb, double seconds) {
  std::printf("\nstorage: threads reading 64 KiB pieces of one %llu MiB file at once (in the system's cache)\n",
              static_cast<unsigned long long>(file_mb));
  const auto path = scratch / L"larp-hle-bench-storage.bin";
  {
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    std::vector<u8> piece(1 << 20);
    u32 seed = 5;
    for (u64 m = 0; m < file_mb; ++m) {
      for (usize i = 0; i < piece.size(); i += 4) {
        const u32 w = lcg(seed);
        std::memcpy(piece.data() + i, &w, 4);
      }
      o.write(reinterpret_cast<const char*>(piece.data()), static_cast<std::streamsize>(piece.size()));
    }
  }
  const std::optional<bool> seeks = ds::detail::seek_penalty_for_tests(path);
  std::printf("  the scratch drive %s\n",
              !seeks ? "does not say whether it seeks (the new path would not be taken on it)"
                     : *seeks ? "seeks (the new path would not be taken on it)" : "does not seek (the new path is taken on it)");
  const u64 size = file_mb << 20;
  constexpr usize kPiece = 64 * 1024;
  std::printf("%-8s %14s %14s %8s  %s\n", "threads", "one handle", "handle a read", "gain", "check (both)");
  std::printf("%-8s %14s %14s\n", "", "MiB/s", "MiB/s");
  for (const int threads : {1, 2, 4, 6, 8, 12}) {
    double rate[2] = {};
    u64 check[2] = {};
    for (int rep = 0; rep < 3; ++rep) {
      for (const int side : {0, 1}) {
        perfsw::dstorage_worker_handles.force(side == 1);
        void* file = ds::detail::open_file_for_tests(path, false);
        if (file == nullptr) {
          std::printf("storage: the file did not open\n");
          return;
        }
        std::atomic<u64> pieces{0};
        std::atomic<u64> sum{0};
        std::atomic<bool> stop{false};
        // The same pieces in the same order a thread on both sides, a fixed count for the check.
        constexpr u32 kChecked = 2000;
        std::vector<std::thread> pool;
        const double start = now_ms();
        for (int t = 0; t < threads; ++t) {
          pool.emplace_back([&, t] {
            std::vector<u8> out(kPiece);
            u32 seed = 100 + static_cast<u32>(t);
            u64 mine = 0;
            u64 n = 0;
            while (!stop.load(std::memory_order_relaxed) || n < kChecked) {
              const u64 offset = (u64{lcg(seed)} * 4096) % (size - kPiece);
              if (ds::detail::read_for_tests(file, offset, out) != 0) break;
              if (n < kChecked) {
                u64 word = 0;
                std::memcpy(&word, out.data() + 1000, 8);
                mine += word;
              }
              ++n;
            }
            pieces.fetch_add(n);
            sum.fetch_add(mine);
          });
        }
        Sleep(static_cast<DWORD>(seconds * 1000.0));
        stop.store(true);
        for (std::thread& t : pool) t.join();
        const double took = (now_ms() - start) / 1000.0;
        const double mib = static_cast<double>(pieces.load()) * kPiece / (1 << 20) / took;
        rate[side] = std::max(rate[side], mib);
        check[side] = sum.load();
        ds::detail::release_file_for_tests(file);
      }
    }
    std::printf("%-8d %14.0f %14.0f %7.2fx  %016llx %s\n", threads, rate[0], rate[1], rate[0] > 0 ? rate[1] / rate[0] : 0.0,
                static_cast<unsigned long long>(check[0]), check[0] == check[1] ? "same" : "DIFFERENT");
  }
  perfsw::dstorage_worker_handles.force(std::nullopt);
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

// ---- store

// A zlib stream of one fixed-Huffman block of literals (no matches): inflate does a table step a byte.
std::vector<u8> zlib_literals(std::span<const u8> data) {
  std::vector<u8> s = {0x78, 0x01};
  u64 acc = 0;
  int bits = 0;
  const auto put = [&](u32 value, int n) {  // LSB first
    acc |= u64{value} << bits;
    bits += n;
    while (bits >= 8) {
      s.push_back(static_cast<u8>(acc));
      acc >>= 8;
      bits -= 8;
    }
  };
  const auto code = [&](u32 c, int n) {  // a Huffman code: MSB first
    u32 r = 0;
    for (int i = 0; i < n; ++i) r |= ((c >> i) & 1) << (n - 1 - i);
    put(r, n);
  };
  put(1, 1);  // last block
  put(1, 2);  // fixed codes
  for (const u8 b : data) {
    if (b < 144)
      code(0x30u + b, 8);
    else
      code(0x190u + (b - 144u), 9);
  }
  code(0, 7);  // end of block
  if (bits > 0) s.push_back(static_cast<u8>(acc));
  u32 a = 1, b2 = 0;
  for (const u8 x : data) {
    a = (a + x) % 65521;
    b2 = (b2 + a) % 65521;
  }
  const u32 adler = b2 << 16 | a;
  for (int k = 3; k >= 0; --k) s.push_back(static_cast<u8>(adler >> (k * 8)));
  return s;
}

void** vt(void* obj) { return *static_cast<void***>(obj); }
template <class F>
F slot(void* obj, usize i) {
  return reinterpret_cast<F>(vt(obj)[i]);
}

void store(const std::filesystem::path& scratch) {
  namespace st = ds::store;
  std::printf("\nstore: a zlib-only request through a queue, inflated every time or read from the store\n");
  const auto dir = scratch / (L"larp-hle-bench-store-" + std::to_wstring(GetCurrentProcessId()));
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  st::open(dir);
  st::detail::wait_idle(5000);
  void* f = nullptr;
  if (ds::DStorageGetFactory(&ds::kFactory, &f) != 0) return;
  using Hr = ds::Hresult;
  std::printf("%-12s %8s %14s %14s %8s  %s\n", "result", "requests", "inflated", "from the store", "gain", "bytes");
  std::printf("%-12s %8s %14s %14s\n", "", "", "us a request", "us a request");
  for (const usize size : {usize{16} << 10, usize{128} << 10, usize{1} << 20, usize{4} << 20}) {
    constexpr u32 kRequests = 48;
    // Each request its own stream in one file.
    std::vector<std::vector<u8>> plain(kRequests);
    std::vector<u64> at(kRequests), packed_size(kRequests);
    const auto path = dir / (L"zlib-" + std::to_wstring(size) + L".bin");
    {
      std::ofstream o(path, std::ios::binary | std::ios::trunc);
      u32 seed = static_cast<u32>(size) + GetTickCount();
      u64 offset = 0;
      for (u32 i = 0; i < kRequests; ++i) {
        plain[i].resize(size);
        // Text-like bytes: mostly 8-bit codes.
        for (u8& b : plain[i]) b = static_cast<u8>(32 + (lcg(seed) >> 24) % 96);
        const std::vector<u8> packed = zlib_literals(plain[i]);
        at[i] = offset;
        packed_size[i] = packed.size();
        o.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(packed.size()));
        offset += packed.size();
      }
    }
    void* file = nullptr;
    if (slot<Hr (*)(void*, const wchar_t*, const ds::Guid*, void**)>(f, 4)(f, path.c_str(), nullptr, &file) != 0) return;
    ds::QueueDesc d{};
    d.capacity = 256;
    d.name = "bench";
    void* q = nullptr;
    slot<Hr (*)(void*, const ds::QueueDesc*, const ds::Guid*, void**)>(f, 10)(f, &d, nullptr, &q);
    void* a = nullptr;
    slot<Hr (*)(void*, u32, const char*, const ds::Guid*, void**)>(f, 5)(f, 4, "bench", nullptr, &a);
    std::vector<std::vector<u8>> out(kRequests, std::vector<u8>(size));
    bool same = true;
    // One pass: every request queued, submitted once, waited for.
    const auto pass = [&] {
      for (auto& o : out) std::fill(o.begin(), o.end(), u8{0});
      const double start = now_ms();
      for (u32 i = 0; i < kRequests; ++i) {
        ds::Request r{};
        r.options = ds::kZlib;
        r.source = file;
        r.offset = at[i];
        r.source_size = static_cast<u32>(packed_size[i]);
        r.destination = out[i].data();
        r.destination_size = static_cast<u32>(size);
        slot<void (*)(void*, const ds::Request*)>(q, 3)(q, &r);
      }
      slot<void (*)(void*, void*, u32)>(q, 4)(q, a, 0);
      slot<void (*)(void*)>(q, 6)(q);
      while (!slot<bool (*)(void*, u32)>(a, 3)(a, 0)) Sleep(0);
      const double took = now_ms() - start;
      for (u32 i = 0; i < kRequests; ++i) same = same && out[i] == plain[i];
      return took * 1000.0 / kRequests;
    };
    perfsw::dstorage_store_zlib.force(false);
    double inflated = 1e30;
    for (int rep = 0; rep < 5; ++rep) inflated = std::min(inflated, pass());
    perfsw::dstorage_store_zlib.force(true);
    (void)pass();  // inflated and kept
    st::detail::wait_idle(20000);
    double stored = 1e30;
    for (int rep = 0; rep < 5; ++rep) stored = std::min(stored, pass());
    perfsw::dstorage_store_zlib.force(std::nullopt);
    std::printf("%-12s %8u %14.0f %14.0f %7.2fx  %s\n", (std::to_string(size >> 10) + " KiB").c_str(), kRequests, inflated,
                stored, stored > 0 ? inflated / stored : 0.0, same ? "same" : "DIFFERENT");
    slot<void (*)(void*)>(q, 8)(q);
    slot<u32 (*)(void*)>(q, 2)(q);
    slot<u32 (*)(void*)>(a, 2)(a);
    slot<u32 (*)(void*)>(file, 2)(file);
  }
  std::printf("  (the wall time of a pass of 48 requests on the queue's workers, the best of 5; the store's files stay\n"
              "   open until the process ends: %ls)\n",
              dir.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path scratch;
  std::string only;
  u64 file_mb = 1024;
  double seconds = 1.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string_view k = argv[i];
    if (k == "--scratch") scratch = argv[i + 1];
    if (k == "--only") only = argv[i + 1];
    if (k == "--file-mb") file_mb = std::strtoull(argv[i + 1], nullptr, 10);
    if (k == "--seconds") seconds = std::strtod(argv[i + 1], nullptr);
  }
  if (scratch.empty()) {
    std::printf("usage: larp_hle_bench --scratch <dir> [--only audio|storage|store] [--file-mb N] [--seconds N]\n");
    return 2;
  }
  std::error_code ec;
  std::filesystem::create_directories(scratch, ec);
  SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
  if (only.empty() || only == "audio") audio();
  if (only.empty() || only == "storage") storage(scratch, file_mb, seconds);
  if (only.empty() || only == "store") store(scratch);
  return 0;
}
