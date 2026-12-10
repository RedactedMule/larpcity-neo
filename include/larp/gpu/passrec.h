// The pass recorder (port of larp-gpu passrec.rs, release 06c7b857). For chosen
// programs (`LARP_RECORD`), everything an execution reads and writes, on the
// card: its textures copied before and after it, its tables' constants as the
// title had them at the bind and at the submission and as the card reads them,
// and where it stands among the run's submissions. The title's clears are
// lines among them (`clear`).
//
// Two ways to keep it:
// - The ring: the copies go into one buffer on the card, the records of the
//   last `RING_FRAMES` frames are kept, and nothing is read back until a
//   trigger fires (a flash in the presented picture, `LARP_RECORD_FLASH=1`).
//   Then the ring is read back and saved as `record-<frame>-<n>/`.
// - The toggle (F8): every frame's copies go straight into read-back buffers
//   of a pool, and a writer thread saves each once the card has run its list,
//   into `record-toggle-<first frame>/`.
//
// A copy goes into a buffer with the texture's placed footprint (the bytes a
// texture of the same format holds, row by row), as `PRB1` files hold them.
// The toggle's copies are not files of their own: a read-back chunk is one
// file and a frame's constants are one, and `packs.txt` says where each name
// lies in them (`write_chunks`). Nothing here changes a texture's layout for
// the title: a copy takes its texture from the layout the list's last use of
// it needs to the copy source layout and back (`barriers::read_first`, which
// the release builds only with its `diagnostics` feature and which is carried
// here from `barriers::around`).
//
// The Rust module is built only with `diagnostics`. Every call site of it is
// behind `#[cfg(feature = "diagnostics")]`:
// - draw.rs 4257/5074/6459/6759/6990 `after`, 4257 `record_before` (and
//   4268/4284 `record_before`/`record_views`), 4269 `on`;
// - heapfeed.rs 760 `flip`;
// - host.rs 13393 `submitted`, 14876 `line`, 17175 `rows`, 17196 `rows_sent`;
// - list.rs 1789/1836 `clear`;
// - queue.rs 1184 `present_begins`, 1287 `presented`;
// - larp-hle gameinput.rs 447-466 (F8) `on` and `key`.
// The C++ build has no diagnostics feature: draw's diagnostics half is
// unported (gpu/draw_dispatch.h), and none of those files calls this module.
// This port is therefore the module and its tests only; it is not wired into
// draw, list, queue, host or heapfeed.
//
// What passrec.rs asks of parts that are not ported (host.rs's HostList and
// read_title, capture's folder, shadow's offset/left/buffer of a fed-heap
// copy) goes through one narrow table, `PassrecHooks`. Everything else is
// called directly: resource's host copies and depth twins, descriptor's
// placed textures, pipeline's host pipelines, barriers' `around`/`wait`/
// `record_textures`, heapfeed's `holding`, hostmem's account, host's device and
// retirement ordinals, and queue's present counter. With a hook unset the
// part is not there: the function does nothing that needs it, as the Rust does
// with no host.
//
// What differs, and why: the configuration's trim is ASCII white space (the
// Rust trims Unicode white space; every switch is ASCII); the
// diagnostics-only `barriers::wait(Wait::Dump)` is recorded as
// `Wait::CopyBefore`, the same global barrier (SYNC_ALL/COMMON to
// SYNC_COPY/COMMON), since the C++ `list::Wait` has no `Dump`; and the Rust's
// `tracing` lines are `log_text`.
//
// Known differences from passrec.rs (06c7b857): the warning strings'
// `quoted` escaping differs from Rust's `escape_debug` for NUL, DEL and
// non-ASCII bytes; `file_word` iterates bytes where Rust iterates chars, so
// non-ASCII place text would differ (the places made here are ASCII);
// `parse_f32` goes through `strtof`, which accepts hex floats and locale
// decimal separators that Rust rejects; an environment value that is not
// valid UTF-8 is absent in Rust (`var().ok()`) but is parsed as raw bytes
// here; `Wait::Dump` is recorded as `Wait::CopyBefore` (the same global
// barrier, without Rust's `capture::keep_last_op` and `SITE_DUMP`); the
// structured `tracing` fields are rendered as parenthetical text in the
// `log_text` lines rather than in tracing's field layout; and the F8 wiring
// is split: `src/ffi/rust_gpu_win.cpp` binds `larp_rs_passrec_on`/`key` to
// the Rust recorder (the live path via the hle gpu hooks), while this
// port's `on()`/`key()` have no caller, so the wiring must unify them.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/resource.h"

struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::list {
struct HostList;
}  // namespace larp::gpu::list

namespace larp::gpu::pipeline {
struct HostPipeline;
}  // namespace larp::gpu::pipeline

namespace larp::gpu::passrec {

// Placed footprints start on 512 bytes.
inline constexpr u64 kAlign = 512;
// The read-back buffer a save of the ring goes through.
inline constexpr u64 kStaging = u64{64} << 20;
// Frames after which a list's watched executions that were never submitted,
// and a toggle chunk's copies whose lists were never submitted, are given up.
inline constexpr u64 kGiveUp = 120;

// Frames the ring keeps, sized to the flash detector's 4 slots (`kSlots`): a
// flash in frame b is found once frame b+1's rows are read, up to 3 presents
// later, so at that present the ring must still hold b-1 to b+4.
inline constexpr usize kRingFrames = 8;
// The most bytes of one constant range kept.
inline constexpr u32 kConstMax = 4096;
// Saves of the ring at most, and the frames between two.
inline constexpr u32 kMostSaves = 6;
inline constexpr u64 kRearm = 120;
// The flash detector: rows and columns of blocks sampled in the presented
// picture (rows a multiple of 4), the jump from both neighbours that is a
// flash where the neighbours agree within `kAgree`, and the blocks that must
// show it.
inline constexpr u32 kFlashRows = 36;
inline constexpr u32 kFlashColumns = 32;
inline constexpr f32 kJump = 0.06f;
inline constexpr f32 kAgree = 0.02f;
inline constexpr u32 kFlashBlocks = 1;
// The crop applies to textures of this many texels or more a side.
inline constexpr u32 kCropMin = 64;
// Read-back slots for the presented rows: a present's rows are read when its
// copy has run, up to this many presents later.
inline constexpr usize kSlots = 4;

// A view a table of the bound pipeline names: the stage, root parameter, entry
// and the title's record.
struct Named {
  std::string_view stage;
  u8 slot = 0;
  u32 entry = 0;
  descriptor::View view;
};

// What `after` copies of an execution `before` took.
struct Token {
  u64 list = 0;
  u64 id = 0;
  u64 record_frame = 0;
  std::vector<std::tuple<std::shared_ptr<resource::HostTexture>, std::string, usize>> outputs;
};

// What passrec.rs asks of parts not ported yet. Each is named for the Rust
// function it stands for; null: the part is not there.
struct PassrecHooks {
  // --- host.rs: HostList ---
  u64 (*list_id)(const list::HostList* list) = nullptr;
  // HostList::last_use: the legacy state of the list's last use of the host
  // texture (none: no use, or state 0).
  std::optional<u32> (*list_last_use)(const list::HostList* list,
                                      const std::shared_ptr<resource::HostTexture>& copy) = nullptr;
  // HostList::list (borrowed).
  ID3D12GraphicsCommandList* (*list_commands)(const list::HostList* list) = nullptr;
  // HostList::reset / close.
  void (*list_reset)(const list::HostList* list) = nullptr;
  void (*list_close)(const list::HostList* list) = nullptr;
  // Host::new_closed_list: a list of the layer's own (null: none). It is let go
  // through `list_drop`.
  list::HostList* (*host_new_closed_list)() = nullptr;
  void (*list_drop)(list::HostList* list) = nullptr;
  // host.execute(&[list]): run the layer's lists and wait for them.
  void (*host_execute)(std::span<const list::HostList*> lists) = nullptr;
  // host::read_title: title memory at `address` into `into`; false: not
  // readable.
  bool (*host_read_title)(u64 address, std::span<u8> into) = nullptr;
  // --- capture.rs ---
  // capture::folder: the run's capture folder, if it has one.
  std::optional<std::filesystem::path> (*capture_folder)() = nullptr;
  // --- shadow.rs, for heapfeed's fed copy ---
  // Shadow::offset_in(address): the byte of the copy title `address` lies at.
  std::optional<u64> (*shadow_offset)(const std::shared_ptr<const void>& shadow, u64 address) = nullptr;
  // Shadow::left(address): the bytes the copy holds from `address` on.
  u64 (*shadow_left)(const std::shared_ptr<const void>& shadow, u64 address) = nullptr;
  // Shadow::buffer (borrowed).
  ID3D12Resource* (*shadow_buffer)(const std::shared_ptr<const void>& shadow) = nullptr;
};
void set_passrec_hooks(const PassrecHooks& hooks) noexcept;
[[nodiscard]] PassrecHooks passrec_hooks() noexcept;

// Whether the recorder is on (`LARP_RECORD` names a program).
[[nodiscard]] bool on();

// Before an execution of `p` on `list` (`what`: the command and its counts as
// recorded), with the views its tables name (`views`), its render targets and
// its depth target (and whether it writes it). Records what it reads; `after`
// what it wrote.
[[nodiscard]] std::optional<Token> before(const list::HostList& list, const pipeline::HostPipeline& p,
                                          std::function<std::string()> what,
                                          std::function<std::vector<Named>()> views, std::span<const usize> targets,
                                          std::optional<std::pair<usize, bool>> depth);

// The title's clear of `resource` on `list` (`what`: its value and rectangles),
// a line among the list's recorded executions with no copy and no constants.
void clear(const list::HostList& list, usize resource, std::function<std::string()> what);

// After the execution `before` gave `token` for: copies of what it wrote.
void after(const list::HostList& list, std::optional<Token> token);

// At the submission of `list` (its steps, host.rs): its watched executions get
// their submission and frame, their constants' bytes now.
void submitted(const list::HostList& list);

// The title's frame heaps flipped.
void flip();

// At the title's present, before anything of it is sent.
void present_begins();

// After the title's present of `frame` and the host's: the frame's ordinals,
// the flash detector, the keys, a save, the toggle's frames.
void presented(u64 frame);

// In the host's present list, with `texture` (the presented picture) where a
// copy reads it: every Nth row copied into a read-back slot. Whether it was.
[[nodiscard]] bool rows(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u64 frame);

// The present list `rows` recorded into was sent: `flown`, the submission it
// flies as, or 0 if it was run and waited for.
void rows_sent(bool recorded, u64 flown);

// The recorder's key was pressed (F8): start or stop continuous recording.
void key();

// The report's line, per frame.
void line(f64 frames);

namespace detail {

struct Watch {
  // 8 or 16 lowercase hex digits: the program hash's first digits.
  std::string prefix;
  // Textures too (no `:c` suffix).
  bool textures = false;
};

struct Config {
  std::vector<Watch> watch;
  // Executions of a watched program recorded in full per frame.
  u32 first = 4;
  // Texture copies and constant ranges a frame.
  u32 copies = 64;
  u32 consts = 512;
  u64 ring = u64{2048} << 20;
  bool flash = false;
  // x, y, w, h in fractions of each texture.
  std::optional<std::array<f32, 4>> crop;
  // Depth textures are copied too.
  bool depth = true;
  u64 pool = u64{1024} << 20;
  u64 chunk = u64{128} << 20;
  u64 backlog = u64{1536} << 20;
  u64 session_cap = u64{40} << 30;
};

// Where a copy's bytes are on the card.
struct Dest {
  enum class Kind : u8 { Ring, Pool };
  Kind kind = Kind::Ring;
  // Ring: at this position of the ring's stream (the byte is `pos % cap`).
  u64 pos = 0;
  u64 len = 0;
  // Pool: in a toggle chunk.
  usize chunk = 0;
  u64 offset = 0;
};

// What came of a texture copy.
struct Outcome {
  enum class Kind : u8 { Copied, Same, Refused };
  Kind kind = Kind::Refused;
  Dest dest;
  // Same: the execution and the place of that copy.
  u64 same_exec = 0;
  std::string same_place;
  // Refused: why.
  const char* why = "";
};

struct TexCopy {
  // `in` (before the execution) or `out` (after it).
  const char* role = "";
  std::string place;
  // The title's resource and the host texture.
  usize resource = 0;
  usize host = 0;
  u32 format = 0;
  // The footprint's format, and the texture's size (w, h, depth or slices).
  u32 footprint = 0;
  std::array<u32, 3> size{};
  // The box copied, in texels: x, y, w, h.
  std::array<u32, 4> boxed{};
  u32 pitch = 0;
  u32 rows = 0;
  u32 state = 0;
  Outcome outcome;

  [[nodiscard]] std::string tail(u64 exec) const;
  [[nodiscard]] std::array<u32, 5> header() const;
};

struct ConstRange {
  std::string place;
  u64 address = 0;
  // The bytes kept, and the view's size.
  u32 size = 0;
  u32 view = 0;
  std::vector<u8> bind;
  std::optional<std::vector<u8>> submit;
  std::expected<Dest, const char*> card;
};

struct Exec {
  u64 id = 0;
  std::string program;
  std::string what;
  u64 list = 0;
  // Its place among the list's watched executions.
  u32 pos = 0;
  u64 record_frame = 0;
  bool toggle = false;
  // Set at the list's submission: the run's submission ordinal, the list's
  // place in it, the frame.
  u64 submission = 0;
  u32 in_submission = 0;
  u64 frame = 0;
  bool full = false;
  std::vector<TexCopy> copies;
  std::vector<ConstRange> consts;
};

struct Frame {
  u64 frame = 0;
  // Submission ordinals at the title's heap flips, at its present, and after
  // the host's present.
  std::vector<u64> flips;
  std::optional<u64> present;
  std::optional<u64> host_present;
  std::vector<Exec> execs;
  // Executions counted only: program, count, first and last submission.
  std::vector<std::tuple<std::string, u64, u64, u64>> counted;
};

// The parsed configuration (`config()`), the same as the Rust's `read_config`.
[[nodiscard]] std::optional<Config> read_config();
// The process's one configuration (the Rust's OnceLock<Option<Config>>).
[[nodiscard]] const Config* config();
// The debug line `read_config` writes, for `c` (tests).
[[nodiscard]] std::string config_line(const Config& c);

// `place` with every character that is not ASCII alphanumeric as '-'.
[[nodiscard]] std::string file_word(std::string_view place);
// Block-compressed formats (4x4 texel blocks).
[[nodiscard]] bool compressed(u32 format) noexcept;
// The box of a texture `w` x `h` the crop takes: x, y, w, h.
[[nodiscard]] std::array<u32, 4> crop_box(const Config& c, u32 w, u32 h, bool block, bool depth_stencil) noexcept;
// A 16-bit float.
[[nodiscard]] f32 half(u16 h) noexcept;
// The luma of the texel at `p` of `format`.
[[nodiscard]] f32 luma(u32 format, std::span<const u8> p) noexcept;
// Rounds `x` up to the next multiple of `n`.
[[nodiscard]] u64 next_multiple_of(u64 x, u64 n) noexcept;

// The index's text for `frames`. `valid`: for the ring, whether a copy at a
// stream position is still there (null: no such test); `dropped`: for the
// toggle, the frames (at recording) whose copies were dropped.
[[nodiscard]] std::string index_text(const std::vector<Frame>& frames, std::string_view kind, std::string_view why,
                                     const std::function<bool(u64)>* valid, std::span<const u64> dropped);

// A frame's constants as the title had them at the bind and at the submission,
// packed as `f<frame>-consts.bin` with its `packs.txt` lines (tests).
[[nodiscard]] std::pair<std::vector<u8>, std::string> constant_pack(const Frame& f);

// One step of the flash detector's history (the Rust's loop in `flash_poll`)
// over the newest three frames; updates `best` and returns the flash found.
[[nodiscard]] std::optional<std::tuple<u64, u32, f32>> flash_step(
    std::deque<std::pair<u64, std::vector<f32>>>& history, u64 frame, std::vector<f32> means, f32& best);

// Writes a file (a PRB1 header then the bytes); returns the bytes written, 0
// on error. Counts into the report and the session.
[[nodiscard]] u64 write_file(const std::filesystem::path& path, std::optional<std::array<u32, 5>> head,
                             std::span<const u8> bytes);
// Appends `text` to `path`.
void append(const std::filesystem::path& path, std::string_view text);

// The bytes handed to the writer and not yet written.
[[nodiscard]] u64 queued_bytes();
// Bytes queued, added by the counters, since the last report (tests).
[[nodiscard]] u64 counted(u32 index);
// Forgets the configuration, the records, the pool, the ring, the frames, the
// counters and the triggers (tests). The writer thread keeps its queue.
void reset() noexcept;

}  // namespace detail

}  // namespace larp::gpu::passrec
