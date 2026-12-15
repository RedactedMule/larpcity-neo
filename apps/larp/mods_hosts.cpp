// cmake/Mods.cmake generates the list from ASI_HOSTS or the built-in fallback.
#include <string_view>

#include "mods.h"

namespace larp::app::mods {

namespace {

using namespace std::string_view_literals;

// The first entry only keeps the array from being empty.
constexpr std::string_view kHosts[] = {
    ""sv,
#include "mod_hosts.inc"
};

}  // namespace

std::span<const std::string_view> release_hosts() noexcept { return std::span<const std::string_view>(kHosts).subspan(1); }

}  // namespace larp::app::mods
