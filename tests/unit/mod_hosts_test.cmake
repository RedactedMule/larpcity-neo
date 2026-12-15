cmake_minimum_required(VERSION 3.28)
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/Mods.cmake")

if(TEST_INVALID_HOST)
  larp_mod_hosts("const ASI_HOSTS: &[&str] = &[\"Bad Name.dll\"];" rejected)
  return()
endif()

# The generated list respects explicit replacement and opt-out in the Rust source.
larp_mod_hosts("" fallback)
larp_mod_hosts("const ASI_HOSTS: &[&str] = &[];" empty)
larp_mod_hosts("const ASI_HOSTS: &[&str] = &[\"other.dll\", \"two_2.dll\"];" supplied)
if(NOT fallback STREQUAL "\"vicehook.dll\"" OR NOT empty STREQUAL "" OR
   NOT supplied STREQUAL "\"other.dll\";\"two_2.dll\"")
  message(FATAL_ERROR "Unexpected mod host lists. Default [${fallback}], empty [${empty}], supplied [${supplied}]")
endif()
