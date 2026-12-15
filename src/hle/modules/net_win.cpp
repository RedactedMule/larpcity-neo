// The net module's host side on Windows: the host's own ws2_32/winhttp, called
// once net.cpp's vetting passed. See larp/hle/modules/net.h.

#include <windows.h>

#include "larp/hle/host.h"
#include "net_internal.h"

namespace larp::hle::net::host_side {

namespace {

constexpr u32 kSioGetExtensionFunctionPointer = 0xC8000006u;

// WSAID_CONNECTEX as the 16 bytes `WSAIoctl` reads.
struct Guid {
  u32 a;
  u16 b;
  u16 c;
  u8 d[8];
};
static_assert(sizeof(Guid) == 16);

constexpr Guid kWsaIdConnectEx{0x25a207b9, 0xddf3, 0x4660, {0x8e, 0xe9, 0x76, 0xe5, 0x8c, 0x74, 0x06, 0x3e}};

using IoctlFn = i32(Socket, u32, const void*, u32, void*, u32, u32*, void*, const void*);
using ConnectExFn = i32(Socket, const u8*, i32, const void*, u32, u32*, void*);

}  // namespace

void wsa_error(i32 code) { LARP_HLE_HOST("ws2_32.dll", "WSASetLastError", void(i32))(code); }

void last_error(u32 code) { ::SetLastError(code); }

i32 connect(Socket s, const u8* name, i32 len) {
  return LARP_HLE_HOST("ws2_32.dll", "connect", i32(Socket, const u8*, i32))(s, name, len);
}

i32 WSAConnect(Socket s, const u8* name, i32 len, const void* caller_data, void* callee_data, const void* sqos,
               const void* gqos) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAConnect",
                       i32(Socket, const u8*, i32, const void*, void*, const void*, const void*))(
      s, name, len, caller_data, callee_data, sqos, gqos);
}

i32 WSAConnectByNameA(Socket s, const char* node, const char* service, u32* local_len, void* local, u32* remote_len,
                      void* remote, const void* timeout, void* reserved) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAConnectByNameA",
                       i32(Socket, const char*, const char*, u32*, void*, u32*, void*, const void*, void*))(
      s, node, service, local_len, local, remote_len, remote, timeout, reserved);
}

i32 WSAConnectByNameW(Socket s, const wchar_t* node, const wchar_t* service, u32* local_len, void* local,
                      u32* remote_len, void* remote, const void* timeout, void* reserved) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAConnectByNameW",
                       i32(Socket, const wchar_t*, const wchar_t*, u32*, void*, u32*, void*, const void*, void*))(
      s, node, service, local_len, local, remote_len, remote, timeout, reserved);
}

i32 WSAConnectByList(Socket s, const u8* list, u32* local_len, void* local, u32* remote_len, void* remote,
                     const void* timeout, void* reserved) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAConnectByList",
                       i32(Socket, const u8*, u32*, void*, u32*, void*, const void*, void*))(
      s, list, local_len, local, remote_len, remote, timeout, reserved);
}

Socket WSAJoinLeaf(Socket s, const u8* name, i32 len, const void* caller_data, void* callee_data, const void* sqos,
                   const void* gqos, u32 flags) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAJoinLeaf",
                       Socket(Socket, const u8*, i32, const void*, void*, const void*, const void*, u32))(
      s, name, len, caller_data, callee_data, sqos, gqos, flags);
}

i32 WSAIoctl(Socket s, u32 code, const void* input, u32 input_len, void* output, u32 output_len, u32* returned,
             void* overlapped, const void* completion) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAIoctl", IoctlFn)(s, code, input, input_len, output, output_len, returned,
                                                          overlapped, completion);
}

i32 connect_ex(Socket s, const u8* name, i32 len, const void* send, u32 send_len, u32* sent, void* overlapped) {
  uptr real = 0;
  u32 size = 0;
  const auto ioctl = LARP_HLE_HOST("ws2_32.dll", "WSAIoctl", IoctlFn);
  const Guid guid = kWsaIdConnectEx;
  const i32 found = ioctl(s, kSioGetExtensionFunctionPointer, &guid, 16, &real, 8, &size, nullptr, nullptr);
  if (found != 0 || real == 0) return 0;
  // The provider's `ConnectEx` for this socket.
  return reinterpret_cast<ConnectExFn*>(real)(s, name, len, send, send_len, sent, overlapped);
}

// A connection-oriented socket, whose sends go to the peer `connect` vetted.
bool stream(Socket s) {
  constexpr i32 kSolSocket = 0xffff;
  constexpr i32 kSoType = 0x1008;
  constexpr i32 kSockStream = 1;
  i32 kind = 0;
  i32 len = 4;
  const auto getsockopt = LARP_HLE_HOST("ws2_32.dll", "getsockopt", i32(Socket, i32, i32, i32*, i32*));
  return getsockopt(s, kSolSocket, kSoType, &kind, &len) == 0 && kind == kSockStream;
}

i32 sendto(Socket s, const u8* buf, i32 len, i32 flags, const u8* to, i32 to_len) {
  return LARP_HLE_HOST("ws2_32.dll", "sendto", i32(Socket, const u8*, i32, i32, const u8*, i32))(s, buf, len, flags, to,
                                                                                                 to_len);
}

i32 WSASendTo(Socket s, const void* buffers, u32 count, u32* sent, u32 flags, const u8* to, i32 to_len,
              void* overlapped, const void* completion) {
  return LARP_HLE_HOST("ws2_32.dll", "WSASendTo",
                       i32(Socket, const void*, u32, u32*, u32, const u8*, i32, void*, const void*))(
      s, buffers, count, sent, flags, to, to_len, overlapped, completion);
}

i32 WSASendMsg(Socket s, const void* message, u32 flags, u32* sent, void* overlapped, const void* completion) {
  return LARP_HLE_HOST("ws2_32.dll", "WSASendMsg", i32(Socket, const void*, u32, u32*, void*, const void*))(
      s, message, flags, sent, overlapped, completion);
}

i32 bind(Socket s, const u8* name, i32 len) {
  return LARP_HLE_HOST("ws2_32.dll", "bind", i32(Socket, const u8*, i32))(s, name, len);
}

i32 getaddrinfo(const char* node, const char* service, const void* hints, void** result) {
  return LARP_HLE_HOST("ws2_32.dll", "getaddrinfo", i32(const char*, const char*, const void*, void**))(node, service,
                                                                                                        hints, result);
}

i32 GetAddrInfoW(const wchar_t* node, const wchar_t* service, const void* hints, void** result) {
  return LARP_HLE_HOST("ws2_32.dll", "GetAddrInfoW", i32(const wchar_t*, const wchar_t*, const void*, void**))(
      node, service, hints, result);
}

i32 GetAddrInfoExA(const char* name, const char* service, u32 name_space, const void* provider, const void* hints,
                   void** result, const void* timeout, void* overlapped, const void* completion, Handle* handle) {
  return LARP_HLE_HOST(
      "ws2_32.dll", "GetAddrInfoExA",
      i32(const char*, const char*, u32, const void*, const void*, void**, const void*, void*, const void*, Handle*))(
      name, service, name_space, provider, hints, result, timeout, overlapped, completion, handle);
}

i32 GetAddrInfoExW(const wchar_t* name, const wchar_t* service, u32 name_space, const void* provider, const void* hints,
                   void** result, const void* timeout, void* overlapped, const void* completion, Handle* handle) {
  return LARP_HLE_HOST("ws2_32.dll", "GetAddrInfoExW",
                       i32(const wchar_t*, const wchar_t*, u32, const void*, const void*, void**, const void*, void*,
                           const void*, Handle*))(name, service, name_space, provider, hints, result, timeout,
                                                  overlapped, completion, handle);
}

void* gethostbyname(const char* name) { return LARP_HLE_HOST("ws2_32.dll", "gethostbyname", void*(const char*))(name); }

Handle WSAAsyncGetHostByName(Handle window, u32 message, const char* name, char* buf, i32 buf_len) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAAsyncGetHostByName", Handle(Handle, u32, const char*, char*, i32))(
      window, message, name, buf, buf_len);
}

void* gethostbyaddr(const char* addr, i32 len, i32 kind) {
  return LARP_HLE_HOST("ws2_32.dll", "gethostbyaddr", void*(const char*, i32, i32))(addr, len, kind);
}

Handle WSAAsyncGetHostByAddr(Handle window, u32 message, const char* addr, i32 len, i32 kind, char* buf, i32 buf_len) {
  return LARP_HLE_HOST("ws2_32.dll", "WSAAsyncGetHostByAddr", Handle(Handle, u32, const char*, i32, i32, char*, i32))(
      window, message, addr, len, kind, buf, buf_len);
}

i32 getnameinfo(const u8* sa, i32 sa_len, char* host_out, u32 host_len, char* serv, u32 serv_len, i32 flags) {
  return LARP_HLE_HOST("ws2_32.dll", "getnameinfo", i32(const u8*, i32, char*, u32, char*, u32, i32))(
      sa, sa_len, host_out, host_len, serv, serv_len, flags);
}

i32 GetNameInfoW(const u8* sa, i32 sa_len, wchar_t* host_out, u32 host_len, wchar_t* serv, u32 serv_len, i32 flags) {
  return LARP_HLE_HOST("ws2_32.dll", "GetNameInfoW", i32(const u8*, i32, wchar_t*, u32, wchar_t*, u32, i32))(
      sa, sa_len, host_out, host_len, serv, serv_len, flags);
}

Handle WinHttpConnect(Handle session, const wchar_t* server, u16 port, u32 reserved) {
  return LARP_HLE_HOST("winhttp.dll", "WinHttpConnect", Handle(Handle, const wchar_t*, u16, u32))(session, server, port,
                                                                                                  reserved);
}

Handle WinHttpOpen(const wchar_t* agent, u32 access, const wchar_t* proxy, const wchar_t* bypass, u32 flags) {
  return LARP_HLE_HOST("winhttp.dll", "WinHttpOpen", Handle(const wchar_t*, u32, const wchar_t*, const wchar_t*, u32))(
      agent, access, proxy, bypass, flags);
}

i32 WinHttpSetOption(Handle handle, u32 option, const void* buffer, u32 len) {
  return LARP_HLE_HOST("winhttp.dll", "WinHttpSetOption", i32(Handle, u32, const void*, u32))(handle, option, buffer,
                                                                                              len);
}

}  // namespace larp::hle::net::host_side
