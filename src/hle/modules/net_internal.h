// The calls the net module makes after a call passed its vetting: the host's ws2_32/winhttp on Windows
// (net_win.cpp). Signatures as the exports in net.h.
#pragma once

#include "larp/hle/modules/net.h"

namespace larp::hle::net::host_side {

// WSASetLastError.
void wsa_error(i32 code);
// SetLastError for WinHTTP.
void last_error(u32 code);

i32 connect(Socket s, const u8* name, i32 len);
i32 WSAConnect(Socket s, const u8* name, i32 len, const void* caller_data, void* callee_data, const void* sqos,
               const void* gqos);
i32 WSAConnectByNameA(Socket s, const char* node, const char* service, u32* local_len, void* local, u32* remote_len,
                      void* remote, const void* timeout, void* reserved);
i32 WSAConnectByNameW(Socket s, const wchar_t* node, const wchar_t* service, u32* local_len, void* local,
                      u32* remote_len, void* remote, const void* timeout, void* reserved);
i32 WSAConnectByList(Socket s, const u8* list, u32* local_len, void* local, u32* remote_len, void* remote,
                     const void* timeout, void* reserved);
Socket WSAJoinLeaf(Socket s, const u8* name, i32 len, const void* caller_data, void* callee_data, const void* sqos,
                   const void* gqos, u32 flags);
i32 WSAIoctl(Socket s, u32 code, const void* input, u32 input_len, void* output, u32 output_len, u32* returned,
             void* overlapped, const void* completion);
// `ConnectEx` for `s` after the vetting (Windows: the provider's, found through the host's WSAIoctl).
i32 connect_ex(Socket s, const u8* name, i32 len, const void* send, u32 send_len, u32* sent, void* overlapped);
// SO_TYPE of `s` is SOCK_STREAM.
bool stream(Socket s);
i32 sendto(Socket s, const u8* buf, i32 len, i32 flags, const u8* to, i32 to_len);
i32 WSASendTo(Socket s, const void* buffers, u32 count, u32* sent, u32 flags, const u8* to, i32 to_len,
              void* overlapped, const void* completion);
i32 WSASendMsg(Socket s, const void* message, u32 flags, u32* sent, void* overlapped, const void* completion);
i32 bind(Socket s, const u8* name, i32 len);
i32 getaddrinfo(const char* node, const char* service, const void* hints, void** result);
i32 GetAddrInfoW(const wchar_t* node, const wchar_t* service, const void* hints, void** result);
i32 GetAddrInfoExA(const char* name, const char* service, u32 name_space, const void* provider, const void* hints,
                   void** result, const void* timeout, void* overlapped, const void* completion, Handle* handle);
i32 GetAddrInfoExW(const wchar_t* name, const wchar_t* service, u32 name_space, const void* provider, const void* hints,
                   void** result, const void* timeout, void* overlapped, const void* completion, Handle* handle);
void* gethostbyname(const char* name);
Handle WSAAsyncGetHostByName(Handle window, u32 message, const char* name, char* buf, i32 buf_len);
void* gethostbyaddr(const char* addr, i32 len, i32 kind);
Handle WSAAsyncGetHostByAddr(Handle window, u32 message, const char* addr, i32 len, i32 kind, char* buf, i32 buf_len);
i32 getnameinfo(const u8* sa, i32 sa_len, char* host, u32 host_len, char* serv, u32 serv_len, i32 flags);
i32 GetNameInfoW(const u8* sa, i32 sa_len, wchar_t* host, u32 host_len, wchar_t* serv, u32 serv_len, i32 flags);
Handle WinHttpConnect(Handle session, const wchar_t* server, u16 port, u32 reserved);
// Called with access type WINHTTP_ACCESS_TYPE_NO_PROXY and no proxy, as today.
Handle WinHttpOpen(const wchar_t* agent, u32 access, const wchar_t* proxy, const wchar_t* bypass, u32 flags);
i32 WinHttpSetOption(Handle handle, u32 option, const void* buffer, u32 len);

}  // namespace larp::hle::net::host_side
