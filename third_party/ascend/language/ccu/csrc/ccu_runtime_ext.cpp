// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// Zero-header-dependency C++17 Python C-Extension for Ascend A5 (950PR / 950DT)
// IO-Die CCU (Communication Computing Unit) programming over UBC_CTP channels.
//
// Dynamically resolves Hccl*, HcommCcu*, and Ccu* symbols from libhcomm.so at
// runtime so it builds and runs cleanly across CANN 9.1.x and CANN 9.2.x
// without requiring private HCCL headers or symmetric-memory runtimes.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kCommEngineCcu = 5;
constexpr int32_t kCommProtocolUbcCtp = 4;
constexpr int32_t kCommProtocolMaxKnown = 16;
constexpr uint32_t kHcclChannelVersion = 1;
constexpr uint32_t kHcclChannelMagicWord = 0x0F0F0F0FU;

// Explicit HCOMM ABI layout constants for CANN 9.1.x / 9.2.x P2P link & channel
// descriptors. When built with -DTA_CCU_HCOMM_ABI_HEADER=<path>, static_asserts
// below verify exact sizeof/offsetof against the corresponding CANN header.
struct HcommCcuAbiLayout {
  static constexpr size_t kRawLinkBytes = 464;
  static constexpr size_t kRawLinkLocalP2pOffset = 16;
  static constexpr size_t kRawLinkRemoteP2pOffset = 176;
  static constexpr size_t kP2pLinkInfoBytes = 160;
  static constexpr size_t kRawLinkProtocolOffset = 336;
  static constexpr size_t kChannelDescBytes = 496;
  static constexpr size_t kChannelDescVersionOffset = 0;
  static constexpr size_t kChannelDescMagicOffset = 4;
  static constexpr size_t kChannelDescSizeOffset = 8;
  static constexpr size_t kChannelDescPeerOffset = 16;
  static constexpr size_t kChannelDescProtocolOffset = 20;
  static constexpr size_t kChannelDescLocalP2pOffset = 24;
  static constexpr size_t kChannelDescRemoteP2pOffset = 184;
  static constexpr size_t kChannelDescNotifyNumOffset = 344;
};

static_assert(HcommCcuAbiLayout::kRawLinkLocalP2pOffset +
                      HcommCcuAbiLayout::kP2pLinkInfoBytes ==
                  HcommCcuAbiLayout::kRawLinkRemoteP2pOffset,
              "P2pLinkInfo slices in raw link must be contiguous");
static_assert(HcommCcuAbiLayout::kRawLinkRemoteP2pOffset +
                      HcommCcuAbiLayout::kP2pLinkInfoBytes ==
                  HcommCcuAbiLayout::kRawLinkProtocolOffset,
              "Protocol field must immediately follow remote P2pLinkInfo");
static_assert(HcommCcuAbiLayout::kChannelDescLocalP2pOffset +
                      HcommCcuAbiLayout::kP2pLinkInfoBytes ==
                  HcommCcuAbiLayout::kChannelDescRemoteP2pOffset,
              "ChannelDesc P2pLinkInfo slices must be contiguous");
static_assert(HcommCcuAbiLayout::kChannelDescRemoteP2pOffset +
                      HcommCcuAbiLayout::kP2pLinkInfoBytes ==
                  HcommCcuAbiLayout::kChannelDescNotifyNumOffset,
              "ChannelDesc notify_num must follow remote P2pLinkInfo");

#if defined(TA_CCU_HCOMM_ABI_HEADER)
#include <cstddef>
#include TA_CCU_HCOMM_ABI_HEADER
static_assert(sizeof(CommLink) == HcommCcuAbiLayout::kRawLinkBytes,
              "CommLink size mismatch");
static_assert(offsetof(CommLink, srcEndpointDesc) ==
                  HcommCcuAbiLayout::kRawLinkLocalP2pOffset,
              "CommLink::srcEndpointDesc offset mismatch");
static_assert(offsetof(CommLink, dstEndpointDesc) ==
                  HcommCcuAbiLayout::kRawLinkRemoteP2pOffset,
              "CommLink::dstEndpointDesc offset mismatch");
static_assert(offsetof(CommLink, linkAttr.linkProtocol) ==
                  HcommCcuAbiLayout::kRawLinkProtocolOffset,
              "CommLink::linkAttr.linkProtocol offset mismatch");
static_assert(sizeof(HcclChannelDesc) == HcommCcuAbiLayout::kChannelDescBytes,
              "HcclChannelDesc size mismatch");
static_assert(offsetof(HcclChannelDesc, remoteRank) ==
                  HcommCcuAbiLayout::kChannelDescPeerOffset,
              "HcclChannelDesc::remoteRank offset mismatch");
static_assert(offsetof(HcclChannelDesc, channelProtocol) ==
                  HcommCcuAbiLayout::kChannelDescProtocolOffset,
              "HcclChannelDesc::channelProtocol offset mismatch");
static_assert(offsetof(HcclChannelDesc, localEndpoint) ==
                  HcommCcuAbiLayout::kChannelDescLocalP2pOffset,
              "HcclChannelDesc::localEndpoint offset mismatch");
static_assert(offsetof(HcclChannelDesc, remoteEndpoint) ==
                  HcommCcuAbiLayout::kChannelDescRemoteP2pOffset,
              "HcclChannelDesc::remoteEndpoint offset mismatch");
static_assert(offsetof(HcclChannelDesc, notifyNum) ==
                  HcommCcuAbiLayout::kChannelDescNotifyNumOffset,
              "HcclChannelDesc::notifyNum offset mismatch");
#endif

constexpr size_t kRawLinkBytes = HcommCcuAbiLayout::kRawLinkBytes;
constexpr size_t kChannelDescBytes = HcommCcuAbiLayout::kChannelDescBytes;

struct HcommCcuApi {
  bool loaded = false;

  int (*HcclCommQueryCcuIns)(void *, uint64_t *, uint32_t *) = nullptr;
  int (*HcclRankGraphGetLinks)(void *, uint32_t, uint32_t, uint32_t, void **,
                               uint32_t *) = nullptr;
  int (*HcclThreadAcquireWithStream)(void *, int, void *, uint32_t,
                                     uint64_t *) = nullptr;
  int (*HcclChannelAcquire)(void *, int, const void *, uint32_t,
                            uint64_t *) = nullptr;

  int (*HcommCcuGetMemToken)(uint64_t, uint64_t, uint64_t *) = nullptr;
  int (*HcommCcuKernelRegisterStart)(uint64_t) = nullptr;
  int (*HcommCcuKernelRegister)(uint64_t, uint32_t, const char *, int (*)(void),
                                const void *, uint32_t, uint64_t *) = nullptr;
  int (*HcommCcuKernelRegisterEnd)(uint64_t) = nullptr;
  int (*HcommCcuKernelLaunch)(uint64_t, uint64_t, const void *,
                              uint32_t) = nullptr;

  int (*CcuVariableAlloc)(uint64_t *) = nullptr;
  int (*CcuBlockVariableAlloc)(uint64_t *, uint32_t) = nullptr;
  int (*CcuVariableAssignImm)(uint64_t, uint64_t) = nullptr;
  int (*CcuVariableAssignVar)(uint64_t, uint64_t) = nullptr;
  int (*CcuVariableAddVarToVar)(uint64_t, uint64_t, uint64_t) = nullptr;
  int (*CcuEventAlloc)(uint64_t *) = nullptr;
  int (*CcuLocalAddrAlloc)(uint64_t *, uint64_t *, uint64_t *) = nullptr;
  int (*CcuRemoteAddrAlloc)(uint64_t *, uint64_t *, uint64_t *) = nullptr;
  int (*CcuLoadArg)(uint64_t, uint32_t) = nullptr;
  int (*CcuLoadVarFromVarAddr)(uint64_t, uint64_t, uint32_t) = nullptr;
  int (*CcuStoreVarToVarAddr)(uint64_t, uint64_t, uint32_t) = nullptr;
  int (*CcuAddressAssignVar)(uint64_t, uint64_t) = nullptr;
  int (*CcuEventWait)(uint64_t, uint16_t) = nullptr;
  int (*CcuNotifyRecord)(uint64_t, uint32_t, uint16_t) = nullptr;
  int (*CcuNotifyWait)(uint64_t, uint32_t, uint16_t) = nullptr;
  int (*CcuWriteMemToMem)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                          uint16_t) = nullptr;
  int (*CcuWriteMemToMemReduce)(uint64_t, uint64_t, uint64_t, uint64_t, int,
                                int, uint64_t, uint16_t) = nullptr;
  int (*CcuIfBegin)(uint64_t, uint64_t, int, const char *) = nullptr;
  int (*CcuIfEnd)(const char *) = nullptr;
  int (*CcuDoWhileBegin)(const char *) = nullptr;
  int (*CcuDoWhileEnd)(uint64_t, uint64_t, int, const char *) = nullptr;
  int (*aclrtRecordEvent)(void *, void *) = nullptr;
};

static HcommCcuApi g_api;

struct TokenKey {
  uint64_t ptr;
  uint64_t nbytes;
  bool operator==(const TokenKey &o) const noexcept {
    return ptr == o.ptr && nbytes == o.nbytes;
  }
};

struct TokenKeyHash {
  size_t operator()(const TokenKey &k) const noexcept {
    return std::hash<uint64_t>{}(k.ptr) ^
           (std::hash<uint64_t>{}(k.nbytes) << 1);
  }
};

static std::unordered_map<TokenKey, uint64_t, TokenKeyHash> g_token_cache;

static bool resolve_api(bool set_py_err) {
  if (g_api.loaded) {
    return true;
  }
  void *h_acl = dlopen("libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
  if (h_acl) {
    g_api.aclrtRecordEvent = reinterpret_cast<int (*)(void *, void *)>(
        dlsym(h_acl, "aclrtRecordEvent"));
  }
  if (!g_api.aclrtRecordEvent) {
    g_api.aclrtRecordEvent = reinterpret_cast<int (*)(void *, void *)>(
        dlsym(RTLD_DEFAULT, "aclrtRecordEvent"));
  }
  void *h = dlopen("libhcomm.so", RTLD_LAZY | RTLD_GLOBAL);
  if (!h) {
    if (set_py_err) {
      PyErr_Format(PyExc_RuntimeError, "Failed to dlopen libhcomm.so: %s",
                   dlerror());
    }
    return false;
  }
  auto sym = [&](const char *name, auto &dst) -> bool {
    void *p = dlsym(h, name);
    if (!p) {
      p = dlsym(RTLD_DEFAULT, name);
    }
    if (!p) {
      if (set_py_err) {
        PyErr_Format(PyExc_RuntimeError,
                     "Missing CCU symbol in libhcomm.so: %s", name);
      }
      return false;
    }
    dst = reinterpret_cast<std::decay_t<decltype(dst)>>(p);
    return true;
  };

  if (!sym("HcclCommQueryCcuIns", g_api.HcclCommQueryCcuIns) ||
      !sym("HcclRankGraphGetLinks", g_api.HcclRankGraphGetLinks) ||
      !sym("HcclThreadAcquireWithStream", g_api.HcclThreadAcquireWithStream) ||
      !sym("HcclChannelAcquire", g_api.HcclChannelAcquire) ||
      !sym("HcommCcuGetMemToken", g_api.HcommCcuGetMemToken) ||
      !sym("HcommCcuKernelRegisterStart", g_api.HcommCcuKernelRegisterStart) ||
      !sym("HcommCcuKernelRegister", g_api.HcommCcuKernelRegister) ||
      !sym("HcommCcuKernelRegisterEnd", g_api.HcommCcuKernelRegisterEnd) ||
      !sym("HcommCcuKernelLaunch", g_api.HcommCcuKernelLaunch) ||
      !sym("CcuVariableAlloc", g_api.CcuVariableAlloc) ||
      !sym("CcuBlockVariableAlloc", g_api.CcuBlockVariableAlloc) ||
      !sym("CcuVariableAssignImm", g_api.CcuVariableAssignImm) ||
      !sym("CcuVariableAssignVar", g_api.CcuVariableAssignVar) ||
      !sym("CcuVariableAddVarToVar", g_api.CcuVariableAddVarToVar) ||
      !sym("CcuEventAlloc", g_api.CcuEventAlloc) ||
      !sym("CcuLocalAddrAlloc", g_api.CcuLocalAddrAlloc) ||
      !sym("CcuRemoteAddrAlloc", g_api.CcuRemoteAddrAlloc) ||
      !sym("CcuLoadArg", g_api.CcuLoadArg) ||
      !sym("CcuLoadVarFromVarAddr", g_api.CcuLoadVarFromVarAddr) ||
      !sym("CcuStoreVarToVarAddr", g_api.CcuStoreVarToVarAddr) ||
      !sym("CcuAddressAssignVar", g_api.CcuAddressAssignVar) ||
      !sym("CcuEventWait", g_api.CcuEventWait) ||
      !sym("CcuNotifyRecord", g_api.CcuNotifyRecord) ||
      !sym("CcuNotifyWait", g_api.CcuNotifyWait) ||
      !sym("CcuWriteMemToMem", g_api.CcuWriteMemToMem) ||
      !sym("CcuWriteMemToMemReduce", g_api.CcuWriteMemToMemReduce) ||
      !sym("CcuIfBegin", g_api.CcuIfBegin) ||
      !sym("CcuIfEnd", g_api.CcuIfEnd) ||
      !sym("CcuDoWhileBegin", g_api.CcuDoWhileBegin) ||
      !sym("CcuDoWhileEnd", g_api.CcuDoWhileEnd)) {
    return false;
  }
  g_api.loaded = true;
  return true;
}

static bool ensure_api() { return resolve_api(true); }

static PyObject *py_has_hcomm_symbols(PyObject *, PyObject *) {
  if (resolve_api(false)) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

static PyObject *py_has_record_event(PyObject *, PyObject *) {
  resolve_api(false);
  if (g_api.aclrtRecordEvent != nullptr) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

static PyObject *py_abi_layout_info(PyObject *, PyObject *) {
  return Py_BuildValue(
      "{s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:i}", "raw_link_bytes",
      static_cast<Py_ssize_t>(HcommCcuAbiLayout::kRawLinkBytes),
      "raw_link_local_p2p_offset",
      static_cast<Py_ssize_t>(HcommCcuAbiLayout::kRawLinkLocalP2pOffset),
      "raw_link_remote_p2p_offset",
      static_cast<Py_ssize_t>(HcommCcuAbiLayout::kRawLinkRemoteP2pOffset),
      "p2p_link_info_bytes",
      static_cast<Py_ssize_t>(HcommCcuAbiLayout::kP2pLinkInfoBytes),
      "raw_link_protocol_offset",
      static_cast<Py_ssize_t>(HcommCcuAbiLayout::kRawLinkProtocolOffset),
      "channel_desc_bytes",
      static_cast<Py_ssize_t>(HcommCcuAbiLayout::kChannelDescBytes),
      "channel_desc_notify_num_offset",
      static_cast<Py_ssize_t>(HcommCcuAbiLayout::kChannelDescNotifyNumOffset),
      "ubc_ctp_protocol", static_cast<int>(kCommProtocolUbcCtp));
}

static bool chk_rc(int rc, const char *op) {
  if (rc != 0) {
    PyErr_Format(PyExc_RuntimeError, "%s failed with rc=%d", op, rc);
    return false;
  }
  return true;
}

static void build_channel_desc(uint8_t *out, uint32_t peer,
                               const uint8_t *raw_link, uint32_t notify_num) {
  std::memset(out, 0xFF, kChannelDescBytes);
  const uint32_t size_u32 = static_cast<uint32_t>(kChannelDescBytes);
  const uint32_t zero_u32 = 0;
  const uint64_t zero_u64 = 0;
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescVersionOffset,
              &kHcclChannelVersion, 4);
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescMagicOffset,
              &kHcclChannelMagicWord, 4);
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescSizeOffset, &size_u32, 4);
  std::memcpy(out + 12, &zero_u32, 4);
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescPeerOffset, &peer, 4);
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescProtocolOffset,
              raw_link + HcommCcuAbiLayout::kRawLinkProtocolOffset, 4);
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescLocalP2pOffset,
              raw_link + HcommCcuAbiLayout::kRawLinkLocalP2pOffset,
              HcommCcuAbiLayout::kP2pLinkInfoBytes);
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescRemoteP2pOffset,
              raw_link + HcommCcuAbiLayout::kRawLinkRemoteP2pOffset,
              HcommCcuAbiLayout::kP2pLinkInfoBytes);
  std::memcpy(out + HcommCcuAbiLayout::kChannelDescNotifyNumOffset, &notify_num,
              4);
  std::memcpy(out + 352, &zero_u64, 8);
  std::memcpy(out + 360, &zero_u32, 4);
}

static PyObject *py_query_ccu_ins(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long comm_u = 0;
  if (!PyArg_ParseTuple(args, "K", &comm_u))
    return nullptr;
  uint64_t ins[16] = {0};
  uint32_t num = 16;
  int rc =
      g_api.HcclCommQueryCcuIns(reinterpret_cast<void *>(comm_u), ins, &num);
  if (rc != 0 || num < 1) {
    return PyErr_Format(
        PyExc_RuntimeError,
        "HcclCommQueryCcuIns failed (rc=%d, num=%u). Ensure ProcessGroupHCCL "
        "uses hccl_op_expansion_mode=6 on Ascend A5.",
        rc, num);
  }
  return PyLong_FromUnsignedLongLong(ins[0]);
}

static PyObject *py_acquire_thread(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long comm_u = 0, stream_u = 0;
  unsigned int slot_num = 8;
  if (!PyArg_ParseTuple(args, "KK|I", &comm_u, &stream_u, &slot_num))
    return nullptr;
  uint64_t th = 0;
  int rc = g_api.HcclThreadAcquireWithStream(
      reinterpret_cast<void *>(comm_u), kCommEngineCcu,
      reinterpret_cast<void *>(stream_u), slot_num, &th);
  if (!chk_rc(rc, "HcclThreadAcquireWithStream"))
    return nullptr;
  return PyLong_FromUnsignedLongLong(th);
}

static PyObject *py_count_ubc_links(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long comm_u = 0;
  unsigned int my_rank = 0, peer = 0;
  if (!PyArg_ParseTuple(args, "KII", &comm_u, &my_rank, &peer))
    return nullptr;
  void *links_ptr = nullptr;
  uint32_t link_num = 0;
  int rc = g_api.HcclRankGraphGetLinks(reinterpret_cast<void *>(comm_u), 0,
                                       my_rank, peer, &links_ptr, &link_num);
  if (rc != 0 || !links_ptr)
    return Py_BuildValue("(II)", 0u, 0u);
  uint32_t ubc_cnt = 0;
  const auto *base = static_cast<const uint8_t *>(links_ptr);
  for (uint32_t li = 0; li < link_num; ++li) {
    const uint8_t *raw = base + static_cast<size_t>(li) * kRawLinkBytes;
    int32_t proto = 0;
    std::memcpy(&proto, raw + 336, 4);
    if (proto == kCommProtocolUbcCtp)
      ++ubc_cnt;
  }
  return Py_BuildValue("(II)", link_num, ubc_cnt);
}

static PyObject *py_acquire_ubc_channels(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long comm_u = 0;
  unsigned int my_rank = 0;
  PyObject *peers_seq = nullptr;
  unsigned int notify_num = 8;
  unsigned int link_offset = 0;
  if (!PyArg_ParseTuple(args, "KIO|II", &comm_u, &my_rank, &peers_seq,
                        &notify_num, &link_offset))
    return nullptr;

  PyObject *fast = PySequence_Fast(peers_seq, "peers must be a sequence");
  if (!fast)
    return nullptr;
  const Py_ssize_t n_peers = PySequence_Fast_GET_SIZE(fast);
  if (n_peers <= 0) {
    Py_DECREF(fast);
    return PyList_New(0);
  }

  std::vector<uint8_t> descs(static_cast<size_t>(n_peers) * kChannelDescBytes);
  std::unordered_map<uint32_t, size_t> peer_occurrence;
  for (Py_ssize_t i = 0; i < n_peers; ++i) {
    PyObject *item = PySequence_Fast_GET_ITEM(fast, i);
    uint32_t peer = static_cast<uint32_t>(PyLong_AsUnsignedLong(item));
    if (PyErr_Occurred()) {
      Py_DECREF(fast);
      return nullptr;
    }
    void *links_ptr = nullptr;
    uint32_t link_num = 0;
    int rc = g_api.HcclRankGraphGetLinks(reinterpret_cast<void *>(comm_u), 0,
                                         my_rank, peer, &links_ptr, &link_num);
    if (rc != 0 || !links_ptr || link_num == 0) {
      Py_DECREF(fast);
      return PyErr_Format(
          PyExc_RuntimeError,
          "HcclRankGraphGetLinks(rank=%u -> peer=%u) failed rc=%d", my_rank,
          peer, rc);
    }
    std::vector<const uint8_t *> ubc_links;
    const auto *base = static_cast<const uint8_t *>(links_ptr);
    for (uint32_t li = 0; li < link_num; ++li) {
      const uint8_t *raw = base + static_cast<size_t>(li) * kRawLinkBytes;
      int32_t proto = 0;
      std::memcpy(&proto, raw + HcommCcuAbiLayout::kRawLinkProtocolOffset, 4);
      if (proto < 0 || proto > kCommProtocolMaxKnown) {
        Py_DECREF(fast);
        return PyErr_Format(
            PyExc_RuntimeError,
            "Unexpected HCOMM link protocol=%d at offset %zu (rank %u -> peer "
            "%u); libhcomm.so struct ABI layout may differ from CANN 9.1/9.2",
            static_cast<int>(proto), HcommCcuAbiLayout::kRawLinkProtocolOffset,
            my_rank, peer);
      }
      if (proto == kCommProtocolUbcCtp) {
        ubc_links.push_back(raw);
      }
    }
    if (ubc_links.empty()) {
      Py_DECREF(fast);
      return PyErr_Format(PyExc_RuntimeError,
                          "No UBC_CTP (proto=4) direct Unified Bus link "
                          "between rank %u and peer %u",
                          my_rank, peer);
    }
    const size_t occ = peer_occurrence[peer]++;
    const uint8_t *chosen_ubc =
        ubc_links[(occ + static_cast<size_t>(link_offset)) % ubc_links.size()];
    build_channel_desc(descs.data() +
                           static_cast<size_t>(i) * kChannelDescBytes,
                       peer, chosen_ubc, notify_num);
  }
  Py_DECREF(fast);

  std::vector<uint64_t> chs(static_cast<size_t>(n_peers), 0);
  int rc = g_api.HcclChannelAcquire(reinterpret_cast<void *>(comm_u),
                                    kCommEngineCcu, descs.data(),
                                    static_cast<uint32_t>(n_peers), chs.data());
  if (!chk_rc(rc, "HcclChannelAcquire"))
    return nullptr;

  PyObject *out = PyList_New(n_peers);
  for (Py_ssize_t i = 0; i < n_peers; ++i) {
    PyList_SET_ITEM(out, i,
                    PyLong_FromUnsignedLongLong(chs[static_cast<size_t>(i)]));
  }
  return out;
}

static PyObject *py_get_mem_token(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long ptr = 0, nbytes = 0;
  int use_cache = 1;
  if (!PyArg_ParseTuple(args, "KK|p", &ptr, &nbytes, &use_cache))
    return nullptr;
  TokenKey key{ptr, nbytes};
  if (use_cache) {
    auto it = g_token_cache.find(key);
    if (it != g_token_cache.end()) {
      return PyLong_FromUnsignedLongLong(it->second);
    }
  }
  uint64_t tok = 0;
  int rc = g_api.HcommCcuGetMemToken(ptr, nbytes, &tok);
  if (!chk_rc(rc, "HcommCcuGetMemToken"))
    return nullptr;
  if (use_cache) {
    g_token_cache[key] = tok;
  }
  return PyLong_FromUnsignedLongLong(tok);
}

static PyObject *py_clear_token_cache(PyObject *, PyObject *) {
  g_token_cache.clear();
  Py_RETURN_NONE;
}

static thread_local PyObject *g_active_builder_cb = nullptr;

static int ccu_register_trampoline() {
  if (!g_active_builder_cb)
    return -1;
  PyObject *res = PyObject_CallNoArgs(g_active_builder_cb);
  if (!res) {
    return -1;
  }
  long rc = 0;
  if (res != Py_None) {
    rc = PyLong_AsLong(res);
    if (PyErr_Occurred()) {
      Py_DECREF(res);
      return -1;
    }
  }
  Py_DECREF(res);
  return static_cast<int>(rc);
}

static PyObject *py_register_program(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long ins_handle = 0;
  unsigned int die_id = 1;
  const char *name = nullptr;
  PyObject *cb = nullptr;
  if (!PyArg_ParseTuple(args, "KIsO", &ins_handle, &die_id, &name, &cb))
    return nullptr;
  if (!PyCallable_Check(cb)) {
    PyErr_SetString(PyExc_TypeError, "builder callback must be callable");
    return nullptr;
  }
  if (!chk_rc(g_api.HcommCcuKernelRegisterStart(ins_handle),
              "HcommCcuKernelRegisterStart")) {
    return nullptr;
  }
  g_active_builder_cb = cb;
  uint64_t kh = 0;
  int rc_reg = g_api.HcommCcuKernelRegister(
      ins_handle, die_id, name, &ccu_register_trampoline, nullptr, 0, &kh);
  g_active_builder_cb = nullptr;
  int rc_end = g_api.HcommCcuKernelRegisterEnd(ins_handle);
  if (PyErr_Occurred()) {
    return nullptr;
  }
  if (rc_reg != 0 || rc_end != 0) {
    return PyErr_Format(PyExc_RuntimeError,
                        "HcommCcuKernelRegister(%s) failed reg=%d end=%d", name,
                        rc_reg, rc_end);
  }
  return PyLong_FromUnsignedLongLong(kh);
}

static PyObject *py_launch(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long th = 0, kh = 0, ev_u = 0, stream_u = 0;
  PyObject *seq = nullptr;
  if (!PyArg_ParseTuple(args, "KKO|KK", &th, &kh, &seq, &ev_u, &stream_u))
    return nullptr;

  PyObject *fast = PySequence_Fast(seq, "args must be a sequence of uint64");
  if (!fast)
    return nullptr;
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  uint64_t stack_buf[64];
  std::vector<uint64_t> heap_buf;
  uint64_t *buf = stack_buf;
  if (n > 64) {
    heap_buf.resize(static_cast<size_t>(n));
    buf = heap_buf.data();
  }
  for (Py_ssize_t i = 0; i < n; ++i) {
    buf[i] = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(fast, i));
    if (PyErr_Occurred()) {
      Py_DECREF(fast);
      return nullptr;
    }
  }
  Py_DECREF(fast);

  int rc = g_api.HcommCcuKernelLaunch(th, kh, buf, static_cast<uint32_t>(n));
  if (!chk_rc(rc, "HcommCcuKernelLaunch"))
    return nullptr;
  if (ev_u != 0 && stream_u != 0 && g_api.aclrtRecordEvent != nullptr) {
    int rc_ev = g_api.aclrtRecordEvent(reinterpret_cast<void *>(ev_u),
                                       reinterpret_cast<void *>(stream_u));
    if (!chk_rc(rc_ev, "aclrtRecordEvent")) {
      PyObject *etype = nullptr, *eval = nullptr, *etb = nullptr;
      PyErr_Fetch(&etype, &eval, &etb);
      PyErr_NormalizeException(&etype, &eval, &etb);
      if (eval != nullptr &&
          PyObject_SetAttrString(eval, "_ccu_launched", Py_True) < 0) {
        PyErr_Clear();
      }
      PyErr_Restore(etype, eval, etb);
      return nullptr;
    }
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

// --- Low-level CCU Instruction Builders ---

static PyObject *py_var_alloc(PyObject *, PyObject *) {
  if (!ensure_api())
    return nullptr;
  uint64_t v = 0;
  if (!chk_rc(g_api.CcuVariableAlloc(&v), "CcuVariableAlloc"))
    return nullptr;
  return PyLong_FromUnsignedLongLong(v);
}

static PyObject *py_block_var_alloc(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned int count = 0;
  if (!PyArg_ParseTuple(args, "I", &count))
    return nullptr;
  std::vector<uint64_t> blk(count, 0);
  if (!chk_rc(g_api.CcuBlockVariableAlloc(blk.data(), count),
              "CcuBlockVariableAlloc"))
    return nullptr;
  PyObject *out = PyTuple_New(count);
  for (unsigned int i = 0; i < count; ++i) {
    PyTuple_SET_ITEM(out, i, PyLong_FromUnsignedLongLong(blk[i]));
  }
  return out;
}

static PyObject *py_event_alloc(PyObject *, PyObject *) {
  if (!ensure_api())
    return nullptr;
  uint64_t ev = 0;
  if (!chk_rc(g_api.CcuEventAlloc(&ev), "CcuEventAlloc"))
    return nullptr;
  return PyLong_FromUnsignedLongLong(ev);
}

static PyObject *py_local_addr_alloc(PyObject *, PyObject *) {
  if (!ensure_api())
    return nullptr;
  uint64_t h = 0, a = 0, t = 0;
  if (!chk_rc(g_api.CcuLocalAddrAlloc(&h, &a, &t), "CcuLocalAddrAlloc"))
    return nullptr;
  return Py_BuildValue("(KKK)", h, a, t);
}

static PyObject *py_remote_addr_alloc(PyObject *, PyObject *) {
  if (!ensure_api())
    return nullptr;
  uint64_t h = 0, a = 0, t = 0;
  if (!chk_rc(g_api.CcuRemoteAddrAlloc(&h, &a, &t), "CcuRemoteAddrAlloc"))
    return nullptr;
  return Py_BuildValue("(KKK)", h, a, t);
}

static PyObject *py_var_assign_imm(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long v = 0, imm = 0;
  if (!PyArg_ParseTuple(args, "KK", &v, &imm))
    return nullptr;
  if (!chk_rc(g_api.CcuVariableAssignImm(v, imm), "CcuVariableAssignImm"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_var_assign_var(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long dst = 0, src = 0;
  if (!PyArg_ParseTuple(args, "KK", &dst, &src))
    return nullptr;
  if (!chk_rc(g_api.CcuVariableAssignVar(dst, src), "CcuVariableAssignVar"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_var_add(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long dst = 0, a = 0, b = 0;
  if (!PyArg_ParseTuple(args, "KKK", &dst, &a, &b))
    return nullptr;
  if (!chk_rc(g_api.CcuVariableAddVarToVar(dst, a, b),
              "CcuVariableAddVarToVar"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_load_arg(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long v = 0;
  unsigned int idx = 0;
  if (!PyArg_ParseTuple(args, "KI", &v, &idx))
    return nullptr;
  if (!chk_rc(g_api.CcuLoadArg(v, idx), "CcuLoadArg"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_load_gm(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long addr_var = 0, dst_var = 0;
  unsigned int count = 1;
  if (!PyArg_ParseTuple(args, "KK|I", &addr_var, &dst_var, &count))
    return nullptr;
  if (!chk_rc(g_api.CcuLoadVarFromVarAddr(addr_var, dst_var, count),
              "CcuLoadVarFromVarAddr"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_store_gm(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long addr_var = 0, src_var = 0;
  unsigned int count = 1;
  if (!PyArg_ParseTuple(args, "KK|I", &addr_var, &src_var, &count))
    return nullptr;
  if (!chk_rc(g_api.CcuStoreVarToVarAddr(addr_var, src_var, count),
              "CcuStoreVarToVarAddr"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_addr_assign_var(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long addr_slot = 0, v = 0;
  if (!PyArg_ParseTuple(args, "KK", &addr_slot, &v))
    return nullptr;
  if (!chk_rc(g_api.CcuAddressAssignVar(addr_slot, v), "CcuAddressAssignVar"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_event_wait(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long ev = 0;
  unsigned int mask = 0;
  if (!PyArg_ParseTuple(args, "KI", &ev, &mask))
    return nullptr;
  if (!chk_rc(g_api.CcuEventWait(ev, static_cast<uint16_t>(mask)),
              "CcuEventWait"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_notify_record(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long ch = 0;
  unsigned int slot = 0, val = 1;
  if (!PyArg_ParseTuple(args, "KI|I", &ch, &slot, &val))
    return nullptr;
  if (!chk_rc(g_api.CcuNotifyRecord(ch, slot, static_cast<uint16_t>(val)),
              "CcuNotifyRecord"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_notify_wait(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long ch = 0;
  unsigned int slot = 0, val = 1;
  if (!PyArg_ParseTuple(args, "KI|I", &ch, &slot, &val))
    return nullptr;
  if (!chk_rc(g_api.CcuNotifyWait(ch, slot, static_cast<uint16_t>(val)),
              "CcuNotifyWait"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_write_mem(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long ch = 0, ra = 0, la = 0, nbytes_var = 0, ev = 0;
  unsigned int bit = 1;
  if (!PyArg_ParseTuple(args, "KKKKKI", &ch, &ra, &la, &nbytes_var, &ev, &bit))
    return nullptr;
  if (!chk_rc(g_api.CcuWriteMemToMem(ch, ra, la, nbytes_var, ev,
                                     static_cast<uint16_t>(bit)),
              "CcuWriteMemToMem"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_write_reduce(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long ch = 0, ra = 0, la = 0, nbytes_var = 0, ev = 0;
  int dtype = 0, op = 0;
  unsigned int bit = 1;
  if (!PyArg_ParseTuple(args, "KKKKiiKI", &ch, &ra, &la, &nbytes_var, &dtype,
                        &op, &ev, &bit))
    return nullptr;
  if (!chk_rc(g_api.CcuWriteMemToMemReduce(ch, ra, la, nbytes_var, dtype, op,
                                           ev, static_cast<uint16_t>(bit)),
              "CcuWriteMemToMemReduce"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_if_begin(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long v = 0, imm = 0;
  int cond = 0;
  const char *lbl = nullptr;
  if (!PyArg_ParseTuple(args, "KKis", &v, &imm, &cond, &lbl))
    return nullptr;
  if (!chk_rc(g_api.CcuIfBegin(v, imm, cond, lbl), "CcuIfBegin"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_if_end(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  const char *lbl = nullptr;
  if (!PyArg_ParseTuple(args, "s", &lbl))
    return nullptr;
  if (!chk_rc(g_api.CcuIfEnd(lbl), "CcuIfEnd"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_dowhile_begin(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  const char *lbl = nullptr;
  if (!PyArg_ParseTuple(args, "s", &lbl))
    return nullptr;
  if (!chk_rc(g_api.CcuDoWhileBegin(lbl), "CcuDoWhileBegin"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyObject *py_dowhile_end(PyObject *, PyObject *args) {
  if (!ensure_api())
    return nullptr;
  unsigned long long v = 0, imm = 0;
  int cond = 0;
  const char *lbl = nullptr;
  if (!PyArg_ParseTuple(args, "KKis", &v, &imm, &cond, &lbl))
    return nullptr;
  if (!chk_rc(g_api.CcuDoWhileEnd(v, imm, cond, lbl), "CcuDoWhileEnd"))
    return nullptr;
  Py_RETURN_NONE;
}

static PyMethodDef kMethods[] = {
    {"has_hcomm_symbols", py_has_hcomm_symbols, METH_NOARGS,
     "Return True if libhcomm.so provides Ascend A5 IO-Die CCU symbols."},
    {"has_record_event", py_has_record_event, METH_NOARGS,
     "Return True if aclrtRecordEvent was resolved for atomic launch "
     "recording."},
    {"abi_layout_info", py_abi_layout_info, METH_NOARGS,
     "Return HCOMM struct ABI offsets and sizes expected by this build."},
    {"query_ccu_ins", py_query_ccu_ins, METH_VARARGS,
     "Query IO-Die CCU instance handle from HcclComm."},
    {"acquire_thread", py_acquire_thread, METH_VARARGS,
     "Bind CCU hardware thread to an NPU stream."},
    {"count_ubc_links", py_count_ubc_links, METH_VARARGS,
     "Return (total_links, ubc_ctp_links) between (my_rank, peer)."},
    {"acquire_ubc_channels", py_acquire_ubc_channels, METH_VARARGS,
     "Acquire UBC_CTP CCU channels for peer ranks."},
    {"get_mem_token", py_get_mem_token, METH_VARARGS,
     "Get (and cache) HcommCcuGetMemToken for a device buffer."},
    {"clear_token_cache", py_clear_token_cache, METH_NOARGS,
     "Clear cached HcommCcuGetMemToken entries."},
    {"register_program", py_register_program, METH_VARARGS,
     "Compile and register an IO-Die CCU kernel program."},
    {"launch", py_launch, METH_VARARGS,
     "Launch a registered CCU kernel with uint64 arguments."},
    {"var_alloc", py_var_alloc, METH_NOARGS, ""},
    {"block_var_alloc", py_block_var_alloc, METH_VARARGS, ""},
    {"event_alloc", py_event_alloc, METH_NOARGS, ""},
    {"local_addr_alloc", py_local_addr_alloc, METH_NOARGS, ""},
    {"remote_addr_alloc", py_remote_addr_alloc, METH_NOARGS, ""},
    {"var_assign_imm", py_var_assign_imm, METH_VARARGS, ""},
    {"var_assign_var", py_var_assign_var, METH_VARARGS, ""},
    {"var_add", py_var_add, METH_VARARGS, ""},
    {"load_arg", py_load_arg, METH_VARARGS, ""},
    {"load_gm", py_load_gm, METH_VARARGS, ""},
    {"store_gm", py_store_gm, METH_VARARGS, ""},
    {"addr_assign_var", py_addr_assign_var, METH_VARARGS, ""},
    {"event_wait", py_event_wait, METH_VARARGS, ""},
    {"notify_record", py_notify_record, METH_VARARGS, ""},
    {"notify_wait", py_notify_wait, METH_VARARGS, ""},
    {"write_mem", py_write_mem, METH_VARARGS, ""},
    {"write_reduce", py_write_reduce, METH_VARARGS, ""},
    {"if_begin", py_if_begin, METH_VARARGS, ""},
    {"if_end", py_if_end, METH_VARARGS, ""},
    {"dowhile_begin", py_dowhile_begin, METH_VARARGS, ""},
    {"dowhile_end", py_dowhile_end, METH_VARARGS, ""},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_C_ascend_ccu",
    "Ascend A5 IO-Die CCU runtime extension (zero UB_MEM/aclshmem dependency).",
    -1,
    kMethods,
};

} // namespace

PyMODINIT_FUNC PyInit__C_ascend_ccu(void) { return PyModule_Create(&kModule); }
