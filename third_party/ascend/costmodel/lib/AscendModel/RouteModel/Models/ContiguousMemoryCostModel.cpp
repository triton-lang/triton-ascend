//===- ContiguousMemoryCostModel.cpp - Unified contiguous load/store model ===//
#include "AscendModel/RouteModel/Models/ContiguousMemoryCostModel.h"
#include "AscendModel/RouteModel/StageCostModels.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

using namespace mlir;
using namespace mlir::ascend;

namespace {

static double interp1D(const std::vector<double> &xs,
                       const std::vector<double> &ys, double x) {
  if (xs.empty() || ys.empty() || xs.size() != ys.size())
    return 0.0;
  if (x <= xs.front())
    return ys.front();
  if (x >= xs.back()) {
    if (xs.size() >= 2 && xs.back() > xs[xs.size() - 2]) {
      const double slope =
          (ys.back() - ys[ys.size() - 2]) / (xs.back() - xs[xs.size() - 2]);
      return ys.back() + slope * (x - xs.back());
    }
    return ys.back();
  }
  for (size_t i = 0; i + 1 < xs.size(); ++i) {
    if (xs[i] <= x && x <= xs[i + 1]) {
      const double denom = xs[i + 1] - xs[i];
      const double t = denom > 0.0 ? (x - xs[i]) / denom : 0.0;
      return ys[i] * (1.0 - t) + ys[i + 1] * t;
    }
  }
  return ys.back();
}

static double interp1D(const ContiguousMemoryParameters::Curve1D &curve,
                       double x) {
  return interp1D(curve.xs, curve.ys, x);
}

static double interp2DLog2(const ContiguousMemoryParameters::Grid2D &grid,
                           double w, double iv, bool clampHi = false) {
  if (grid.ws.empty() || grid.is.empty() || grid.values.empty())
    return 0.0;
  const double lw = std::log2(std::max(1.0, w));
  const double li = std::log2(std::max(1.0, iv));

  auto bracket = [](const std::vector<double> &arr, double logVal, size_t &i0,
                    size_t &i1, double &t) {
    const double first = std::log2(std::max(1.0, arr.front()));
    const double last = std::log2(std::max(1.0, arr.back()));
    if (logVal <= first) {
      i0 = i1 = 0;
      t = 0.0;
      return;
    }
    if (logVal >= last) {
      i0 = i1 = arr.size() - 1;
      t = 0.0;
      return;
    }
    for (size_t k = 0; k + 1 < arr.size(); ++k) {
      const double a = std::log2(std::max(1.0, arr[k]));
      const double b = std::log2(std::max(1.0, arr[k + 1]));
      if (a <= logVal && logVal <= b) {
        i0 = k;
        i1 = k + 1;
        t = (b > a) ? (logVal - a) / (b - a) : 0.0;
        return;
      }
    }
    i0 = i1 = arr.size() - 1;
    t = 0.0;
  };

  size_t iw0 = 0, iw1 = 0, ii0 = 0, ii1 = 0;
  double tw = 0.0, ti = 0.0;
  bracket(grid.ws, lw, iw0, iw1, tw);
  bracket(grid.is, li, ii0, ii1, ti);

  const double v00 = grid.values[iw0][ii0];
  const double v01 = grid.values[iw0][ii1];
  const double v10 = grid.values[iw1][ii0];
  const double v11 = grid.values[iw1][ii1];
  const double v0 = v00 * (1.0 - ti) + v01 * ti;
  const double v1 = v10 * (1.0 - ti) + v11 * ti;
  double val = v0 * (1.0 - tw) + v1 * tw;

  if (!clampHi && grid.is.size() >= 2 && iv > grid.is.back()) {
    const double iHi = grid.is.back();
    const double iLo = grid.is[grid.is.size() - 2];
    const double vHi = interp2DLog2(grid, w, iHi, true);
    const double vLo = interp2DLog2(grid, w, iLo, true);
    const double slope =
        std::max(vHi / iHi * 0.65, (vHi - vLo) / std::max(1.0, iHi - iLo));
    val = vHi + slope * (iv - iHi);
  }
  return val;
}

static bool parseDoubleArray(const llvm::json::Object &obj, llvm::StringRef key,
                             std::vector<double> &out) {
  const auto *arr = obj.getArray(key);
  if (!arr || arr->empty())
    return false;
  out.clear();
  out.reserve(arr->size());
  for (const auto &v : *arr) {
    auto n = v.getAsNumber();
    if (!n || !std::isfinite(*n))
      return false;
    out.push_back(*n);
  }
  return true;
}

static bool parseCurve1D(const llvm::json::Object &obj, llvm::StringRef xKey,
                         llvm::StringRef yKey,
                         ContiguousMemoryParameters::Curve1D &out) {
  return parseDoubleArray(obj, xKey, out.xs) &&
         parseDoubleArray(obj, yKey, out.ys) && out.xs.size() == out.ys.size();
}

static bool parseGrid2D(const llvm::json::Object &obj,
                        const std::vector<double> &ws,
                        const std::vector<double> &is,
                        ContiguousMemoryParameters::Grid2D &out) {
  out.ws = ws;
  out.is = is;
  out.values.assign(ws.size(), std::vector<double>(is.size(), 0.0));
  for (size_t wi = 0; wi < ws.size(); ++wi) {
    const std::string wKey = std::to_string(static_cast<int64_t>(ws[wi]));
    const auto *wObj = obj.getObject(wKey);
    if (!wObj)
      return false;
    for (size_t ii = 0; ii < is.size(); ++ii) {
      const std::string iKey = std::to_string(static_cast<int64_t>(is[ii]));
      auto val = wObj->getNumber(iKey);
      if (!val || !std::isfinite(*val))
        return false;
      out.values[wi][ii] = *val;
    }
  }
  return true;
}

static double getNumOr(const llvm::json::Object *obj, llvm::StringRef key,
                       double fallback) {
  if (!obj)
    return fallback;
  if (auto n = obj->getNumber(key))
    if (std::isfinite(*n))
      return *n;
  return fallback;
}

template <size_t N>
static bool parseFixedArray(const llvm::json::Object *obj, llvm::StringRef key,
                            std::array<double, N> &out) {
  if (!obj)
    return false;
  const auto *arr = obj->getArray(key);
  if (!arr || arr->size() != N)
    return false;
  for (size_t i = 0; i < N; ++i) {
    auto n = (*arr)[i].getAsNumber();
    if (!n || !std::isfinite(*n))
      return false;
    out[i] = *n;
  }
  return true;
}

static bool
parseSimdSingleParam(const llvm::json::Object *obj,
                     ContiguousMemoryParameters::SimdSingleParam &out) {
  if (!obj)
    return false;
  auto ts = obj->getNumber("t_small_ns");
  auto t0 = obj->getNumber("t0_ns");
  auto bw = obj->getNumber("bw_gbs");
  if (!ts || !t0 || !bw || !std::isfinite(*ts) || !std::isfinite(*t0) ||
      !std::isfinite(*bw) || *bw <= 0.0)
    return false;
  out.tSmallNs = *ts;
  out.t0Ns = *t0;
  out.bwGbs = *bw;
  return true;
}

static bool
parseLinearCurveParam(const llvm::json::Object *obj,
                      ContiguousMemoryParameters::LinearCurveParam &out) {
  if (!obj)
    return false;
  auto b0 = obj->getNumber("b0_ns");
  auto bw = obj->getNumber("bw_gbs");
  if (!b0 || !bw || !std::isfinite(*b0) || !std::isfinite(*bw) || *bw <= 0.0)
    return false;
  out.b0Ns = *b0;
  out.bwGbs = *bw;
  return true;
}

static void parseDtypeMultMap(
    const llvm::json::Object *obj,
    std::map<std::string,
             std::vector<ContiguousMemoryParameters::DtypeMultEntry>> &out) {
  if (!obj)
    return;
  for (const auto &kv : *obj) {
    const std::string dtype = kv.first.str();
    std::vector<ContiguousMemoryParameters::DtypeMultEntry> entries;
    if (auto scalar = kv.second.getAsNumber()) {
      entries.push_back({16, 4, *scalar});
    } else if (const auto *sub = kv.second.getAsObject()) {
      for (const auto &ekv : *sub) {
        auto val = ekv.second.getAsNumber();
        if (!val || !std::isfinite(*val))
          continue;
        // Format: "W16_I8"
        const std::string keyStr = ekv.first.str();
        llvm::StringRef key(keyStr);
        auto parts = key.split('_');
        int64_t w = 16, iv = 4;
        if (parts.first.starts_with("W"))
          parts.first.drop_front(1).getAsInteger(10, w);
        if (parts.second.starts_with("I"))
          parts.second.drop_front(1).getAsInteger(10, iv);
        entries.push_back(
            {std::max<int64_t>(1, w), std::max<int64_t>(1, iv), *val});
      }
    }
    if (!entries.empty())
      out[dtype] = std::move(entries);
  }
}

static ContiguousMemoryParameters::Stride2DMult
parseStride2DMult(const llvm::json::Object *obj,
                  ContiguousMemoryParameters::Stride2DMult defaults) {
  if (!obj)
    return defaults;
  defaults.i2 = getNumOr(obj, "I2", defaults.i2);
  defaults.w4I8 = getNumOr(obj, "W4_I8", defaults.w4I8);
  defaults.w16I8 = getNumOr(obj, "W16_I8", defaults.w16I8);
  defaults.w64I4 = getNumOr(obj, "W64_I4", defaults.w64I4);
  return defaults;
}

static std::string dtypeNameFromOp(const ContiguousOpDesc &op) {
  if (op.isBf16)
    return "bf16";
  if (op.elementBits <= 8)
    return "int8";
  if (op.elementBits <= 16)
    return op.isFloat ? "fp16" : "int16";
  if (op.elementBits >= 64)
    return op.isFloat ? "fp64" : "int64";
  return "fp32";
}

static bool isDynMaskKind(ContiguousMaskKind kind) {
  return kind == ContiguousMaskKind::DynAllTrue ||
         kind == ContiguousMaskKind::DynPart;
}

static double evalSimdMaskFill(const ContiguousMemoryParameters &p,
                               double blockBytes) {
  if (p.useWParametric) {
    return std::max(0.0,
                    p.simd.maskFillParam.b0Ns +
                        blockBytes / std::max(1.0, p.simd.maskFillParam.bwGbs));
  }
  return interp1D(p.simd.maskFillOverhead, blockBytes);
}

static double evalSimdStoreOnlyB(const ContiguousMemoryParameters &p,
                                 bool isCold, double nbytes) {
  if (p.useWParametric) {
    const auto &sp =
        isCold ? p.simd.storeOnlyParamCold : p.simd.storeOnlyParamHot;
    return sp.b0Ns + nbytes / std::max(1.0, sp.bwGbs);
  }
  const auto &stCurve =
      isCold ? p.simd.storeOnlyCurveCold : p.simd.storeOnlyCurveHot;
  return interp1D(stCurve, nbytes);
}

static double evalSimdRedOverhead(const ContiguousMemoryParameters &p,
                                  bool isCold, double nbytes,
                                  bool isLongLoop = false) {
  if (p.useWParametric) {
    const double bw = std::max(1.0, p.simd.redOverheadParam.bwGbs);
    const double hotScale = (!isCold && isLongLoop) ? 0.62 : 1.0;
    return std::max(0.0,
                    (p.simd.redOverheadParam.b0Ns + nbytes / bw) * hotScale);
  }
  const auto &rt = isCold ? p.simd.redOverheadCold : p.simd.redOverheadHot;
  return interp1D(rt, nbytes);
}

static double simdSingle(const ContiguousMemoryParameters &p, bool isStore,
                         double nbytes, bool isCold,
                         ContiguousMaskKind maskKind = ContiguousMaskKind::None,
                         double blockBytes = -1.0, bool hasOther = true) {
  double base = 0.0;
  if (p.useWParametric) {
    const auto &sp =
        isStore ? (isCold ? p.simd.storeParamCold : p.simd.storeParamHot)
                : (isCold ? p.simd.loadParamCold : p.simd.loadParamHot);
    base = (nbytes <= 512.0) ? sp.tSmallNs
                             : (sp.t0Ns + nbytes / std::max(1.0, sp.bwGbs));
  } else {
    const auto &curve = isStore ? (isCold ? p.simd.storeCold : p.simd.storeHot)
                                : (isCold ? p.simd.loadCold : p.simd.loadHot);
    base = interp1D(curve, nbytes);
  }
  if (!isStore && hasOther &&
      (maskKind == ContiguousMaskKind::StatPart ||
       maskKind == ContiguousMaskKind::DynPart)) {
    const double bb = blockBytes > 0.0 ? blockBytes : nbytes;
    base += evalSimdMaskFill(p, bb);
  }
  return base;
}

static double lookupDtypeMult(
    const std::map<std::string,
                   std::vector<ContiguousMemoryParameters::DtypeMultEntry>> &dm,
    const std::string &dtype, double w, double iv) {
  if (dtype == "fp32")
    return 1.0;
  auto it = dm.find(dtype);
  if (it == dm.end() || it->second.empty())
    return 1.0;
  const double lw = std::log2(std::max(1.0, w));
  const double li = std::log2(std::max(1.0, iv));
  double num = 0.0, den = 0.0;
  for (const auto &e : it->second) {
    const double dw = lw - std::log2(static_cast<double>(e.w));
    const double di = li - std::log2(static_cast<double>(e.i));
    const double d2 = dw * dw + di * di;
    if (d2 < 1.0e-9)
      return e.mult;
    const double wt = 1.0 / d2;
    num += wt * e.mult;
    den += wt;
  }
  return den > 0.0 ? (num / den) : 1.0;
}

static double
lookupStride2DMult(const ContiguousMemoryParameters::Stride2DMult &s2, double w,
                   double iv) {
  if (iv <= 2.0)
    return s2.i2;
  if (w <= 8.0)
    return s2.w4I8;
  if (w <= 32.0)
    return s2.w16I8;
  return s2.w64I4;
}

enum class SimtOpKind { Load, StoreComp, StoreSus };

static double simtSingle(const ContiguousMemoryParameters &p, SimtOpKind kind,
                         double w, double iv, bool isCold, bool dynMask,
                         const std::string &dtype, bool stride2d) {
  const int rIdx = isCold ? 0 : 1;
  const int mIdx = dynMask ? 1 : 0;
  double val = 0.0;
  if (p.useWParametric) {
    const auto &sp = p.simt.singleParam;
    const double wClamped = std::max(1.0, w);
    const double iClamped = std::max(1.0, iv);
    if (kind == SimtOpKind::Load) {
      const double lw = std::log2(wClamped);
      const double li = std::log2(iClamped);
      const double ivC = std::min(iClamped, 8.0);
      const double wiLo = wClamped * std::min(iClamped, 2.0);
      const double wiHi = wClamped * std::max(0.0, iClamped - 2.0);
      const double spillN =
          std::max(0.0, 10.0 + ivC - 1024.0 / wClamped) * wClamped * 0.1;
      const auto &c = sp.loadNone[rIdx];
      val = std::max(50.0, c[0] + c[1] * lw + c[2] * li + c[3] * wiLo +
                               c[4] * wiHi + c[5] * spillN);
      if (iClamped > 8.0 && wClamped <= 1.5) {
        const double v8 = std::max(
            50.0, c[0] + c[1] * lw + c[2] * 3.0 + c[3] * wClamped * 2.0 +
                      c[4] * wClamped * 6.0 + c[5] * spillN);
        val = std::max(val, v8 + (v8 / 8.0 * 0.65) * (iClamped - 8.0));
      }
      if (dynMask) {
        const double spillD =
            std::max(0.0, 16.0 + ivC - 1024.0 / wClamped) * wClamped * 0.1;
        const auto &d = sp.loadDynDelta[rIdx];
        const double lowWI8 =
            std::max(0.0, ivC - 4.0) * (wClamped <= 8.0 ? 1.0 : 0.0);
        const double delta =
            d[0] * lowWI8 +
            d[1] * ((wClamped >= 32.0 && iClamped >= 2.0) ? 1.0 : 0.0) +
            d[2] * spillD + d[3] * (spillD * spillD) * 0.01;
        val += std::max(0.0, delta);
      }
    } else if (kind == SimtOpKind::StoreSus) {
      double base = 1.0, rate = 1.0;
      if (!dynMask) {
        const auto &sn = sp.storeSusNone;
        base = sn[0];
        rate = (iClamped <= 2.0)
                   ? sn[1]
                   : (sn[1] +
                      (sn[2] - sn[1]) * std::min(1.0, (iClamped - 2.0) / 2.0));
      } else {
        const auto &sd = sp.storeSusDyn[rIdx];
        base = sd[0] + sd[1] * std::max(0.0, iClamped - 1.0);
        if (iClamped <= 1.0)
          rate = sd[2];
        else if (iClamped <= 2.0)
          rate = sd[2] + (sd[3] - sd[2]) * (iClamped - 1.0);
        else if (iClamped <= 4.0)
          rate = sd[3] + (sd[4] - sd[3]) * ((iClamped - 2.0) / 2.0);
        else
          rate = sd[4];
      }
      const double bTerm = std::max(1.0, base);
      const double rTerm = std::max(0.1, rate) * wClamped * iClamped;
      val = std::max(bTerm, rTerm);
    } else {
      const double lw = std::log2(wClamped);
      const double li = std::log2(iClamped);
      const double wiLo = wClamped * std::min(iClamped, 2.0);
      const double wiHi = wClamped * std::max(0.0, iClamped - 2.0);
      if (!dynMask) {
        const auto &c = sp.storeCompNone[rIdx];
        val = std::max(120.0, c[0] + c[1] * lw + c[2] * li + c[3] * wiLo +
                                  c[4] * wiHi +
                                  c[5] * (iClamped >= 4.0 ? 1.0 : 0.0));
        if (iClamped > 8.0 && wClamped <= 8.0) {
          const double v8 = std::max(120.0, c[0] + c[1] * lw + c[2] * 3.0 +
                                                c[3] * wClamped * 2.0 +
                                                c[4] * wClamped * 6.0 + c[5]);
          const double unrollSlope = (wClamped <= 1.5) ? 0.65 : 0.85;
          val = std::max(val, v8 + (v8 / 8.0 * unrollSlope) * (iClamped - 8.0));
        }
      } else {
        const auto &c = sp.storeCompDyn[rIdx];
        val = std::max(120.0, c[0] + c[1] * lw + c[2] * li + c[3] * wiLo +
                                  c[4] * wiHi +
                                  c[5] * (iClamped >= 2.0 ? 1.0 : 0.0));
        if (iClamped > 8.0 && wClamped <= 8.0) {
          const double v8 = std::max(120.0, c[0] + c[1] * lw + c[2] * 3.0 +
                                                c[3] * wClamped * 2.0 +
                                                c[4] * wClamped * 6.0 + c[5]);
          const double unrollSlope = (wClamped <= 1.5) ? 0.65 : 0.85;
          val = std::max(val, v8 + (v8 / 8.0 * unrollSlope) * (iClamped - 8.0));
        }
      }
    }
    if (dtype != "fp32") {
      if (dtype == "bf16") {
        val *= p.simt.dtypeParam.bf16Mult;
      } else if (dtype == "int64") {
        val *= p.simt.dtypeParam.int64Mult;
      } else if (kind == SimtOpKind::Load) {
        if (dtype == "fp16")
          val *= p.simt.dtypeParam.fp16Load;
      } else if (dtype == "fp16") {
        val *= std::clamp(p.simt.dtypeParam.f16StoreB0 +
                              p.simt.dtypeParam.f16StoreSlopeW * wClamped,
                          0.90, 1.75);
      }
    }
    if (stride2d) {
      const auto &s2p = p.simt.stride2dParam;
      if (kind == SimtOpKind::Load) {
        double m2d = (iClamped <= 2.0)
                         ? s2p.loadI2
                         : std::max(1.25, s2p.loadB0 + s2p.loadSlopeLog2W *
                                                           std::log2(wClamped));
        if (iClamped > 8.0)
          m2d *= (1.0 + 0.045 * std::min(8.0, iClamped - 8.0));
        val *= m2d;
      } else {
        val *= std::max(1.0, s2p.storeMult);
      }
    }
    return val;
  }

  const auto &grid =
      (kind == SimtOpKind::Load)
          ? p.simt.load[rIdx][mIdx]
          : (kind == SimtOpKind::StoreComp ? p.simt.storeComp[rIdx][mIdx]
                                           : p.simt.storeSus[rIdx][mIdx]);
  val = interp2DLog2(grid, w, iv, /*clampHi=*/false);
  if (dtype != "fp32") {
    const auto &dm = (kind == SimtOpKind::Load) ? p.simt.dtypeMultLoad
                                                : p.simt.dtypeMultStore;
    val *= lookupDtypeMult(dm, dtype, w, iv);
  }
  if (stride2d) {
    const auto &s2 =
        (kind == SimtOpKind::Load) ? p.simt.stride2dLoad : p.simt.stride2dStore;
    double m2d = lookupStride2DMult(s2, w, iv);
    if (kind != SimtOpKind::Load)
      m2d = std::max(1.0, m2d);
    val *= m2d;
  }
  return val;
}

static double simtOpAlignPenaltyNs(const ContiguousMemoryParameters &params,
                                   const ContiguousOpDesc &op, int64_t wBase,
                                   double rEff, bool isCold) {
  const int64_t ptrVb = std::clamp<int64_t>(op.simtPtrVecBytes, 1, 16);
  const int64_t maskVb = std::clamp<int64_t>(op.simtMaskVecBytes, 1, 16);
  const int64_t vecB = std::min(ptrVb, maskVb);
  if (vecB >= 8)
    return 0.0;
  const int vecIdx = (vecB <= 1) ? 0 : ((vecB <= 2) ? 1 : 2);
  const double bpt = static_cast<double>(std::max<int64_t>(1, op.blockBytes)) /
                     (32.0 * static_cast<double>(std::max<int64_t>(1, wBase)));
  // Mode 1 (mask-restricted) cannot split a thread's access below bpt when
  // bpt <= vecB. Mode 2 (pointer-restricted, e.g. Y[1:] at W=64 with bpt=2B)
  // still incurs cross-boundary coalescing penalty per warp instruction.
  if (maskVb < ptrVb && bpt <= static_cast<double>(vecB) + 1.0e-9)
    return 0.0;
  const double warpInsts = static_cast<double>(std::max<int64_t>(1, op.bytes)) /
                           (32.0 * static_cast<double>(vecB));
  const auto &ap = params.simt.alignParam;
  if (maskVb < ptrVb) {
    // Mode 1: mask-restricted — Coalesce kept aligned sizePerThread, then
    // LoadStoreOpToLLVM sliced vec width via getMaskAlignment(mask).
    if (!op.isStore && op.isDiscreteMask) {
      if (!isCold)
        return 0.0; // Modeled directly by unified discrete-mask SIMT Load roof.
      const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
      const double actEpt =
          static_cast<double>(std::max<int64_t>(1, op.bytes)) /
          (static_cast<double>(eb) * 32.0 *
           static_cast<double>(std::max<int64_t>(1, wBase)));
      return std::max(
          0.0, actEpt * params.discreteMask.simtLoadColdNsPerActEpt[vecIdx]);
    }
    double c = op.isStore ? ap.maskStoreC[vecIdx] : ap.maskLoadC[vecIdx];
    if (op.isStore) {
      if (vecIdx == 0 && (isDynMaskKind(op.maskKind) || op.isDiscreteMask))
        c = ap.maskStore1BDynC;
      // Fewer active warps (W=1,2; Triton num_warps is always a power of 2)
      // have lower write-coalescer contention on 1B/2B.
      if (vecIdx <= 1 && wBase < 4)
        c *= (wBase <= 1) ? ap.lowWarpW1Scale : ap.lowWarpW2Scale;
    } else if (wBase < 8) {
      // Scalarized Mode 1 loads lose warp-level latency hiding at W < 8.
      // Triton enforces power-of-two num_warps (1, 2, 4), so these buckets
      // partition W < 8 exactly without interpolation gaps.
      if (wBase <= 1)
        c = ap.maskLoadW1C[vecIdx];
      else if (wBase <= 2)
        c = ap.maskLoadW2C[vecIdx];
      else if (wBase <= 4 && vecIdx == 2)
        c = ap.maskLoadW4_4BC;
    }
    const double laneStrideB =
        std::clamp(std::min(bpt, static_cast<double>(ptrVb)), 4.0, 16.0);
    return std::max(0.0, warpInsts * laneStrideB * c);
  }
  // Mode 2: pointer-restricted — Coalesce already shrank sizePerThread to
  // match pointer alignment, so adjacent lanes stay coalesced.
  // Stores pay a fixed per-warp-inst issue cost (with low-warp W=1,2
  // contention attenuation shared with Mode 1); loads follow Little's Law
  // warp-level latency hiding with 128B cache-line MSHR merging when a full
  // warp-sweep (32 * W_base * vecB) is narrower than 128B.
  const double lowWScale = (wBase <= 1)
                               ? ap.lowWarpW1Scale
                               : ((wBase == 2) ? ap.lowWarpW2Scale : 1.0);
  if (op.isStore)
    return std::max(0.0, warpInsts * ap.ptrStoreC[vecIdx] * lowWScale);
  double ldgLat = isCold ? ap.ptrLoadLatencyColdNs : ap.ptrLoadLatencyHotNs;
  if (!isCold) {
    const int64_t warpSweepQuarters = wBase * vecB; // *32B = sweep bytes
    if (warpSweepQuarters == 1)
      ldgLat *= ap.ptrLoadCl32Scale;
    else if (warpSweepQuarters == 2)
      ldgLat *= ap.ptrLoadCl64Scale;
    ldgLat *= lowWScale;
  }
  const double rClamped = std::max(1.0, rEff);
  const double cLoad =
      std::max(0.0, ldgLat / rClamped - ap.ptrLoadHideC[vecIdx]) +
      ap.ptrLoadC[vecIdx];
  return std::max(0.0, warpInsts * cLoad);
}

static std::pair<double, double>
loopABG1(const ContiguousMemoryParameters &p, StageMode mode, bool isStoreOnly,
         bool hasStore, double bytesPerOp, double w, bool isCold, double nl,
         double ns, bool samePtrStore, const std::string &dtype, bool stride2d,
         ContiguousMaskKind maskKind, bool productionAutoBlockify,
         bool hasReduction, bool hasDynMask, bool dynMaskPartial, bool hasOther,
         bool isLongLoop = false) {
  const bool hasRed = hasReduction;
  const bool isDynPart =
      dynMaskPartial || (maskKind == ContiguousMaskKind::DynPart);
  const bool hasDyn = hasDynMask || isDynPart || isDynMaskKind(maskKind);
  const double effNs = (hasStore || isStoreOnly) ? std::max(1.0, ns) : 0.0;

  if (mode == StageMode::SIMD) {
    const auto &lp = p.simd;
    if (isStoreOnly) {
      const double b1 = evalSimdStoreOnlyB(p, isCold, bytesPerOp);
      const double b = (samePtrStore || effNs <= 1.0 + 1e-9)
                           ? b1 * effNs
                           : evalSimdStoreOnlyB(p, isCold, effNs * bytesPerOp);
      const double a = isCold ? lp.storeOnlyACold : lp.storeOnlyAHot;
      return {a, b};
    }

    const double effNl = std::max(1.0, nl);
    const double totLdBytes = effNl * bytesPerOp;
    const double tLdSingle = simdSingle(p, false, totLdBytes, isCold);
    const double tStSingle = simdSingle(p, true, bytesPerOp, isCold);
    const bool simdDynFill = !hasStore && isDynPart && hasOther;
    const bool dbOn =
        !hasRed && !simdDynFill &&
        (!productionAutoBlockify ||
         totLdBytes <= static_cast<double>(lp.ubDoubleBufferCutoffBytes));

    double aLd = 0.0, bLd = 0.0;
    if (hasRed) {
      const double tRed =
          evalSimdRedOverhead(p, isCold, bytesPerOp, isLongLoop);
      const double tFill = simdDynFill ? evalSimdMaskFill(p, totLdBytes) : 0.0;
      bLd = tLdSingle + std::max(0.0, effNl - 1.0) * lp.deltaLoadNs + tRed +
            tFill;
      aLd = isCold ? lp.redACold : lp.redAHot;
    } else if (simdDynFill) {
      bLd = simdSingle(p, false, totLdBytes, isCold,
                       ContiguousMaskKind::DynPart, totLdBytes, true);
      aLd = 30.0;
    } else if (dbOn) {
      const double b0 = isCold ? lp.carryB0Cold : lp.carryB0Hot;
      const double bw = isCold ? lp.carryBwCold : lp.carryBwHot;
      const double multiLdOvh =
          isCold ? 0.0 : (0.85 * std::max(0.0, effNl - 2.0) * lp.deltaLoadNs);
      const double statFillOvh =
          (maskKind == ContiguousMaskKind::StatPart && hasOther)
              ? evalSimdMaskFill(p, totLdBytes * 2.0)
              : 0.0;
      bLd = b0 + totLdBytes / bw + multiLdOvh + statFillOvh;
      aLd = std::max(25.0, tLdSingle - bLd * 0.85);
    } else {
      const double b64 = isCold ? lp.prod64kCarryCold : lp.prod64kCarryHot;
      bLd = b64 * (totLdBytes / 65536.0);
      aLd = 150.0;
    }

    if (hasStore) {
      double bSt = tStSingle;
      if (samePtrStore && effNs >= 2.0 - 1e-9) {
        bSt = effNs * tStSingle;
      } else if (effNs >= 2.0 - 1e-9) {
        bSt = simdSingle(p, true, effNs * bytesPerOp, isCold) +
              (effNs - 1.0) * lp.deltaStoreDiffNs;
      }

      const double addW64 =
          isCold ? lp.storeDep64kAddWeightCold : lp.storeDep64kAddWeightHot;
      double a = 0.0, b = 0.0;
      if (hasRed) {
        b = (bLd + 0.15 * bSt) * (isCold ? lp.redStoreScale : 1.0);
        a = aLd + 0.50 * tStSingle;
      } else if (samePtrStore && effNs >= 2.0 - 1e-9) {
        b = (totLdBytes < 65536.0) ? std::max(bLd, bSt) : (bLd + bSt * addW64);
        a = tStSingle + aLd * 0.8;
      } else if (totLdBytes >= 65536.0) {
        if (!dbOn && isCold && effNl <= 1.0 + 1e-9 && effNs <= 1.0 + 1e-9)
          b = lp.prod64kStoreDepCold;
        else
          b = bLd + bSt * addW64;
        a = tStSingle + aLd * 0.8;
      } else {
        const bool singleStream = (effNl <= 1.0 + 1e-9 && effNs <= 1.0 + 1e-9);
        const double leakW = (singleStream || !isCold) ? 0.0 : 0.22;
        b = std::max(bLd, bSt) + leakW * bSt;
        a = tStSingle + aLd * 0.8;
      }
      return {a, b};
    }
    return {aLd, bLd};
  }

  // SIMT loop model
  const double effBytes = bytesPerOp * (isDynPart ? 0.70 : 1.0);
  const double rawIv = effBytes / (128.0 * std::max(1.0, w));
  const double iv = std::max(1.0, rawIv);
  const auto &lp = p.simt;
  const bool effDyn = hasDyn;

  if (isStoreOnly) {
    const double tComp = simtSingle(p, SimtOpKind::StoreComp, w, iv, isCold,
                                    effDyn, dtype, stride2d);
    const double tSus = simtSingle(p, SimtOpKind::StoreSus, w, iv, isCold,
                                   effDyn, dtype, stride2d);
    const double aScale = isCold ? 1.0 : 0.70;
    const double bScale = isCold ? 1.0 : 0.88;
    return {std::max(0.0, tComp - tSus) * aScale, tSus * bScale * effNs};
  }

  const double tLdSingle =
      simtSingle(p, SimtOpKind::Load, w, iv, isCold, effDyn, dtype, false);
  const int rIdx = isCold ? 0 : 1;
  double eta = 0.0;
  if (p.useWParametric) {
    const auto &ep = lp.etaCarryParam[rIdx];
    const double lw = std::log2(std::max(1.0, w));
    const double ivC = std::min(8.0, std::max(1.0, iv));
    const double liC = std::log2(ivC);
    const double spE = std::max(0.0, 14.0 + ivC - 1024.0 / std::max(1.0, w));
    eta = std::clamp(ep[0] + ep[1] * lw + ep[2] * liC + ep[3] * spE,
                     isCold ? 0.45 : 0.38, 1.0);
  } else {
    eta = interp2DLog2(lp.etaCarry[rIdx], w, iv, /*clampHi=*/true);
  }
  double bLd = eta * tLdSingle;
  const double aCarrySc = isCold ? lp.aCarryScale : (iv <= 4.0 ? 0.90 : 0.65);
  double aLd = std::max(30.0, (1.0 - eta) * tLdSingle * aCarrySc);

  // (a) 2D-c2 modifier
  if (stride2d) {
    const std::vector<double> wx = {4.0, 16.0, 64.0};
    const std::vector<double> wy = {lp.loop2dMultByW[0], lp.loop2dMultByW[1],
                                    lp.loop2dMultByW[2]};
    double m2d = interp1D(wx, wy, w);
    if (productionAutoBlockify)
      m2d = 1.0 + 0.12 * std::max(0.0, m2d - 1.0);
    bLd *= m2d;
    aLd *= m2d;
  }

  // (b) Multi-load scaling
  double ml = 1.0;
  if (nl >= 2.0 - 1e-9) {
    if (hasStore && !hasRed && (w < 64.0 || nl * iv < 12.0)) {
      const double mlSlope = isCold ? 0.35 : 0.60;
      ml = 1.0 + mlSlope * (nl - 1.0);
    } else if (w >= 64.0 && nl * iv >= 12.0) {
      ml = interp1D({1.0, 2.0, 4.0},
                    {1.0, 1.0 + lp.multiLdSlopeW64, lp.multiLd4MultW64}, nl);
    } else if (w <= 8.0) {
      const double ld4Mult = (!isCold && w <= 4.0) ? 2.85 : lp.multiLd4MultLowW;
      ml = interp1D({1.0, 2.0, 4.0}, {1.0, lp.multiLd2MultLowW, ld4Mult}, nl);
    } else {
      ml = interp1D({1.0, 2.0, 4.0},
                    {1.0, lp.multiLd2MultMidW, lp.multiLd4MultMidW}, nl);
    }
    bLd *= ml;
    aLd *= ml;
  }

  // (c) Dynamic mask boost
  if (hasDyn && !hasRed) {
    double dynBoost = lp.dynMaskBBoost;
    if (w >= 64.0 && iv <= 2.0)
      dynBoost = 0.96;
    else if (w >= 64.0 && iv >= 4.0)
      dynBoost = 1.65;
    bLd *= dynBoost;
  }

  // (d) Reduction breaks cross-iteration overlap
  if (hasRed) {
    const double tRedBase =
        p.useWParametric
            ? std::max(lp.redDeltaParam.floorNs,
                       lp.redDeltaParam.slopeWNs * std::max(1.0, w))
            : interp2DLog2(lp.redDelta[rIdx], w, iv, false);
    const double tRed = tRedBase * ((!isCold && isLongLoop) ? 0.74 : 1.0);
    bLd = std::max(bLd, tLdSingle * ml) + tRed;
    aLd = std::max(aLd, lp.redANs);
  }

  // (e) Large I (>8) or R=64 I>=8 (or red+store) register spill penalty
  const double capRegs = 1024.0 / std::max(1.0, w);
  const double vecLiveMult =
      hasRed ? (hasStore ? (std::max(1.0, nl) + 0.5) : std::max(1.0, nl))
             : (hasStore ? std::max(1.0, nl) : (std::max(1.0, nl) + 2.0));
  const double estRegs =
      10.0 + vecLiveMult * iv + (hasDyn ? 4.0 : 0.0) + (hasRed ? 4.0 : 0.0);
  if ((iv > 8.0 || (w >= 64.0 && iv >= 8.0 && (!hasStore || hasRed)) ||
       (w >= 64.0 && hasRed && hasStore)) &&
      estRegs > capRegs) {
    const double slope = (w >= 64.0) ? lp.spillSlopeHiW : lp.spillSlopeMidW;
    const double spillMult =
        1.0 + slope * std::min(2.5, (estRegs - capRegs) / capRegs);
    bLd *= spillMult;
  }

  // (f) Store overlay
  if (hasStore) {
    const double tComp = simtSingle(p, SimtOpKind::StoreComp, w, iv, isCold,
                                    effDyn, dtype, stride2d);
    const double tSus = simtSingle(p, SimtOpKind::StoreSus, w, iv, isCold,
                                   effDyn, dtype, stride2d);
    double bSt1 = 0.0, aSt1 = 0.0;
    if (hasRed) {
      bSt1 = (w >= 64.0) ? (1.05 * tComp)
                         : (tSus + 0.55 * std::max(0.0, tComp - tSus));
      aSt1 = 0.45 * tComp;
    } else if (nl >= 2.0 - 1e-9 && (iv <= 2.0 || (iv <= 4.0 && w <= 8.0))) {
      bSt1 = 0.45 * tSus;
      aSt1 = 0.45 * tComp;
    } else if (isCold && nl < 2.0 - 1e-9 && iv >= 8.0 && w <= 8.0) {
      bSt1 = 0.96 * tComp;
      aSt1 = 0.65 * tComp;
    } else if (isCold && iv >= 8.0 && w <= 8.0) {
      bSt1 = 0.68 * tComp;
      aSt1 = 0.65 * tComp;
    } else if (!isCold && nl < 2.0 - 1e-9 && iv >= 8.0 && w <= 4.0) {
      bSt1 = tSus + 0.25 * std::max(0.0, tComp - tSus);
      aSt1 = 0.45 * tComp;
    } else if (iv <= 2.0) {
      bSt1 = 0.75 * tSus;
      aSt1 = 0.45 * tComp;
    } else if (iv <= 4.0 && w <= 8.0) {
      bSt1 = (isCold ? 0.92 : 0.86) * tSus;
      aSt1 = 0.45 * tComp;
    } else {
      const double wSus =
          !isCold ? 0.86
                  : ((std::abs(w - 32.0) < 1e-6 && std::abs(iv - 4.0) < 1e-6)
                         ? 0.72
                         : 0.98);
      bSt1 = wSus * tSus;
      aSt1 = 0.35 * tComp;
    }
    const double extraSt =
        std::max(0.0, effNs - 1.0) *
        (isCold ? (samePtrStore ? tComp : tSus) : (0.74 * tSus));
    double b = bLd + bSt1 + extraSt;
    if (!isCold && !hasRed) {
      // Sub-4B per-thread small-block hot copy (I_raw < 1, W <= 4):
      // scales down from the clamped I=1 load floor toward 1B/2B actual
      // latency.
      if (rawIv < 1.0 && w <= 4.0 && lp.smallCopySub4BBase > 0.0) {
        const double sc = std::clamp(
            lp.smallCopySub4BBase + lp.smallCopySub4BSlope * rawIv, 0.35, 1.0);
        b *= sc;
      }
      // Low-warp high-I dependent copy (W <= 4, I > 8; or W == 1, I >= 8):
      // unrolled load->store chain serializes per thread at ~44.5-54 ns/I.
      if (((w <= 1.5 && rawIv >= 8.0) || (w <= 4.0 && rawIv > 8.0)) &&
          !(w <= 1.5 && dtype == "fp16" && rawIv <= 16.0) &&
          lp.lowWHighICopyFp32NsPerI > 0.0) {
        const double slope = (dtype == "fp32" || dtype == "int8")
                                 ? lp.lowWHighICopyFp32NsPerI
                                 : lp.lowWHighICopyFp16NsPerI;
        b = std::max(b, slope * rawIv);
      }
    }
    const double a = aLd + aSt1;
    return {a, b};
  }
  return {aLd, bLd};
}

static double oneWaveRoofline(const ContiguousMemoryParameters &p,
                              StageMode mode, double tG1PerIter, int64_t ga,
                              double readBytesPerCore, double writeBytesPerCore,
                              bool isLoop, bool isCold,
                              double totalWriteBytesChip, double wEff,
                              double opBytes, bool multiWave = false,
                              bool stride2d = false) {
  if (ga <= 1)
    return tG1PerIter;
  const auto &rf = (mode == StageMode::SIMD) ? p.rooflineSimd : p.rooflineSimt;
  double tLocal = tG1PerIter;
  const double totB = readBytesPerCore + writeBytesPerCore;
  if (mode == StageMode::SIMD && ga >= 4 && totB >= 32768.0 && isCold && isLoop)
    tLocal *= rf.topoStepG4Large;
  if (!isCold) {
    const double tLocHot = tLocal * (1.0 + 0.001 * static_cast<double>(ga - 1));
    double bwL2 = std::max(1.0, rf.bwL2HotAggGbs);
    if (mode == StageMode::SIMD && opBytes > 0.0 && opBytes < 8192.0) {
      // Small-block (<=4KB) L2 bursts saturate near ~5500 GB/s across 56 cores
      // vs ~8000 GB/s for >=8KB blocks (mirrors cold HBM bw_eff_4k scaling).
      const double effL2 = std::clamp(
          interp1D({4096.0, 8192.0}, {0.6875, 1.0}, opBytes), 0.6875, 1.0);
      bwL2 *= effL2;
    }
    const double tL2Bw = (static_cast<double>(ga) * totB) / bwL2;
    return std::max(tLocHot, tL2Bw);
  }

  const bool isPureWrite = (readBytesPerCore <= 0.0 && writeBytesPerCore > 0.0);
  const double chipW = totalWriteBytesChip >= 0.0
                           ? totalWriteBytesChip
                           : (static_cast<double>(ga) * writeBytesPerCore);

  double simtI = -1.0;
  if (mode == StageMode::SIMT && wEff > 0.0 && opBytes > 0.0)
    simtI = std::max(1.0, opBytes / (128.0 * wEff));

  constexpr double kMiB = 1024.0 * 1024.0;
  double bw = rf.bwReadGbs;
  if (isPureWrite) {
    double bwW = rf.bwWriteGbs;
    if (mode == StageMode::SIMT && simtI > 0.0) {
      bwW = interp1D({2.0, 4.0, 8.0}, {1450.0, 700.0, 700.0}, simtI);
      bwW = std::clamp(bwW, 700.0, 1450.0);
    }
    const double rampLo =
        (mode == StageMode::SIMT) ? (2.0 * kMiB) : (4.0 * kMiB);
    const double rampHi =
        (mode == StageMode::SIMT) ? (8.0 * kMiB) : (16.0 * kMiB);
    bw = interp1D({rampLo, rampHi}, {rf.bwL2WriteGbs, bwW}, chipW);
    bw = std::clamp(bw, bwW, rf.bwL2WriteGbs);
  } else if (readBytesPerCore > 0.0 && writeBytesPerCore > 0.0) {
    bw = rf.bwRwGbs;
    if (mode == StageMode::SIMT && simtI > 0.0) {
      if (!isLoop) {
        bw = 1050.0;
      } else if (simtI >= 8.0) {
        bw = interp1D({8.0, 16.0, 32.0}, {645.0, 800.0, 860.0}, wEff);
        bw = std::clamp(bw, 645.0, 860.0);
      } else {
        bw = interp1D({2.0, 4.0, 8.0}, {1200.0, rf.bwRwGbs, 780.0}, simtI);
        bw = std::clamp(bw, 780.0, 1200.0);
        if (opBytes >= 65536.0)
          bw = std::max(bw, 920.0);
      }
    }
  } else {
    bw = rf.bwReadGbs;
    if (mode == StageMode::SIMT && simtI > 0.0) {
      bw = interp1D({2.0, 4.0, 8.0}, {1100.0, rf.bwReadGbs, 1020.0}, simtI);
      bw = std::clamp(bw, 1020.0, 1100.0);
      if (opBytes >= 16384.0 && wEff >= 16.0)
        bw = std::max(bw, 1180.0);
      if (readBytesPerCore >= 65536.0) {
        const double bwHi =
            std::clamp(interp1D({2.0, 8.0}, {rf.bwLargeReadGbs, 1080.0}, simtI),
                       1080.0, std::max(1080.0, rf.bwLargeReadGbs));
        bw = std::max(bw, bwHi);
      }
    }
  }

  if (mode == StageMode::SIMD && !isPureWrite) {
    const double eff4k = multiWave ? rf.bwEff4kMultiWave : rf.bwEff4k;
    const double szEff =
        std::min(1.0, interp1D({4096.0, 16384.0, 32768.0},
                               {eff4k, rf.bwEff16k, 1.0}, totB));
    bw *= szEff;
  }
  if (!isLoop && !isPureWrite)
    bw *= rf.singleShotBwEff;
  if (mode == StageMode::SIMT && !isLoop && stride2d)
    bw *= p.simt.stride2dParam.hbmBwEff;

  double effTotB = totB;
  if (!isLoop && readBytesPerCore > 0.0 && writeBytesPerCore > 0.0) {
    const double l2Lo = (mode == StageMode::SIMD) ? (4.0 * kMiB) : 0.0;
    const double l2Hi =
        (mode == StageMode::SIMD) ? (16.0 * kMiB) : (8.0 * kMiB);
    const double l2Bw =
        (mode == StageMode::SIMD)
            ? rf.bwL2WriteGbs
            : (1050.0 * (stride2d ? p.simt.stride2dParam.hbmBwEff : 1.0));
    if (chipW <= l2Hi) {
      const double l2Frac =
          (chipW <= l2Lo)
              ? 1.0
              : std::clamp((l2Hi - chipW) / std::max(1.0, l2Hi - l2Lo), 0.0,
                           1.0);
      const double wScale =
          (1.0 - l2Frac) + l2Frac * (bw / std::max(1.0, l2Bw));
      effTotB = readBytesPerCore + writeBytesPerCore * wScale;
    }
  }
  const double tBw = (static_cast<double>(ga) * effTotB) / std::max(1.0, bw);
  return std::max(std::max(0.0, tLocal), std::max(0.0, tBw));
}

static double sbLoopMult(const ContiguousMemoryParameters &p, int64_t factor,
                         double bytesPerCore, bool isCold, bool isStoreOnly,
                         bool productionAutoBlockify,
                         bool hasReduction = false) {
  if (factor <= 1 || !isCold)
    return 1.0;
  const double lf = std::log2(static_cast<double>(factor));
  if (productionAutoBlockify) {
    if (isStoreOnly || hasReduction)
      return 1.0;
    const double bytesPerProg = bytesPerCore / static_cast<double>(factor);
    const double slp4k = p.sb.loopLog2fSlope4kProd;
    double slp = 0.0;
    if (bytesPerProg <= 4096.0)
      slp = slp4k * std::clamp(bytesPerProg / 4096.0, 0.0, 1.0);
    else if (bytesPerProg <= 8192.0)
      slp = slp4k * (8192.0 - bytesPerProg) / 4096.0;
    return std::clamp(1.0 + slp * lf, 0.85, 1.45);
  }
  const double slope4k = p.sb.loopLog2fSlope4k;
  double slope16k = p.sb.loopLog2fSlope16k;
  const double slope32k = p.sb.loopLog2fSlope32k;
  if (isStoreOnly)
    slope16k *= 0.45;
  double slp = (bytesPerCore >= 32768.0)
                   ? slope32k
                   : interp1D({4096.0, 16384.0, 32768.0},
                              {slope4k, slope16k, slope32k}, bytesPerCore);
  return std::clamp(1.0 + slp * lf, 0.75, 1.45);
}

} // namespace

llvm::Expected<std::shared_ptr<const ContiguousMemoryParameters>>
ContiguousMemoryParameters::load(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return llvm::createStringError(buffer.getError(),
                                   "cannot read contiguous parameters '%s'",
                                   path.str().c_str());
  auto parsed = llvm::json::parse(buffer.get()->getBuffer());
  if (!parsed)
    return parsed.takeError();
  const auto *root = parsed->getAsObject();
  if (!root)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "invalid contiguous parameter root: %s",
                                   path.str().c_str());

  auto fail = [&](llvm::StringRef key) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "invalid contiguous parameter '%s' in '%s'",
                                   key.str().c_str(), path.str().c_str());
  };

  auto result = std::make_shared<ContiguousMemoryParameters>();
  result->contentSha256 =
      llvm::toHex(llvm::SHA256::hash(
                      llvm::arrayRefFromStringRef(buffer.get()->getBuffer())),
                  /*LowerCase=*/true);
  if (auto v = root->getString("version"))
    result->version = v->str();
  if (auto h = root->getString("hardware"))
    result->hardware = h->str();
  if (auto pm = root->getString("parametric_mode");
      pm && *pm == "w_factored_v1")
    result->useWParametric = true;

  // ---- SIMD ----
  const auto *simd = root->getObject("simd");
  if (!simd)
    return fail("simd");
  const auto *simt = root->getObject("simt");
  if (!simt)
    return fail("simt");
  if (!result->useWParametric && simd->getObject("single_param") &&
      simt->getObject("single_param"))
    result->useWParametric = true;

  if (result->useWParametric) {
    const auto *sSingle = simd->getObject("single_param");
    const auto *sLoad = sSingle ? sSingle->getObject("load") : nullptr;
    const auto *sStore = sSingle ? sSingle->getObject("store") : nullptr;
    if (!sLoad || !sStore ||
        !parseSimdSingleParam(sLoad->getObject("cold"),
                              result->simd.loadParamCold) ||
        !parseSimdSingleParam(sLoad->getObject("hot"),
                              result->simd.loadParamHot) ||
        !parseSimdSingleParam(sStore->getObject("cold"),
                              result->simd.storeParamCold) ||
        !parseSimdSingleParam(sStore->getObject("hot"),
                              result->simd.storeParamHot))
      return fail("simd.single_param");
    if (const auto *mf = simd->getObject("mask_fill_param")) {
      if (!parseLinearCurveParam(mf, result->simd.maskFillParam))
        return fail("simd.mask_fill_param");
    }
  } else {
    const auto *sSingle = simd->getObject("single");
    const auto *sLoad = sSingle ? sSingle->getObject("load") : nullptr;
    const auto *sStore = sSingle ? sSingle->getObject("store") : nullptr;
    if (!sLoad || !sStore || !sLoad->getObject("cold") ||
        !sLoad->getObject("hot") || !sStore->getObject("cold") ||
        !sStore->getObject("hot"))
      return fail("simd.single");
    if (!parseCurve1D(*sLoad->getObject("cold"), "bytes", "ns",
                      result->simd.loadCold) ||
        !parseCurve1D(*sLoad->getObject("hot"), "bytes", "ns",
                      result->simd.loadHot) ||
        !parseCurve1D(*sStore->getObject("cold"), "bytes", "ns",
                      result->simd.storeCold) ||
        !parseCurve1D(*sStore->getObject("hot"), "bytes", "ns",
                      result->simd.storeHot))
      return fail("simd.single.curves");

    if (const auto *mf = simd->getObject("mask_fill_overhead")) {
      if (!parseCurve1D(*mf, "block_bytes", "delta_ns",
                        result->simd.maskFillOverhead))
        return fail("simd.mask_fill_overhead");
    }
  }
  if (const auto *m = simd->getObject("multi")) {
    result->simd.deltaLoadNs = getNumOr(m, "delta_load_ns", 30.5);
    result->simd.deltaStoreDiffNs = getNumOr(m, "delta_store_diff_ns", 12.0);
    result->simd.samePtrScale = getNumOr(m, "same_ptr_scale", 0.965);
    result->simd.depStoreWeight = getNumOr(m, "dep_store_weight", 0.843);
    result->simd.indepOverlapLeak = getNumOr(m, "indep_overlap_leak", 0.10);
  }
  if (const auto *lp = simd->getObject("loop")) {
    if (auto cut = lp->getInteger("ub_double_buffer_cutoff_bytes"))
      result->simd.ubDoubleBufferCutoffBytes = *cut;
    if (const auto *cl = lp->getObject("carry_linear")) {
      if (const auto *c = cl->getObject("cold")) {
        result->simd.carryB0Cold = getNumOr(c, "b0_ns", 211.35);
        result->simd.carryBwCold = getNumOr(c, "bw_gbs", 189.7);
      }
      if (const auto *h = cl->getObject("hot")) {
        result->simd.carryB0Hot = getNumOr(h, "b0_ns", 53.33);
        result->simd.carryBwHot = getNumOr(h, "bw_gbs", 140.1);
      }
    }
    if (const auto *p64 = lp->getObject("prod_64k_carry_b_ns")) {
      result->simd.prod64kCarryCold = getNumOr(p64, "cold", 1159.8);
      result->simd.prod64kCarryHot = getNumOr(p64, "hot", 831.0);
    }
    result->simd.prod64kStoreDepCold =
        getNumOr(lp, "prod_64k_store_dep_b_ns", 967.6);
    if (result->useWParametric) {
      if (const auto *sp = lp->getObject("store_only_param")) {
        if (!parseLinearCurveParam(sp->getObject("cold"),
                                   result->simd.storeOnlyParamCold) ||
            !parseLinearCurveParam(sp->getObject("hot"),
                                   result->simd.storeOnlyParamHot))
          return fail("simd.loop.store_only_param");
      }
      if (const auto *ro = lp->getObject("red_overhead_param")) {
        if (!parseLinearCurveParam(ro, result->simd.redOverheadParam))
          return fail("simd.loop.red_overhead_param");
      }
    } else {
      if (const auto *sc = lp->getObject("store_only_curve")) {
        if (const auto *c = sc->getObject("cold"))
          if (!parseCurve1D(*c, "bytes", "b_ns",
                            result->simd.storeOnlyCurveCold))
            return fail("simd.loop.store_only_curve.cold");
        if (const auto *h = sc->getObject("hot"))
          if (!parseCurve1D(*h, "bytes", "b_ns",
                            result->simd.storeOnlyCurveHot))
            return fail("simd.loop.store_only_curve.hot");
      }
      if (const auto *ro = lp->getObject("red_overhead")) {
        if (const auto *c = ro->getObject("cold"))
          if (!parseCurve1D(*c, "bytes", "delta_ns",
                            result->simd.redOverheadCold))
            return fail("simd.loop.red_overhead.cold");
        if (const auto *h = ro->getObject("hot"))
          if (!parseCurve1D(*h, "bytes", "delta_ns",
                            result->simd.redOverheadHot))
            return fail("simd.loop.red_overhead.hot");
      }
    }
    if (auto saNum = lp->getNumber("store_only_a_ns");
        saNum && std::isfinite(*saNum)) {
      result->simd.storeOnlyACold = *saNum;
      result->simd.storeOnlyAHot = *saNum;
    } else if (const auto *sa = lp->getObject("store_only_a_ns")) {
      result->simd.storeOnlyACold = getNumOr(sa, "cold", 178.0);
      result->simd.storeOnlyAHot = getNumOr(sa, "hot", 180.5);
    }
    if (const auto *w64 = lp->getObject("store_dep_64k_add_weight")) {
      result->simd.storeDep64kAddWeightCold = getNumOr(w64, "cold", 0.97);
      result->simd.storeDep64kAddWeightHot = getNumOr(w64, "hot", 0.37);
    }
    if (const auto *ra = lp->getObject("red_a_ns")) {
      result->simd.redACold = getNumOr(ra, "cold", 106.3);
      result->simd.redAHot = getNumOr(ra, "hot", 84.2);
    }
    result->simd.redStoreScale = getNumOr(lp, "red_store_scale", 0.88);
  }

  // ---- SIMT ----
  if (result->useWParametric) {
    const auto *tSingle = simt->getObject("single_param");
    if (!tSingle)
      return fail("simt.single_param");
    const auto *ld = tSingle->getObject("load");
    const auto *ss = tSingle->getObject("store_sus");
    const auto *sc = tSingle->getObject("store_comp");
    auto &sp = result->simt.singleParam;
    if (!parseFixedArray(ld, "none_cold", sp.loadNone[0]) ||
        !parseFixedArray(ld, "none_hot", sp.loadNone[1]) ||
        !parseFixedArray(ld, "dyn_delta_cold", sp.loadDynDelta[0]) ||
        !parseFixedArray(ld, "dyn_delta_hot", sp.loadDynDelta[1]) ||
        !parseFixedArray(ss, "none", sp.storeSusNone) ||
        !parseFixedArray(ss, "dyn_cold", sp.storeSusDyn[0]) ||
        !parseFixedArray(ss, "dyn_hot", sp.storeSusDyn[1]) ||
        !parseFixedArray(sc, "none_cold", sp.storeCompNone[0]) ||
        !parseFixedArray(sc, "none_hot", sp.storeCompNone[1]) ||
        !parseFixedArray(sc, "dyn_cold", sp.storeCompDyn[0]) ||
        !parseFixedArray(sc, "dyn_hot", sp.storeCompDyn[1]))
      return fail("simt.single_param.coeffs");
    if (const auto *dp = simt->getObject("dtype_param")) {
      result->simt.dtypeParam.fp16Load = getNumOr(dp, "fp16_load", 0.92);
      result->simt.dtypeParam.f16StoreB0 = getNumOr(dp, "f16_store_b0", 0.92);
      result->simt.dtypeParam.f16StoreSlopeW =
          getNumOr(dp, "f16_store_slope_w", 0.0125);
      result->simt.dtypeParam.bf16Mult = getNumOr(dp, "bf16_mult", 1.55);
      result->simt.dtypeParam.int64Mult = getNumOr(dp, "int64_mult", 1.50);
    }
    if (const auto *s2 = simt->getObject("stride2d_param")) {
      result->simt.stride2dParam.loadI2 = getNumOr(s2, "load_i2", 1.40);
      result->simt.stride2dParam.loadB0 = getNumOr(s2, "load_b0", 2.05);
      result->simt.stride2dParam.loadSlopeLog2W =
          getNumOr(s2, "load_slope_log2w", -0.10);
      result->simt.stride2dParam.storeMult = getNumOr(s2, "store_mult", 1.40);
      result->simt.stride2dParam.hbmBwEff = getNumOr(s2, "hbm_bw_eff", 0.58);
    }
  } else {
    if (!parseDoubleArray(*simt, "W_grid", result->simt.wGrid) ||
        !parseDoubleArray(*simt, "I_grid", result->simt.iGrid))
      return fail("simt.grid");
    const auto *tSingle = simt->getObject("single");
    if (!tSingle)
      return fail("simt.single");
    auto parseSimtTable = [&](llvm::StringRef name,
                              ContiguousMemoryParameters::Grid2D dst[2][2]) {
      const auto *opObj = tSingle->getObject(name);
      if (!opObj)
        return false;
      const char *resNames[2] = {"cold", "hot"};
      const char *mkNames[2] = {"none", "dyn"};
      for (int r = 0; r < 2; ++r) {
        const auto *rObj = opObj->getObject(resNames[r]);
        if (!rObj)
          return false;
        for (int m = 0; m < 2; ++m) {
          const auto *mObj = rObj->getObject(mkNames[m]);
          if (!mObj || !parseGrid2D(*mObj, result->simt.wGrid,
                                    result->simt.iGrid, dst[r][m]))
            return false;
        }
      }
      return true;
    };
    if (!parseSimtTable("load", result->simt.load) ||
        !parseSimtTable("store_comp", result->simt.storeComp) ||
        !parseSimtTable("store_sus", result->simt.storeSus))
      return fail("simt.single.tables");

    if (const auto *dm = simt->getObject("dtype_mult")) {
      parseDtypeMultMap(dm->getObject("load"), result->simt.dtypeMultLoad);
      parseDtypeMultMap(dm->getObject("store"), result->simt.dtypeMultStore);
    }
    if (const auto *s2 = simt->getObject("stride2d_mult")) {
      result->simt.stride2dLoad = parseStride2DMult(
          s2->getObject("load"), {1.048, 1.774, 1.421, 1.275});
      result->simt.stride2dStore = parseStride2DMult(
          s2->getObject("store"), {0.975, 0.546, 0.471, 0.555});
    }
  }
  if (const auto *ap = simt->getObject("align_param")) {
    parseFixedArray(ap, "mask_store_c", result->simt.alignParam.maskStoreC);
    result->simt.alignParam.maskStore1BDynC =
        getNumOr(ap, "mask_store_1b_dyn_c", 1.15);
    parseFixedArray(ap, "mask_load_c", result->simt.alignParam.maskLoadC);
    parseFixedArray(ap, "ptr_store_c", result->simt.alignParam.ptrStoreC);
    parseFixedArray(ap, "ptr_load_c", result->simt.alignParam.ptrLoadC);
    result->simt.alignParam.ptrLoadLatencyHotNs =
        getNumOr(ap, "ptr_load_latency_hot_ns", 108.0);
    result->simt.alignParam.ptrLoadLatencyColdNs =
        getNumOr(ap, "ptr_load_latency_cold_ns", 350.0);
    parseFixedArray(ap, "ptr_load_hide_c",
                    result->simt.alignParam.ptrLoadHideC);
    result->simt.alignParam.ptrLoadCl32Scale =
        getNumOr(ap, "ptr_load_cl32_scale", 0.50);
    result->simt.alignParam.ptrLoadCl64Scale =
        getNumOr(ap, "ptr_load_cl64_scale", 0.66);
    result->simt.alignParam.loopSbLog2fSlope =
        getNumOr(ap, "loop_sb_log2f_slope", 0.0);
    result->simt.alignParam.lowWarpW1Scale = getNumOr(
        ap, "low_warp_w1_scale", getNumOr(ap, "mask_store_w1_scale", 0.77));
    result->simt.alignParam.lowWarpW2Scale = getNumOr(
        ap, "low_warp_w2_scale", getNumOr(ap, "mask_store_w2_scale", 0.84));
    parseFixedArray(ap, "mask_load_w1_c", result->simt.alignParam.maskLoadW1C);
    parseFixedArray(ap, "mask_load_w2_c", result->simt.alignParam.maskLoadW2C);
    result->simt.alignParam.maskLoadW4_4BC =
        getNumOr(ap, "mask_load_w4_4b_c", 0.14);
    result->simt.alignParam.storeLoopFloorOverlapNs =
        getNumOr(ap, "store_loop_floor_overlap_ns", 32.0);
    result->simt.alignParam.storeLoopFloorMaxBytes =
        getNumOr(ap, "store_loop_floor_max_bytes", 1024.0);
  }
  if (const auto *m = simt->getObject("multi")) {
    result->simt.loadAlphaLowI = getNumOr(m, "load_alpha_low_i", 0.13);
    result->simt.loadAlphaHighI = getNumOr(m, "load_alpha_high_i", 0.39);
    result->simt.loadAlphaHighINl4 = getNumOr(m, "load_alpha_high_i_nl4", 0.50);
    result->simt.loadAlphaW64Spill = getNumOr(m, "load_alpha_w64_spill", 1.03);
    result->simt.storeSusScale = getNumOr(m, "store_sus_scale", 1.0);
    result->simt.w64MultiStoreSpillPerOp =
        getNumOr(m, "w64_multi_store_spill_per_op", 0.14);
    result->simt.w64IndepSpillMult = getNumOr(m, "w64_indep_spill_mult", 0.90);
    result->simt.depStoreWeight = getNumOr(m, "dep_store_weight", 0.92);
    result->simt.indepOverlapLeak = getNumOr(m, "indep_overlap_leak", 0.35);
  }
  if (const auto *lp = simt->getObject("loop")) {
    if (result->useWParametric) {
      const auto *ec = lp->getObject("eta_carry_param");
      if (!parseFixedArray(ec, "cold", result->simt.etaCarryParam[0]) ||
          !parseFixedArray(ec, "hot", result->simt.etaCarryParam[1]))
        return fail("simt.loop.eta_carry_param");
      if (const auto *rd = lp->getObject("red_delta_param")) {
        result->simt.redDeltaParam.floorNs = getNumOr(rd, "floor_ns", 142.0);
        result->simt.redDeltaParam.slopeWNs = getNumOr(rd, "slope_w_ns", 11.7);
      }
    } else {
      if (!parseDoubleArray(*lp, "eta_W", result->simt.etaW) ||
          !parseDoubleArray(*lp, "eta_I", result->simt.etaI))
        return fail("simt.loop.eta_grid");
      const auto *ec = lp->getObject("eta_carry");
      const auto *rd = lp->getObject("red_delta");
      if (!ec || !rd || !ec->getObject("cold") || !ec->getObject("hot") ||
          !rd->getObject("cold") || !rd->getObject("hot"))
        return fail("simt.loop.tables");
      if (!parseGrid2D(*ec->getObject("cold"), result->simt.etaW,
                       result->simt.etaI, result->simt.etaCarry[0]) ||
          !parseGrid2D(*ec->getObject("hot"), result->simt.etaW,
                       result->simt.etaI, result->simt.etaCarry[1]) ||
          !parseGrid2D(*rd->getObject("cold"), result->simt.etaW,
                       result->simt.etaI, result->simt.redDelta[0]) ||
          !parseGrid2D(*rd->getObject("hot"), result->simt.etaW,
                       result->simt.etaI, result->simt.redDelta[1]))
        return fail("simt.loop.grids");
    }
    result->simt.aCarryScale = getNumOr(lp, "a_carry_scale", 1.15);
    result->simt.redANs = getNumOr(lp, "red_a_ns", 120.0);
    result->simt.dynMaskBBoost = getNumOr(lp, "dyn_mask_b_boost", 1.12);
    if (const auto *l2d = lp->getArray("loop_2d_mult_by_W");
        l2d && l2d->size() == 3) {
      for (size_t i = 0; i < 3; ++i)
        if (auto n = (*l2d)[i].getAsNumber())
          result->simt.loop2dMultByW[i] = *n;
    }
    result->simt.multiLd2MultLowW = getNumOr(lp, "multi_ld2_mult_lowW", 1.112);
    result->simt.multiLd4MultLowW = getNumOr(lp, "multi_ld4_mult_lowW", 3.842);
    result->simt.multiLd2MultMidW = getNumOr(lp, "multi_ld2_mult_midW", 1.631);
    result->simt.multiLd4MultMidW = getNumOr(lp, "multi_ld4_mult_midW", 4.053);
    result->simt.multiLdSlopeW64 = getNumOr(lp, "multi_ld_slope_w64", 1.051);
    result->simt.multiLd4MultW64 = getNumOr(lp, "multi_ld4_mult_w64", 8.854);
    result->simt.spillSlopeMidW = getNumOr(lp, "spill_slope_midW", 1.35);
    result->simt.spillSlopeHiW = getNumOr(lp, "spill_slope_hiW", 0.55);
    result->simt.smallCopySub4BBase =
        getNumOr(lp, "small_copy_sub4b_base", 0.35);
    result->simt.smallCopySub4BSlope =
        getNumOr(lp, "small_copy_sub4b_slope", 0.52);
    result->simt.lowWHighICopyFp32NsPerI =
        getNumOr(lp, "low_w_high_i_copy_fp32_ns_per_i", 44.5);
    result->simt.lowWHighICopyFp16NsPerI =
        getNumOr(lp, "low_w_high_i_copy_fp16_ns_per_i", 54.0);
  }

  // ---- Roofline ----
  auto parseRoofline = [](const llvm::json::Object *obj,
                          ContiguousMemoryParameters::RooflineModeParams &dst) {
    if (!obj)
      return;
    dst.bwReadGbs = getNumOr(obj, "bw_read_gbs", dst.bwReadGbs);
    dst.bwWriteGbs = getNumOr(obj, "bw_write_gbs", dst.bwWriteGbs);
    dst.bwRwGbs = getNumOr(obj, "bw_rw_gbs", dst.bwRwGbs);
    dst.bwL2WriteGbs = getNumOr(obj, "bw_l2_write_gbs", dst.bwL2WriteGbs);
    dst.bwL2HotAggGbs = getNumOr(obj, "bw_l2_hot_agg_gbs", dst.bwL2HotAggGbs);
    dst.bwLargeReadGbs = getNumOr(obj, "bw_large_read_gbs", dst.bwLargeReadGbs);
    dst.bwEff4k = getNumOr(obj, "bw_eff_4k", dst.bwEff4k);
    dst.bwEff4kMultiWave =
        getNumOr(obj, "bw_eff_4k_multiwave", dst.bwEff4kMultiWave);
    dst.bwEff16k = getNumOr(obj, "bw_eff_16k", dst.bwEff16k);
    dst.singleShotBwEff =
        getNumOr(obj, "single_shot_bw_eff", dst.singleShotBwEff);
    dst.topoStepG4Large =
        getNumOr(obj, "topo_step_g4_large", dst.topoStepG4Large);
    dst.smoothP = getNumOr(obj, "smooth_p", dst.smoothP);
  };
  if (const auto *rf = root->getObject("roofline")) {
    parseRoofline(rf->getObject("simd"), result->rooflineSimd);
    parseRoofline(rf->getObject("simt"), result->rooflineSimt);
  }
  if (const auto *sb = root->getObject("sb")) {
    result->sb.loopLog2fSlope4k = getNumOr(sb, "loop_log2f_slope_4k", -0.075);
    result->sb.loopLog2fSlope4kProd =
        getNumOr(sb, "loop_log2f_slope_4k_prod", 0.12);
    result->sb.loopLog2fSlope16k = getNumOr(sb, "loop_log2f_slope_16k", 0.11);
    result->sb.loopLog2fSlope16kProd =
        getNumOr(sb, "loop_log2f_slope_16k_prod", 0.025);
    result->sb.loopLog2fSlope32k = getNumOr(sb, "loop_log2f_slope_32k", 0.015);
    result->sb.straightLineLog2fSlope =
        getNumOr(sb, "straight_line_log2f_slope", 0.18);
  }
  if (const auto *dm = root->getObject("discrete_mask")) {
    auto &d = result->discreteMask;
    d.simdLoadVselNsPer1kElem = getNumOr(dm, "simd_load_vsel_ns_per_1k_elem",
                                         d.simdLoadVselNsPer1kElem);
    d.simdStoreRmwColdLatNs =
        getNumOr(dm, "simd_store_rmw_cold_lat_ns", d.simdStoreRmwColdLatNs);
    d.simdStoreRmwColdNsPerKB = getNumOr(dm, "simd_store_rmw_cold_ns_per_kb",
                                         d.simdStoreRmwColdNsPerKB);
    d.simdStoreRmwHotLatNs =
        getNumOr(dm, "simd_store_rmw_hot_lat_ns", d.simdStoreRmwHotLatNs);
    d.simdStoreRmwHotNsPerKB =
        getNumOr(dm, "simd_store_rmw_hot_ns_per_kb", d.simdStoreRmwHotNsPerKB);
    parseFixedArray(dm, "simt_load_cold_ns_per_act_ept",
                    d.simtLoadColdNsPerActEpt);
    d.simtLoadHotFloorNs =
        getNumOr(dm, "simt_load_hot_floor_ns", d.simtLoadHotFloorNs);
    d.simtLoadHotBaseNs =
        getNumOr(dm, "simt_load_hot_base_ns", d.simtLoadHotBaseNs);
    d.simtLoadHotActELoNs =
        getNumOr(dm, "simt_load_hot_act_e_lo_ns", d.simtLoadHotActELoNs);
    d.simtLoadHotActEHiNs =
        getNumOr(dm, "simt_load_hot_act_e_hi_ns", d.simtLoadHotActEHiNs);
    d.simtLoadHotL128OverSqrtWNs = getNumOr(
        dm, "simt_load_hot_l128_over_sqrtw_ns", d.simtLoadHotL128OverSqrtWNs);
    d.simtLoadHotCongAt56 =
        getNumOr(dm, "simt_load_hot_cong_at56", d.simtLoadHotCongAt56);
  }
  result->redFirstWaveRampNs = getNumOr(root, "red_first_wave_ramp_ns", 1800.0);
  return result;
}

bool ContiguousMemoryCostModel::isStageEligible(
    const LogicalStage &stage, const StageResourceCycles &existingResources) {
  if (stage.features.hasAtomicMemory || !stage.workload.atomicWorkloads.empty())
    return false;
  if (stage.features.hasDot || stage.workload.dotOperations > 0.0 ||
      stage.workload.dotFlops > 0.0)
    return false;
  if (existingResources.rowwiseReductionGroupBody > 0.0 ||
      existingResources.multiResultReductionGroupBody > 0.0 ||
      existingResources.gridStridePrefixScanBody > 0.0 ||
      existingResources.recurrenceGroupCriticalPath > 0.0 ||
      existingResources.stridedMemoryClaimed)
    return false;
  // A partial transfer fit leaves the loop schedule with the recurrence.
  if (stage.costModelKind == StageCostModelKind::LoopCarriedRecurrence &&
      !stage.features.hasIndirectMemory &&
      (stage.features.loopBackedgeCount > 1 ||
       stage.workload.loopBackedges > 1.0))
    return false;
  const bool hasRank2PlusAccess = llvm::any_of(
      stage.workload.memoryAccesses,
      [](const StageMemoryAccess &a) { return a.effectiveRank() >= 2; });
  const bool hasMaskedRank2PlusAccess = llvm::any_of(
      stage.workload.memoryAccesses, [](const StageMemoryAccess &a) {
        return a.effectiveRank() >= 2 && a.masked;
      });
  if (hasMaskedRank2PlusAccess &&
      (existingResources.irregularMaskedTileFloor > 0.0 ||
       existingResources.irregularPhysicalMaterialization > 0.0 ||
       existingResources.irregularTailMaterialization > 0.0))
    return false;
  if (hasRank2PlusAccess &&
      stage.costModelKind == StageCostModelKind::RowwiseReduction &&
      stage.features.hasLoop)
    return false;
  if (stage.costModelKind == StageCostModelKind::PrefixScan)
    return false;
  const bool hasStridedAccess = llvm::any_of(
      stage.workload.memoryAccesses, [](const StageMemoryAccess &a) {
        if (a.count <= 0.0 || a.shape.empty() || a.elementBits <= 0)
          return false;
        const auto lc = a.layoutClass();
        return lc == StageMemoryAccess::LayoutClass::StridedShort ||
               lc == StageMemoryAccess::LayoutClass::StridedWide;
      });
  if (hasStridedAccess)
    return false;
  return true;
}

bool ContiguousMemoryCostModel::isAccessEligible(
    const StageMemoryAccess &access, const StageModeProfile &profile) {
  if (access.count <= 0.0 || access.shape.empty() || access.elementBits <= 0)
    return false;
  if (access.addressDependsOnLoadedIndex ||
      access.addressHasNonAffineTensorComputation ||
      access.addressHasTensorControlFlowSelection)
    return false;
  if (access.fromDotAccumulator)
    return false;
  // Preserve specialized SIMD FP16 2D masked RMW residual when applicable.
  if (access.store && access.masked && access.elementBits == 16 &&
      access.maskedStoreHasMatchingLoadDependency &&
      access.effectiveRank() == 2 && access.hasStaticLayout() &&
      access.hasUnitInnerStride() && access.activeElementRatio < 1.0 - 1.0e-9 &&
      !profile.maskedLoadStoreRmwResidualCyclesByRowBytesAndActiveRows.empty())
    return false;

  if (access.isFlatContiguous())
    return true;
  if (access.isRuntimeRowContiguous())
    return true;
  return false;
}

ContiguousOpDesc
ContiguousMemoryCostModel::describeOp(const StageMemoryAccess &access) {
  ContiguousOpDesc desc;
  desc.isStore = access.store;
  int64_t elements = 1;
  for (int64_t dim : access.shape)
    elements *= std::max<int64_t>(1, dim);
  const int64_t elemBytes = std::max<int64_t>(1, (access.elementBits + 7) / 8);
  desc.blockBytes = elements * elemBytes;
  const double ratio = std::clamp(access.activeElementRatio, 0.0, 1.0);
  desc.bytes =
      std::max<int64_t>(1, static_cast<int64_t>(std::llround(
                               static_cast<double>(desc.blockBytes) * ratio)));
  desc.elementBits = access.elementBits;
  desc.isFloat = access.isFloatElement;
  desc.isBf16 = access.isBf16Element;
  desc.hasMaskOther = access.hasMaskOther;
  desc.isDiscreteMask = access.isDiscreteMask;
  desc.basePointerId = access.basePointerId;
  desc.simtPtrVecBytes = std::clamp<int64_t>(access.simtPtrVecBytes, 1, 16);
  desc.simtMaskVecBytes = std::clamp<int64_t>(access.simtMaskVecBytes, 1, 16);
  const int64_t rowBytes = access.isRuntimeRowContiguous()
                               ? access.provenContiguousElements() * elemBytes
                               : access.rowBytes();
  // Only flag narrow rows when simtOpAlignPenaltyNs does not already
  // account for vectorization below 8B.
  desc.isStride2D = !access.isFlatContiguous() && access.effectiveRank() >= 2 &&
                    rowBytes > 0 && rowBytes < 128 &&
                    desc.blockBytes / rowBytes >= 8 &&
                    std::min(desc.simtPtrVecBytes, desc.simtMaskVecBytes) >= 8;
  desc.depOnLoad = access.store ? access.storeDependsOnLoad : false;
  desc.count = access.count;

  if (!access.masked) {
    desc.maskKind = ContiguousMaskKind::None;
  } else if (access.isDynamicMask) {
    desc.maskKind = (ratio < 1.0 - 1.0e-9) ? ContiguousMaskKind::DynPart
                                           : ContiguousMaskKind::DynAllTrue;
  } else {
    desc.maskKind = (ratio < 1.0 - 1.0e-9) ? ContiguousMaskKind::StatPart
                                           : ContiguousMaskKind::None;
  }
  return desc;
}

bool ContiguousMemoryCostModel::inferIsCold(int64_t workingSetBytes) {
  // Align with upstream resident_direct_memory threshold (64 MiB):
  // working sets <= 64 MiB stay resident in Ascend 950PR's ~128 MiB L2 cache
  // (hot), while working sets > 64 MiB evict and stream from HBM (cold).
  constexpr int64_t kL2ResidentLimitBytes = 64LL * 1024 * 1024;
  return workingSetBytes > kL2ResidentLimitBytes;
}

ContiguousMemoryCostModel::EvalResult
ContiguousMemoryCostModel::evaluateStageOps(
    const ContiguousMemoryParameters &params, StageMode mode,
    llvm::ArrayRef<ContiguousOpDesc> rawOps, int64_t logicalPrograms,
    int64_t physicalCores, int64_t baseWarps, int64_t superblockFactor,
    int64_t iterations, bool isLoop, bool hasReduction, bool isCold,
    bool productionAutoBlockify, bool multiWaveHint) {
  EvalResult out;
  if (rawOps.empty())
    return out;

  // Expand count multiplicities into concrete op instances (cap to avoid
  // pathological huge counts).
  llvm::SmallVector<ContiguousOpDesc, 16> loads;
  llvm::SmallVector<ContiguousOpDesc, 16> stores;
  for (const auto &op : rawOps) {
    const int64_t mult = std::clamp<int64_t>(
        static_cast<int64_t>(std::llround(op.count)), 1, 64);
    for (int64_t i = 0; i < mult; ++i) {
      if (op.isStore)
        stores.push_back(op);
      else
        loads.push_back(op);
    }
  }
  if (loads.empty() && stores.empty())
    return out;

  const int64_t factor =
      (mode == StageMode::SIMT) ? std::max<int64_t>(1, superblockFactor) : 1;
  const int64_t wBase = std::max<int64_t>(1, baseWarps);
  const double rEff =
      static_cast<double>((mode == StageMode::SIMT) ? (wBase * factor) : wBase);
  const int64_t gLogical = std::max<int64_t>(1, logicalPrograms);
  const int64_t pCores = std::max<int64_t>(1, physicalCores);
  const int64_t gPhys = (gLogical + factor - 1) / factor;
  const int64_t gAct = std::min(gPhys, pCores);
  const int64_t fullWaves = gPhys / pCores;
  const int64_t remCores = gPhys % pCores;
  const int64_t kIters = std::max<int64_t>(1, iterations);
  const bool isMultiWave = multiWaveHint || (gPhys >= 2 * pCores);

  auto effectiveOpBytes = [&](const ContiguousOpDesc &op) -> double {
    if (op.isDiscreteMask) {
      if (mode == StageMode::SIMD)
        return static_cast<double>(op.blockBytes);
      if (!op.isStore) {
        const double ratio = static_cast<double>(op.bytes) /
                             std::max(1.0, static_cast<double>(op.blockBytes));
        const double maskFrac = std::min(1.0, ratio * 2.0);
        return static_cast<double>(op.blockBytes) * (0.25 + 0.75 * maskFrac);
      }
    }
    return static_cast<double>(op.bytes);
  };
  const auto &dm = params.discreteMask;
  auto simdDiscreteLoadVselNs = [&](const ContiguousOpDesc &l) -> double {
    if (!l.isDiscreteMask)
      return 0.0;
    const int64_t eb = std::max<int64_t>(1, (l.elementBits + 7) / 8);
    const double elems =
        static_cast<double>(l.blockBytes * factor) / static_cast<double>(eb);
    return dm.simdLoadVselNsPer1kElem * (elems / 1024.0);
  };
  auto simtDiscreteLoadHotNs = [&](const ContiguousOpDesc &l,
                                   int64_t ga) -> double {
    const int64_t eb = std::max<int64_t>(1, (l.elementBits + 7) / 8);
    const double ratio = static_cast<double>(std::max<int64_t>(1, l.bytes)) /
                         std::max(1.0, static_cast<double>(l.blockBytes));
    const double actE =
        static_cast<double>(std::max<int64_t>(1, l.bytes) * factor) /
        (static_cast<double>(eb) * 32.0 * std::max(1.0, rEff));
    const double l128 =
        std::ceil(static_cast<double>(l.blockBytes * factor) / 128.0);
    const double l128Eff = l128 * (0.50 + 0.50 * std::min(1.0, 2.0 * ratio));
    const double baseNs =
        std::max(dm.simtLoadHotFloorNs,
                 dm.simtLoadHotBaseNs + dm.simtLoadHotActELoNs * actE +
                     dm.simtLoadHotActEHiNs * std::max(0.0, actE - 16.0) +
                     dm.simtLoadHotL128OverSqrtWNs * l128Eff /
                         std::sqrt(std::max(1.0, rEff)));
    const double cong =
        1.0 +
        dm.simtLoadHotCongAt56 *
            std::min(1.0,
                     static_cast<double>(std::max<int64_t>(0, ga - 1)) / 55.0);
    return baseNs * cong;
  };
  auto simdDiscreteStoreRmwNs = [&](const ContiguousOpDesc &s) -> double {
    const double payKB = static_cast<double>(s.blockBytes * factor) / 1024.0;
    return isCold
               ? (dm.simdStoreRmwColdLatNs + dm.simdStoreRmwColdNsPerKB * payKB)
               : (dm.simdStoreRmwHotLatNs + dm.simdStoreRmwHotNsPerKB * payKB);
  };

  double rBytesCore = 0.0, wBytesCore = 0.0, maxOpBytesCore = 0.0;
  for (const auto &l : loads) {
    rBytesCore += effectiveOpBytes(l) * static_cast<double>(factor);
    maxOpBytesCore =
        std::max(maxOpBytesCore, static_cast<double>(l.blockBytes) *
                                     static_cast<double>(factor));
  }
  for (const auto &s : stores) {
    wBytesCore += effectiveOpBytes(s) * static_cast<double>(factor);
    maxOpBytesCore =
        std::max(maxOpBytesCore, static_cast<double>(s.blockBytes) *
                                     static_cast<double>(factor));
  }

  double alignCoreNs = 0.0;
  if (mode == StageMode::SIMT) {
    for (const auto &l : loads)
      alignCoreNs += simtOpAlignPenaltyNs(params, l, wBase, rEff, isCold);
    for (const auto &s : stores)
      alignCoreNs += simtOpAlignPenaltyNs(params, s, wBase, rEff, isCold);
    alignCoreNs *= static_cast<double>(factor);
  }

  auto hasSamePtrStore = [&]() {
    std::map<uint64_t, int> grpCounts;
    for (const auto &s : stores)
      if (s.basePointerId != 0)
        grpCounts[s.basePointerId]++;
    for (const auto &[id, cnt] : grpCounts)
      if (cnt >= 2)
        return true;
    return false;
  };

  // ---- Loop Stage (Layer 3 + 4 + 5) ----
  if (isLoop) {
    const bool isStoreOnly = loads.empty();
    const bool sameP = hasSamePtrStore();
    double mainBytes = 0.0;
    double nlEff = 0.0, nsEff = 0.0;
    std::string dtype = "fp32";
    bool s2d = false;
    bool hasDyn = false, dynPart = false, hasOther = false;
    ContiguousMaskKind mainMask = ContiguousMaskKind::None;

    double a1 = 0.0, b1 = 0.0;
    double bCore = 0.0;
    bool hasStore = false;
    const bool isLongLoop = (kIters >= 12);

    if (isStoreOnly) {
      const auto *mainS = &stores.front();
      double sumS = 0.0;
      bool anyDiscreteStore = false;
      double discreteStoreRmwNs = 0.0;
      for (const auto &s : stores) {
        const double sb = effectiveOpBytes(s);
        sumS += sb;
        if (sb > effectiveOpBytes(*mainS))
          mainS = &s;
        hasDyn |= isDynMaskKind(s.maskKind);
        s2d |= s.isStride2D;
        if (s.isDiscreteMask) {
          anyDiscreteStore = true;
          discreteStoreRmwNs += simdDiscreteStoreRmwNs(s);
        }
      }
      mainBytes = effectiveOpBytes(*mainS);
      nsEff = std::max(1.0, sumS / std::max(1.0, mainBytes));
      dtype = dtypeNameFromOp(*mainS);
      mainMask = hasDyn ? ContiguousMaskKind::DynAllTrue : mainS->maskKind;
      bCore = mainBytes * static_cast<double>(factor);
      if (mode == StageMode::SIMD && anyDiscreteStore) {
        a1 = 180.0;
        b1 = discreteStoreRmwNs;
      } else {
        const auto ab =
            loopABG1(params, mode, /*isStoreOnly=*/true,
                     /*hasStore=*/false, bCore, rEff, isCold, nlEff, nsEff,
                     sameP, dtype, s2d, mainMask, productionAutoBlockify,
                     hasReduction, hasDyn, dynPart, hasOther, isLongLoop);
        a1 = ab.first;
        b1 = ab.second;
      }
    } else {
      const auto *mainL = &loads.front();
      double sumL = 0.0, sumS = 0.0;
      double simdDiscVselNs = 0.0;
      bool anySimdDiscStore = false;
      double simdDiscStoreRmwNs = 0.0;
      for (const auto &l : loads) {
        const double lb = effectiveOpBytes(l);
        sumL += lb;
        if (lb > effectiveOpBytes(*mainL))
          mainL = &l;
        if (l.isDiscreteMask) {
          if (mode == StageMode::SIMT)
            hasDyn = true;
          else
            simdDiscVselNs += simdDiscreteLoadVselNs(l);
        } else {
          hasDyn |= isDynMaskKind(l.maskKind);
          if (l.maskKind != ContiguousMaskKind::None)
            hasOther |= l.hasMaskOther;
          if (l.maskKind == ContiguousMaskKind::DynPart)
            dynPart = true;
        }
        s2d |= l.isStride2D;
      }
      bool anyStoreDep = false;
      for (const auto &s : stores) {
        sumS += effectiveOpBytes(s);
        if (!s.isDiscreteMask)
          hasDyn |= isDynMaskKind(s.maskKind);
        else if (mode == StageMode::SIMD) {
          anySimdDiscStore = true;
          simdDiscStoreRmwNs += simdDiscreteStoreRmwNs(s);
        }
        anyStoreDep |= s.depOnLoad;
      }
      mainBytes = effectiveOpBytes(*mainL);
      nlEff = std::max(1.0, sumL / std::max(1.0, mainBytes));
      nsEff = stores.empty() ? 0.0 : (sumS / std::max(1.0, mainBytes));
      dtype = dtypeNameFromOp(*mainL);
      mainMask = hasDyn ? (dynPart ? ContiguousMaskKind::DynPart
                                   : ContiguousMaskKind::DynAllTrue)
                        : (mainL->isDiscreteMask ? ContiguousMaskKind::None
                                                 : mainL->maskKind);

      bCore = mainBytes * static_cast<double>(factor);
      hasStore = !stores.empty();
      if (mode == StageMode::SIMT && !isCold && !hasStore &&
          mainL->isDiscreteMask) {
        double sumDiscNs = 0.0;
        for (const auto &l : loads) {
          double ns = simtDiscreteLoadHotNs(l, gAct);
          // Compile-time W*F register-cap spill for discrete-mask SIMT Load
          // (regsPerTile = packed acc bpt/4 + active elements ept*ratio).
          if (factor > 1) {
            const int64_t eb = std::max<int64_t>(1, (l.elementBits + 7) / 8);
            const double bpt = static_cast<double>(l.blockBytes) /
                               (32.0 * static_cast<double>(wBase));
            const double actE =
                static_cast<double>(std::max<int64_t>(1, l.bytes)) /
                (static_cast<double>(eb) * 32.0 * static_cast<double>(wBase));
            const double estRegs = 32.0 + 2.0 * (bpt / 4.0 + actE);
            const double capRegs = 1024.0 / std::max(1.0, rEff);
            if (estRegs > capRegs) {
              const double over = (estRegs - capRegs) / capRegs;
              ns *= (1.0 + 0.65 * over);
            }
          }
          sumDiscNs += ns;
        }
        a1 = 120.0;
        b1 = sumDiscNs;
      } else if (hasStore && !anyStoreDep && !hasReduction) {
        // Independent load + store loop (store does not depend on load).
        const auto abLd =
            loopABG1(params, mode, false, false, bCore, rEff, isCold, nlEff,
                     0.0, false, dtype, s2d, mainMask, productionAutoBlockify,
                     false, hasDyn, dynPart, hasOther, isLongLoop);
        const auto abSt =
            (mode == StageMode::SIMD && anySimdDiscStore)
                ? std::make_pair(180.0, simdDiscStoreRmwNs)
                : loopABG1(params, mode, true, false, bCore, rEff, isCold, 0.0,
                           nsEff, sameP, dtype, s2d, mainMask,
                           productionAutoBlockify, false, hasDyn, dynPart,
                           hasOther, isLongLoop);
        if (mode == StageMode::SIMT && rEff >= 64.0) {
          b1 = (abLd.second + abSt.second) * 0.90;
          a1 = abLd.first + abSt.first * 0.50;
        } else {
          const double leak = (mode == StageMode::SIMD) ? 0.15 : 0.30;
          b1 = std::max(abLd.second, abSt.second) +
               leak * std::min(abLd.second, abSt.second);
          a1 = std::max(abLd.first, abSt.first) +
               0.30 * std::min(abLd.first, abSt.first);
        }
      } else {
        const auto ab =
            loopABG1(params, mode, false, hasStore && !anySimdDiscStore, bCore,
                     rEff, isCold, nlEff, nsEff, sameP, dtype, s2d, mainMask,
                     productionAutoBlockify, hasReduction, hasDyn, dynPart,
                     hasOther, isLongLoop);
        a1 = ab.first;
        b1 = ab.second + (anySimdDiscStore ? simdDiscStoreRmwNs : 0.0);
      }
      if (mode == StageMode::SIMD && simdDiscVselNs > 0.0)
        b1 += simdDiscVselNs;
    }

    const double rB = isStoreOnly ? 0.0 : std::max(1.0, nlEff) * bCore;
    const double wB =
        (hasStore || isStoreOnly) ? std::max(1.0, nsEff) * bCore : 0.0;
    const double chipW =
        static_cast<double>(gPhys) * static_cast<double>(kIters) * wB;

    const bool hasSimtAlign = (mode == StageMode::SIMT && alignCoreNs > 0.0);
    const double loopSbMultVal =
        (mode == StageMode::SIMT && factor > 1)
            ? sbLoopMult(params, factor, bCore, isCold, isStoreOnly,
                         productionAutoBlockify, hasReduction)
            : 1.0;
    const double alignSbMultVal =
        (hasSimtAlign && factor > 1)
            ? (1.0 + params.simt.alignParam.loopSbLog2fSlope *
                         std::log2(static_cast<double>(factor)))
            : 1.0;
    const double a1Eff = hasSimtAlign ? (a1 * loopSbMultVal) : a1;
    double effAlignCoreNs = alignCoreNs * alignSbMultVal;
    if (hasSimtAlign && isStoreOnly &&
        bCore <= params.simt.alignParam.storeLoopFloorMaxBytes &&
        params.simt.alignParam.storeLoopFloorOverlapNs > 0.0) {
      // Small-block store-only loops (<=1KB) hit the ~32 ns/iter fixed control
      // floor in b1; scalarized store issue overlaps with that floor.
      const double overlapNs = std::min(
          b1 * loopSbMultVal, params.simt.alignParam.storeLoopFloorOverlapNs);
      effAlignCoreNs = std::max(0.0, effAlignCoreNs - overlapNs);
    }
    const double b1Eff =
        hasSimtAlign ? (b1 * loopSbMultVal + effAlignCoreNs) : b1;

    auto evalLoopStartup = [&](int64_t ga) {
      if (ga <= 1)
        return a1Eff;
      // Pipeline fill/drain startup latency does not transfer extra bytes
      // beyond the kIters loop body iterations.
      return a1Eff *
             (isCold ? 1.0 : (1.0 + 0.001 * static_cast<double>(ga - 1)));
    };
    auto evalLoopBody = [&](int64_t ga) {
      const double bW =
          oneWaveRoofline(params, mode, b1Eff, ga, rB, wB, true, isCold, chipW,
                          rEff, bCore, isMultiWave);
      return bW * static_cast<double>(kIters);
    };

    double winNs = evalLoopStartup(gAct) + evalLoopBody(gAct);
    double totNs = 0.0;
    if (gPhys <= pCores) {
      totNs = winNs;
    } else if (!isCold && productionAutoBlockify) {
      totNs = evalLoopStartup(pCores) +
              static_cast<double>(fullWaves) * evalLoopBody(pCores) +
              (remCores > 0 ? evalLoopBody(remCores) : 0.0);
    } else {
      totNs =
          static_cast<double>(fullWaves) *
              (evalLoopStartup(pCores) + evalLoopBody(pCores)) +
          (remCores > 0 ? (evalLoopStartup(remCores) + evalLoopBody(remCores))
                        : 0.0);
    }
    if (isCold && hasReduction && stores.empty() && gPhys >= 48 &&
        kIters >= 8 && bCore <= 8192.0 && params.redFirstWaveRampNs > 0.0) {
      totNs += params.redFirstWaveRampNs;
      if (gPhys <= pCores)
        winNs += params.redFirstWaveRampNs;
    }
    if (!hasSimtAlign && mode == StageMode::SIMT && factor > 1) {
      winNs *= loopSbMultVal;
      totNs *= loopSbMultVal;
    }
    out.waveWindowCycles = winNs;
    out.totalCycles = totNs;
    return out;
  }

  // ---- Straight-Line Stage (Layer 1 + 2 + 4 + 5 + 6) ----
  double t1 = 0.0;
  if (mode == StageMode::SIMD) {
    const auto &m = params.simd;
    double tLd = 0.0;
    if (!loads.empty()) {
      tLd = simdSingle(params, false, rBytesCore, isCold) +
            static_cast<double>(loads.size() - 1) * m.deltaLoadNs;
      for (const auto &l : loads) {
        if (l.isDiscreteMask) {
          tLd += simdDiscreteLoadVselNs(l);
        } else if (l.hasMaskOther &&
                   (l.maskKind == ContiguousMaskKind::StatPart ||
                    l.maskKind == ContiguousMaskKind::DynPart)) {
          tLd += evalSimdMaskFill(params, static_cast<double>(l.blockBytes) *
                                              static_cast<double>(factor));
        }
      }
    }
    double tSt = 0.0;
    if (!stores.empty()) {
      std::map<uint64_t, llvm::SmallVector<double, 4>> groups;
      double diffBytes = 0.0;
      int64_t diffCnt = 0;
      for (const auto &s : stores) {
        if (s.isDiscreteMask) {
          tSt += simdDiscreteStoreRmwNs(s);
          continue;
        }
        const double sb =
            static_cast<double>(s.bytes) * static_cast<double>(factor);
        if (s.basePointerId == 0) {
          diffBytes += sb;
          ++diffCnt;
        } else {
          groups[s.basePointerId].push_back(sb);
        }
      }
      for (const auto &[gid, blist] : groups) {
        if (blist.size() == 1) {
          diffBytes += blist.front();
          ++diffCnt;
        } else {
          double sumSingle = 0.0;
          for (double sb : blist)
            sumSingle += simdSingle(params, true, sb, isCold);
          tSt += sumSingle * m.samePtrScale;
        }
      }
      if (diffCnt > 0) {
        tSt += simdSingle(params, true, diffBytes, isCold) +
               static_cast<double>(diffCnt - 1) * m.deltaStoreDiffNs;
      }
    }
    bool dep = false;
    for (const auto &s : stores)
      dep |= s.depOnLoad;
    if (!loads.empty() && !stores.empty()) {
      t1 = dep ? (tLd + tSt * m.depStoreWeight)
               : (std::max(tLd, tSt) + m.indepOverlapLeak * std::min(tLd, tSt));
    } else {
      t1 = tLd + tSt;
    }
    const double chipW = static_cast<double>(gPhys) * wBytesCore;
    auto evalWave = [&](int64_t ga) {
      return oneWaveRoofline(params, StageMode::SIMD, t1, ga, rBytesCore,
                             wBytesCore, false, isCold, chipW, rEff,
                             maxOpBytesCore, isMultiWave);
    };
    out.waveWindowCycles = evalWave(gAct);
    out.totalCycles = (gPhys <= pCores)
                          ? out.waveWindowCycles
                          : (static_cast<double>(fullWaves) * evalWave(pCores) +
                             (remCores > 0 ? evalWave(remCores) : 0.0));
    return out;
  }

  // SIMT straight-line
  const auto &m = params.simt;
  auto simtEffBytes = [](const ContiguousOpDesc &op) -> double {
    if (op.isDiscreteMask && !op.isStore) {
      const double ratio = static_cast<double>(op.bytes) /
                           std::max(1.0, static_cast<double>(op.blockBytes));
      const double maskFrac = std::min(1.0, ratio * 2.0);
      return static_cast<double>(op.blockBytes) * (0.25 + 0.75 * maskFrac);
    }
    // A complementary pair has a known joint bound even with dynamic masks.
    return (op.maskKind == ContiguousMaskKind::StatPart ||
            op.splitComplementaryRows)
               ? static_cast<double>(op.bytes)
               : static_cast<double>(op.blockBytes);
  };
  bool anyStride2D = false;
  for (const auto &l : loads)
    anyStride2D |= l.isStride2D;
  for (const auto &s : stores)
    anyStride2D |= s.isStride2D;
  // Tiny (<512B) tiles only activate ceil(bytes/128) warps rather than all
  // rEff.
  const double effR =
      (maxOpBytesCore < 512.0)
          ? std::min(rEff, std::max(1.0, std::ceil(maxOpBytesCore / 128.0)))
          : rEff;
  double tLd = 0.0;
  if (!loads.empty()) {
    const auto *mainL = &loads.front();
    double sumBlockB = 0.0;
    for (const auto &l : loads) {
      const double lb = simtEffBytes(l);
      sumBlockB += lb;
      if (lb > simtEffBytes(*mainL))
        mainL = &l;
    }
    const double mainLB = simtEffBytes(*mainL);
    const double bMain = mainLB * static_cast<double>(factor);
    const double iMain = std::max(1.0, bMain / (128.0 * effR));
    const double t1L = simtSingle(params, SimtOpKind::Load, effR, iMain, isCold,
                                  isDynMaskKind(mainL->maskKind),
                                  dtypeNameFromOp(*mainL), mainL->isStride2D);
    const double nlEff = sumBlockB / std::max(1.0, mainLB);
    int64_t nSmall = 0;
    for (const auto &l : loads)
      if (simtEffBytes(l) < 0.25 * mainLB)
        ++nSmall;
    if (nlEff <= 1.05) {
      tLd = t1L + static_cast<double>(nSmall) * 20.0;
    } else {
      double alpha = m.loadAlphaLowI;
      if (effR >= 64.0 && iMain >= 4.0)
        alpha = m.loadAlphaW64Spill;
      else if (iMain >= 8.0 && effR <= 8.0 && nlEff >= 3.0)
        alpha = m.loadAlphaHighINl4;
      else if (iMain >= 8.0)
        alpha = m.loadAlphaHighI;
      tLd = t1L * (1.0 + alpha * (nlEff - 1.0)) +
            static_cast<double>(nSmall) * 20.0;
    }
  }

  bool dep = false;
  for (const auto &s : stores)
    dep |= s.depOnLoad;

  double tSt = 0.0;
  if (!stores.empty()) {
    llvm::SmallVector<ContiguousOpDesc, 8> sSorted(stores.begin(),
                                                   stores.end());
    std::stable_sort(sSorted.begin(), sSorted.end(),
                     [&](const ContiguousOpDesc &a, const ContiguousOpDesc &b) {
                       return simtEffBytes(a) > simtEffBytes(b);
                     });
    const auto &s0 = sSorted.front();
    const double b0 = simtEffBytes(s0) * static_cast<double>(factor);
    const double i0 = std::max(1.0, b0 / (128.0 * effR));
    const double tComp0 = simtSingle(params, SimtOpKind::StoreComp, effR, i0,
                                     isCold, isDynMaskKind(s0.maskKind),
                                     dtypeNameFromOp(s0), s0.isStride2D);
    const double tSus0 = simtSingle(params, SimtOpKind::StoreSus, effR, i0,
                                    isCold, isDynMaskKind(s0.maskKind),
                                    dtypeNameFromOp(s0), s0.isStride2D);
    // Small-I final store drain overlaps partially with kernel epilogue;
    // large-I (>=8) is drain/bandwidth bound.
    double drainW = 1.0;
    if (!loads.empty() && dep) {
      drainW = (i0 <= 2.0)
                   ? 0.55
                   : ((i0 >= 8.0) ? 1.0 : (0.55 + 0.45 * (i0 - 2.0) / 6.0));
    }
    tSt = tSus0 + drainW * std::max(0.0, tComp0 - tSus0);
    int64_t nsBig = 1;
    for (size_t idx = 1; idx < sSorted.size(); ++idx) {
      const auto &si = sSorted[idx];
      const double bi = simtEffBytes(si) * static_cast<double>(factor);
      if (bi < 0.25 * b0) {
        tSt += 25.0;
      } else {
        ++nsBig;
        const double ii = std::max(1.0, bi / (128.0 * effR));
        tSt += simtSingle(params, SimtOpKind::StoreSus, effR, ii, isCold,
                          isDynMaskKind(si.maskKind), dtypeNameFromOp(si),
                          si.isStride2D) *
               m.storeSusScale;
      }
    }
    if (effR >= 64.0 && i0 >= 4.0 && nsBig >= 2)
      tSt *= (1.0 + m.w64MultiStoreSpillPerOp * static_cast<double>(nsBig - 1));
  }

  if (!loads.empty() && !stores.empty()) {
    const double iRef = std::max(1.0, maxOpBytesCore / (128.0 * effR));
    if (effR >= 64.0 && iRef >= 4.0 && !dep)
      t1 = (tLd + tSt) * m.w64IndepSpillMult;
    else if (dep)
      t1 = tLd + tSt * m.depStoreWeight;
    else
      t1 = std::max(tLd, tSt) + m.indepOverlapLeak * std::min(tLd, tSt);
  } else {
    t1 = tLd + tSt;
  }

  const bool hasSimtAlign = (alignCoreNs > 0.0);
  const double sbSlMult =
      (factor > 1 && isCold && params.sb.straightLineLog2fSlope > 0.0)
          ? (1.0 + params.sb.straightLineLog2fSlope *
                       std::log2(static_cast<double>(factor)))
          : 1.0;
  const double t1Eff = hasSimtAlign ? (t1 * sbSlMult + alignCoreNs) : t1;
  const double chipW = static_cast<double>(gPhys) * wBytesCore;
  auto evalWave = [&](int64_t ga) {
    return oneWaveRoofline(params, StageMode::SIMT, t1Eff, ga, rBytesCore,
                           wBytesCore, false, isCold, chipW, effR,
                           maxOpBytesCore, isMultiWave, anyStride2D);
  };
  out.waveWindowCycles = evalWave(gAct);
  out.totalCycles = (gPhys <= pCores)
                        ? out.waveWindowCycles
                        : (static_cast<double>(fullWaves) * evalWave(pCores) +
                           (remCores > 0 ? evalWave(remCores) : 0.0));
  if (!hasSimtAlign && sbSlMult != 1.0) {
    out.waveWindowCycles *= sbSlMult;
    out.totalCycles *= sbSlMult;
  }
  return out;
}
