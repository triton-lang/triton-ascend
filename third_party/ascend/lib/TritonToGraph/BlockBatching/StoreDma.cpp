// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

namespace mlir::triton::cfg {
namespace {
Value stripBridge(Value value) {
  while (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast->getNumOperands() != 1 || cast->getNumResults() != 1)
      break;
    value = cast.getOperand(0);
  }
  return value;
}

// A RegBase memory plan can alternate between multiple statically allocated
// UB tiles. Every possible base must meet the transfer alignment.
bool alignedAllocation(Value value, unsigned &budget) {
  if (!budget)
    return false;
  --budget;
  value = stripBridge(value);
  if (auto select = value.getDefiningOp<LLVM::SelectOp>())
    return alignedAllocation(select.getTrueValue(), budget) &&
           alignedAllocation(select.getFalseValue(), budget);
  if (auto base = value.getDefiningOp<memref::ExtractStridedMetadataOp>())
    return value == base.getBaseBuffer() &&
           alignedAllocation(base.getSource(), budget);
  if (auto cast = value.getDefiningOp<hivm::PointerCastOp>()) {
    APInt address;
    return cast->getNumOperands() == 1 &&
           matchPattern(cast->getOperand(0), m_ConstantInt(&address)) &&
           address.countr_zero() >= 5;
  }
  return false;
}

memref::ReinterpretCastOp descriptor(Value value) {
  while (auto cast = value.getDefiningOp<memref::CastOp>())
    value = cast.getSource();
  return value.getDefiningOp<memref::ReinterpretCastOp>();
}

bool directStore(func::CallOp call, int64_t fields,
                 std::optional<int64_t> pitch, Value pitchArg,
                 int64_t groupSize, int64_t &ubPitchBytes) {
  if (call.getNumOperands() != 3 || !matchPattern(call.getOperand(2), m_Zero()))
    return false;
  auto ub = descriptor(call.getOperand(0));
  auto gm = descriptor(call.getOperand(1));
  if (!ub || !gm || !ub.getType().getElementType().isF32() ||
      !gm.getType().getElementType().isF32() ||
      ub.getType().getMemorySpace() !=
          hivm::AddressSpaceAttr::get(call.getContext(),
                                      hivm::AddressSpace::UB) ||
      gm.getType().getMemorySpace() !=
          hivm::AddressSpaceAttr::get(call.getContext(),
                                      hivm::AddressSpace::GM))
    return false;
  auto src = ub.getMixedStrides(), dst = gm.getMixedStrides();
  if (src.empty() || src.size() != dst.size() ||
      getConstantIntValue(src.back()) != 1 ||
      getConstantIntValue(dst.back()) != 1)
    return false;
  auto offset = getConstantIntValue(ub.getMixedOffsets().front());
  unsigned budget = 64;
  if (!offset || *offset % 8 || !alignedAllocation(ub.getSource(), budget))
    return false;

  if (src.size() == 1) {
    auto size = getConstantIntValue(ub.getMixedSizes().front());
    ubPitchBytes = 0;
    return call.getCallee() == "store_ubuf_to_gm_1d_float" && size &&
           *size == fields * groupSize &&
           ub.getMixedSizes() == gm.getMixedSizes();
  }
  if (src.size() != 2 || call.getCallee() != "store_ubuf_to_gm_2d_float" ||
      ub.getMixedSizes() != gm.getMixedSizes() ||
      getConstantIntValue(ub.getMixedSizes()[1]) != fields)
    return false;
  auto ubPitch = getConstantIntValue(src.front());
  if (!ubPitch || *ubPitch < fields || (*ubPitch - fields) / 8 > UINT16_MAX ||
      (*ubPitch != fields && *ubPitch % 8))
    return false;
  ubPitchBytes = *ubPitch * 4;
  if (pitch)
    return getConstantIntValue(dst.front()) == pitch;
  if (auto value = dyn_cast<Value>(dst.front())) {
    Value stride = stripBridge(value);
    if (auto ext = stride.getDefiningOp<LLVM::SExtOp>())
      stride = ext.getArg();
    return stride == pitchArg;
  }
  return false;
}

// Follow only the address-bearing results. A second store, a scalar write or
// an unknown use of the same output cannot be covered by a different DMA call.
bool checkOutput(Value output, int64_t fields, std::optional<int64_t> pitch,
                 Value pitchArg, int64_t groupSize, int64_t &ubPitchBytes) {
  SmallVector<Value> pending{output};
  llvm::DenseSet<Value> seen;
  bool found = false;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *op = use.getOwner();
      if (auto metadata = dyn_cast<memref::ExtractStridedMetadataOp>(op)) {
        pending.push_back(metadata.getBaseBuffer());
      } else if (isa<memref::CastOp, memref::ReinterpretCastOp>(op) &&
                 use.getOperandNumber() == 0) {
        pending.push_back(op->getResult(0));
      } else if (auto call = dyn_cast<func::CallOp>(op);
                 !found && call && use.getOperandNumber() == 1 &&
                 directStore(call, fields, pitch, pitchArg, groupSize,
                             ubPitchBytes)) {
        found = true;
      } else {
        return false;
      }
    }
  }
  return found;
}
} // namespace

std::optional<std::string>
describeBatchStoreDma(const BatchRewriteWorkspace &workspace,
                      ArrayRef<std::pair<Operation *, unsigned>> packedStores,
                      int axis) {
  llvm::json::Array records;
  for (auto [op, width] : packedStores) {
    auto it = workspace.sourceIDsByOp().find(op);
    if (it == workspace.sourceIDsByOp().end())
      return std::nullopt;
    const auto &fact = workspace.facts->access(it->second);
    unsigned budget = 256;
    auto form =
        BatchAffineForm::fromExpr(fact.byteOffset, budget, kBatchLayoutLeaves,
                                  BatchAffineForm::Profile::Parameter, axis);
    if (!form || fact.deviceAddress)
      return std::nullopt;
    auto row = form->terms[{BatchExpr::Program, axis, 0}].divide(fact.bytes);
    if (!row)
      return std::nullopt;
    llvm::json::Object record{{"root", fact.root}, {"fields", width}};
    // For a varying row the original write guard proves non-overlap and
    // positive pitch. A signed i32 pitch in FP32 elements fits A5's
    // 40-bit byte stride for every launch reusing this binary.
    if (row->parameters.empty()) {
      if (row->constant < width ||
          row->constant > ((int64_t(1) << 40) - 1) / fact.bytes)
        return std::nullopt;
      record["pitch"] = row->constant;
    } else {
      if (row->constant != 0 || row->parameters.size() != 1)
        return std::nullopt;
      auto [atom, scale] = *row->parameters.begin();
      auto [kind, arg, bits] = atom;
      if (kind != BatchExpr::Argument || scale != 1 || bits > 32)
        return std::nullopt;
      record["pitch_arg"] = arg;
    }
    records.push_back(std::move(record));
  }
  return llvm::formatv("{0}", llvm::json::Value(std::move(records))).str();
}

std::string inspectBatchStoreDma(llvm::StringRef path, llvm::StringRef records,
                                 int64_t factor) {
  if (factor < 2 || factor > 64)
    return {};
  MLIRContext context;
  context.allowUnregisteredDialects();
  context.loadDialect<arith::ArithDialect, cf::ControlFlowDialect,
                      func::FuncDialect, hivm::HIVMDialect, LLVM::LLVMDialect,
                      memref::MemRefDialect, scf::SCFDialect,
                      vector::VectorDialect>();
  ScopedDiagnosticHandler diagnostics(&context,
                                      [](Diagnostic &) { return success(); });
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return {};
  // The standalone A5 compiler also emits the older DLTI map spelling.
  // Normalize only the delimiter of its device spec for the host MLIR reader.
  std::string assembly = (*buffer)->getBuffer().str();
  constexpr llvm::StringLiteral oldSpec =
      "#dlti.target_system_spec<\"NPU\" : #hacc.target_device_spec<";
  if (auto pos = assembly.find(oldSpec.str()); pos != std::string::npos)
    assembly[pos + oldSpec.find(':')] = '=';
  auto module =
      parseSourceString<ModuleOp>(assembly, ParserConfig(&context, false));
  auto decoded = llvm::json::parse(records);
  if (!decoded) {
    llvm::consumeError(decoded.takeError());
    return {};
  }
  if (!module || !decoded->getAsArray() || decoded->getAsArray()->empty())
    return {};
  func::FuncOp entry;
  for (auto fn : module->getOps<func::FuncOp>())
    if (fn->hasAttr("hacc.entry")) {
      if (entry)
        return {};
      entry = fn;
    }
  if (!entry || entry.isExternal())
    return {};
  unsigned hidden = 0;
  while (hidden < entry.getNumArguments() &&
         entry.getArgAttr(hidden, "hacc.arg_type"))
    ++hidden;
  auto arg = [&](int64_t index) -> Value {
    return index >= 0 && uint64_t(index) < entry.getNumArguments() - hidden
               ? entry.getArgument(hidden + index)
               : Value();
  };
  llvm::json::Array transfers;
  for (const auto &value : *decoded->getAsArray()) {
    int64_t ubPitchBytes = 0;
    const auto *record = value.getAsObject();
    if (!record)
      return {};
    auto root = record->getInteger("root"),
         fields = record->getInteger("fields");
    auto pitch = record->getInteger("pitch"),
         parameter = record->getInteger("pitch_arg");
    if (!root || !arg(*root) || !fields || *fields < 2 || *fields > 8 ||
        bool(pitch) == bool(parameter) ||
        (pitch && (*pitch < *fields || *pitch >= (int64_t(1) << 38))) ||
        (parameter &&
         (!arg(*parameter) || !arg(*parameter).getType().isInteger(32))) ||
        !checkOutput(arg(*root), *fields, pitch,
                     parameter ? arg(*parameter) : Value(), factor,
                     ubPitchBytes))
      return {};
    llvm::json::Object transfer(*record);
    transfer["dma_rank"] = ubPitchBytes ? 2 : 1;
    transfer["ub_base_alignment_bytes"] = 32;
    transfer["inner_stride_bytes"] = 4;
    if (ubPitchBytes) {
      transfer["ub_pitch_bytes"] = ubPitchBytes;
      if (pitch)
        transfer["gm_pitch_bytes"] = *pitch * 4;
    }
    transfers.push_back(std::move(transfer));
  }
  return llvm::formatv("{0}", llvm::json::Value(std::move(transfers))).str();
}
} // namespace mlir::triton::cfg
