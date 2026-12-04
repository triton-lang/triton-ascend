//===- PackedBool.h - Packed bool storage contract
//-------------------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_TO_LINALG_PACKED_BOOL_H
#define TRITON_TO_LINALG_PACKED_BOOL_H

#include "TritonToLinalg/MemoryPointer.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <functional>
#include <optional>

namespace mlir::triton {

inline constexpr llvm::StringLiteral kPackedBoolAttr = "packed_bool";
inline constexpr llvm::StringLiteral kPackedBoolStorageAttr =
    "packed_bool_storage";

// This is queried while Python emits the access, before canonicalization can
// fold pointer casts. The contract is also copied to the resulting tt.load.
// Never mark the original i8 base globally: ordinary aliases keep byte ABI.
inline bool isPackedBoolPointer(Value pointer) {
  llvm::DenseMap<Value, bool> proven;
  llvm::DenseSet<Value> active;
  unsigned remaining = 256;
  std::function<bool(Value)> prove = [&](Value current) {
    if (!current)
      return false;
    if (auto found = proven.find(current); found != proven.end())
      return found->second;
    if (!remaining || !active.insert(current).second)
      return false;
    --remaining;
    bool packed = false;
    Operation *producer = current.getDefiningOp();
    // A join must preserve the storage ABI on both incoming paths. A mark
    // on the result cannot legalize mixing packed and byte-backed bools.
    if (auto branch = dyn_cast_or_null<scf::IfOp>(producer)) {
      auto index = cast<OpResult>(current).getResultNumber();
      packed = prove(branch.thenYield().getOperand(index)) &&
               prove(branch.elseYield().getOperand(index));
    } else if (auto select = dyn_cast_or_null<arith::SelectOp>(producer)) {
      packed = prove(select.getTrueValue()) && prove(select.getFalseValue());
    } else {
      for (Operation *user : current.getUsers())
        if (user->getName().getStringRef() == "annotation.mark" &&
            user->hasAttr(kPackedBoolAttr)) {
          packed = true;
          break;
        }
      if (!packed) {
        if (auto arg = dyn_cast<BlockArgument>(current)) {
          if (auto loop =
                  dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp()))
            if (arg.getArgNumber())
              packed = prove(loop.getInitArgs()[arg.getArgNumber() - 1]);
        } else if (auto add = dyn_cast_or_null<triton::AddPtrOp>(producer)) {
          packed = prove(add.getPtr());
        } else if (auto make =
                       dyn_cast_or_null<triton::MakeTensorPtrOp>(producer)) {
          packed = prove(make.getBase());
        } else if (auto loop = dyn_cast_or_null<scf::ForOp>(producer)) {
          packed = prove(
              loop.getInitArgs()[cast<OpResult>(current).getResultNumber()]);
        } else if (isa_and_nonnull<triton::BitcastOp, triton::SplatOp,
                                   triton::BroadcastOp, triton::ExpandDimsOp,
                                   triton::AdvanceOp, triton::ReshapeOp,
                                   triton::TransOp>(producer)) {
          packed = prove(producer->getOperand(0));
        }
      }
    }
    active.erase(current);
    proven.try_emplace(current, packed);
    return packed;
  };
  return prove(pointer);
}

LogicalResult lowerPackedBoolLoad(triton::LoadOp op,
                                  const MemoryPointerInfos &pointerInfos,
                                  ConversionPatternRewriter &rewriter);
LogicalResult lowerPackedBoolStore(triton::StoreOp op, Value value,
                                   const MemoryPointerInfos &pointerInfos,
                                   ConversionPatternRewriter &rewriter);
LogicalResult normalizePackedBoolPointerJoins(ModuleOp module);
LogicalResult validatePackedBoolContracts(ModuleOp module, bool is950);
LogicalResult finishPackedBoolContracts(ModuleOp module);

} // namespace mlir::triton
#endif
