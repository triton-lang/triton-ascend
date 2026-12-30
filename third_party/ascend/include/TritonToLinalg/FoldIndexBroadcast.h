#ifndef TRITON_TO_LINALG_FOLD_INDEX_BROADCAST_H
#define TRITON_TO_LINALG_FOLD_INDEX_BROADCAST_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::triton {

void foldIndexBroadcast(ModuleOp module);

} // namespace mlir::triton

#endif // TRITON_TO_LINALG_FOLD_INDEX_BROADCAST_H
