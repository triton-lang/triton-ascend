#ifndef TRITON_BUFFER_OPT_BUFFER_OPTIMIZATIONS_H
#define TRITON_BUFFER_OPT_BUFFER_OPTIMIZATIONS_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::triton::bufferopt {

void foldIndexBroadcast(ModuleOp module);
void coalesceGroupedRowCopies(ModuleOp module);

} // namespace mlir::triton::bufferopt

#endif // TRITON_BUFFER_OPT_BUFFER_OPTIMIZATIONS_H
