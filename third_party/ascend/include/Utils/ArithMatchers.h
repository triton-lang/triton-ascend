/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#ifndef TRITON_ASCEND_UTILS_ARITH_MATCHERS_H
#define TRITON_ASCEND_UTILS_ARITH_MATCHERS_H

#include "mlir/Dialect/Arith/IR/Arith.h"

#include <optional>

namespace mlir::triton {

struct ExpandedRemSI {
  arith::DivSIOp div;
  arith::MulIOp mul;
};

// Match x - (x / d) * d with either multiplication order. Consumers decide
// whether the matched operations can be analyzed or rewritten.
inline std::optional<ExpandedRemSI> matchExpandedRemSI(arith::SubIOp sub) {
  auto mul = sub.getRhs().getDefiningOp<arith::MulIOp>();
  if (!mul)
    return std::nullopt;

  for (unsigned i : {0u, 1u}) {
    auto div = mul->getOperand(i).getDefiningOp<arith::DivSIOp>();
    if (div && div.getLhs() == sub.getLhs() &&
        div.getRhs() == mul->getOperand(1 - i))
      return ExpandedRemSI{div, mul};
  }
  return std::nullopt;
}

} // namespace mlir::triton

#endif // TRITON_ASCEND_UTILS_ARITH_MATCHERS_H
