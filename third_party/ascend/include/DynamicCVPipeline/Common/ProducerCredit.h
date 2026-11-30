/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

// The producer credit of a cross-core edge: the number of rounds the
// producer of the edge may run ahead of its consumer.
//
// The credit is the buffer depth of the edge by default. The overrides let
// the user change it without touching the IR of the kernel:
//
//   module attributes {ssbuffer.producer_credit = [[16, 6, 1]]} { ... }
//
// The triples are [producerBlockId, consumerBlockId, credit]. The block ids
// are the values of the ssbuffer.if attribute of the computation blocks.
//
// The same triples can be given in the environment variable
// TRITON_SSBUFFER_PRODUCER_CREDIT: "16,6,1;14,6,2". The environment variable
// has the highest priority, then the attribute of the function, then the
// attribute of the module.
//
// A credit larger than the number of token slots of the edge is a deadlock:
// the producer waits for a token inside its block body and the blocks behind
// it never run again. Every path validates the credit against the depth of
// the edge and fails the compilation when it is too large.

#ifndef TRITON_ADAPTER_DYNAMIC_CV_PIPELINE_COMMON_PRODUCER_CREDIT_H
#define TRITON_ADAPTER_DYNAMIC_CV_PIPELINE_COMMON_PRODUCER_CREDIT_H

#include <cstdlib>
#include <string>
#include <utility>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"

#include "ascend/include/DynamicCVPipeline/Common/Utils.h"

namespace mlir {
namespace CVPipeline {

// The environment variable holding the producer credit overrides.
inline constexpr llvm::StringLiteral kProducerCreditEnvVar =
    "TRITON_SSBUFFER_PRODUCER_CREDIT";

// The credit of every overridden edge, indexed by the ids of the producer
// and of the consumer blocks.
using ProducerCreditMap = llvm::DenseMap<std::pair<int, int>, int>;

// The result of the parsing of the overrides. `failed` is set when one of the
// entries is malformed: the compilation has to fail, an entry silently
// ignored gives a schedule the user did not ask for.
struct ProducerCreditOverrides {
  ProducerCreditMap credits;
  bool failed = false;
  std::string error;
};

// Parse a list of "producer,consumer,credit" entries separated by ';'. Every
// entry must hold three integers and the credit must be positive.
inline bool parseProducerCreditString(llvm::StringRef text,
                                      ProducerCreditMap &out,
                                      std::string &error) {
  SmallVector<llvm::StringRef> triples;
  text.split(triples, ';');
  for (llvm::StringRef triple : triples) {
    triple = triple.trim();
    if (triple.empty())
      continue;
    SmallVector<llvm::StringRef> fields;
    triple.split(fields, ',');
    if (fields.size() != 3) {
      error = ("malformed producer credit entry: " + triple).str();
      return false;
    }
    int values[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
      int value = 0;
      if (fields[i].trim().getAsInteger(10, value)) {
        error = ("malformed producer credit entry: " + triple).str();
        return false;
      }
      values[i] = value;
    }
    if (values[2] <= 0) {
      error = ("the producer credit must be positive: " + triple).str();
      return false;
    }
    out[{values[0], values[1]}] = values[2];
  }
  return true;
}

// Parse the ssbuffer.producer_credit attribute: an array of
// [producerBlockId, consumerBlockId, credit] triples.
inline bool parseProducerCreditAttr(ArrayAttr attr, ProducerCreditMap &out,
                                    std::string &error) {
  for (Attribute entry : attr) {
    auto triple = llvm::dyn_cast<ArrayAttr>(entry);
    if (!triple || triple.size() != 3) {
      error = "malformed producer credit attribute entry";
      return false;
    }
    int values[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
      auto intAttr = llvm::dyn_cast<IntegerAttr>(triple[i]);
      if (!intAttr) {
        error = "malformed producer credit attribute entry";
        return false;
      }
      values[i] = static_cast<int>(intAttr.getInt());
    }
    if (values[2] <= 0) {
      error = "the producer credit must be positive";
      return false;
    }
    out[{values[0], values[1]}] = values[2];
  }
  return true;
}

// Read the producer credit overrides of the module. The environment variable
// has the highest priority, then the attribute of the function, then the
// attribute of the module.
inline ProducerCreditOverrides getProducerCreditOverrides(ModuleOp module) {
  ProducerCreditOverrides result;

  if (const char *env = std::getenv(kProducerCreditEnvVar.data())) {
    if (!parseProducerCreditString(env, result.credits, result.error)) {
      result.failed = true;
      return result;
    }
    if (!result.credits.empty())
      return result;
  }

  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    auto attr = funcOp->getAttrOfType<ArrayAttr>(kProducerCredit);
    if (!attr)
      continue;
    if (!parseProducerCreditAttr(attr, result.credits, result.error)) {
      result.failed = true;
      return result;
    }
    return result;
  }

  auto attr = module->getAttrOfType<ArrayAttr>(kProducerCredit);
  if (attr && !parseProducerCreditAttr(attr, result.credits, result.error)) {
    result.failed = true;
  }
  return result;
}

} // namespace CVPipeline
} // namespace mlir

#endif
