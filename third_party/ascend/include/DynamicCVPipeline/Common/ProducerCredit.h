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
// entries is malformed: an entry silently ignored gives a schedule the user
// did not ask for.
struct ProducerCreditOverrides {
  ProducerCreditMap credits;
  bool failed = false;
  std::string error;
};

// Add the credit of an edge to the overrides. The credit must be positive: a
// credit of zero would block the producer of the edge forever.
inline bool addProducerCredit(ProducerCreditMap &out, int producerId,
                              int consumerId, int credit, std::string &error) {
  if (credit <= 0) {
    error = "the producer credit of the edge " + std::to_string(producerId) +
            " -> " + std::to_string(consumerId) + " must be positive";
    return false;
  }
  out[{producerId, consumerId}] = credit;
  return true;
}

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
    if (!addProducerCredit(out, values[0], values[1], values[2], error))
      return false;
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
    if (!addProducerCredit(out, values[0], values[1], values[2], error))
      return false;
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

  // The attribute of the function has the priority over the attribute of the
  // module.
  ArrayAttr attr = nullptr;
  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    attr = funcOp->getAttrOfType<ArrayAttr>(kProducerCredit);
    if (attr)
      break;
  }
  if (!attr)
    attr = module->getAttrOfType<ArrayAttr>(kProducerCredit);

  if (attr && !parseProducerCreditAttr(attr, result.credits, result.error)) {
    result.failed = true;
  }
  return result;
}

} // namespace CVPipeline
} // namespace mlir

#endif
