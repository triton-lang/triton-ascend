//===-- TritonAscendDialect.td - dialect op definitions -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_ASCEND_DIALECT
#define TRITON_ASCEND_DIALECT

include "mlir/IR/OpBase.td"

def TritonAscend_Dialect : Dialect {
  let name = "ascend";
  let cppNamespace = "::mlir::triton::ascend";
  let summary = "The TritonAscend dialect in Triton.";

  let description = [{
    TritonAscend is a dialect for representing operations on Ascend NPUs.
  }];

  let dependentDialects = [
    "mlir::LLVM::LLVMDialect",
    "triton::TritonDialect",
  ];

  let extraClassDeclaration = [{}];

  // LLVM 24 defaults `useStrictPropertiesInAssemblyFormat` to 1, which rejects
  // ops whose custom assemblyFormat does not bind every inherent attribute or
  // include `prop-dict`. Keep the pre-24 attr-dict behavior so the existing IR
  // text format and .mlir tests stay unchanged.
  let useStrictPropertiesInAssemblyFormat = 0;
}

#endif // TRITON_ASCEND_DIALECT
