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

#include "TritonToUnstructure/UnstructureConversionPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/ScopeExit.h"
#include "gtest/gtest.h"
#include <cstddef>

using namespace mlir;
using namespace mlir::triton;

namespace {
struct ReleaseProbe {
  Value watched;
  unsigned releases = 0;
};
thread_local ReleaseProbe *activeProbe = nullptr;

// Observe deallocation only in this test executable. Do not allocate, print,
// or dereference the watched Value here: its destructor has already run.
void observeRelease(void *pointer) {
  auto *probe = activeProbe;
  if (!probe || pointer != probe->watched.getAsOpaquePointer())
    return;
  ++probe->releases;
}
} // namespace

// ELF linker wrapping redirects delete calls from the linked MLIR objects;
// the actual allocator and production implementation remain unchanged.
extern "C" void __real__ZdlPv(void *) noexcept;
extern "C" void __real__ZdlPvm(void *, std::size_t) noexcept;
extern "C" void __wrap__ZdlPv(void *pointer) noexcept {
  observeRelease(pointer);
  __real__ZdlPv(pointer);
}
extern "C" void __wrap__ZdlPvm(void *pointer, std::size_t size) noexcept {
  observeRelease(pointer);
  __real__ZdlPvm(pointer, size);
}

TEST(PointerBoundaryLifetime, ReleasesReplacedArguments) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, scf::SCFDialect,
                      triton::TritonDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      tt.func @cache_lifetime(%base: !tt.ptr<i32>, %other: !tt.ptr<i32>, %n: i32) {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %p0 = tt.addptr %base, %n : !tt.ptr<i32>, i32
        // The cursor can carry an offset in place. The second slot switches
        // bases, forcing the loop and its original arguments to be replaced.
        %result:2 = scf.for %i = %zero to %n step %one
            iter_args(%p = %p0, %q = %base) -> (!tt.ptr<i32>, !tt.ptr<i32>) : i32 {
          %next = tt.addptr %p, %one : !tt.ptr<i32>, i32
          scf.yield %next, %other : !tt.ptr<i32>, !tt.ptr<i32>
        }
        tt.return
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto func = *module->getOps<triton::FuncOp>().begin();
  auto loop = *func.getBody().front().getOps<scf::ForOp>().begin();
  Value oldArg = loop.getRegionIterArgs().front();
  ReleaseProbe probe{oldArg};
  ASSERT_EQ(activeProbe, nullptr);
  {
    activeProbe = &probe;
<<<<<<< HEAD
    auto resetProbe = llvm::scope_exit([] { activeProbe = nullptr; });
    replacePtrArguments(func, cache);
=======
    auto resetProbe = llvm::make_scope_exit([] { activeProbe = nullptr; });
    ASSERT_TRUE(succeeded(replacePtrArguments(func)));
>>>>>>> upstream/main
  }

  // Do not silently pass if the linker or MLIR allocation path stops routing
  // the watched deallocation through the wrappers.
  EXPECT_EQ(probe.releases, 1u);
  auto replacement = *func.getBody().front().getOps<scf::ForOp>().begin();
  EXPECT_TRUE(replacement.getRegionIterArgs().front().getType().isInteger(64));
  EXPECT_TRUE(succeeded(verify(*module)));
}
