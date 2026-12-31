// RUN: triton-opt %s --triton-memory-access --verify-each --split-input-file | FileCheck %s --check-prefix=SIMD --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each --split-input-file | FileCheck %s --check-prefix=MIX --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --verify-each --split-input-file | FileCheck %s --check-prefix=END --implicit-check-not='!tt.ptr'

// The first load supplies the addresses of the second. Inactive lanes may
// have out-of-range indices. Their load and store must both stay guarded.
// SIMD-LABEL: tt.func public @guarded_indirect(
// SIMD-SAME: %[[IP:[^:]+]]: memref<?xi32>{{[^,]*}}, %[[SRC:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[DST:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[MASK:[^:]+]]: tensor<4xi1>, %[[OTHER:[^:]+]]: tensor<4xf32>
// SIMD: %[[VIEW:.*]] = memref.reinterpret_cast %[[IP]]
// SIMD: memref.copy %[[VIEW]], %[[INDICES:[^ ]+]]
// SIMD: %[[IDX:.*]] = bufferization.to_tensor %[[INDICES]]
// SIMD: %[[WIDE:.*]] = arith.extsi %[[IDX]]
// SIMD-NOT: memref.load %[[SRC]]
// SIMD: scf.for %[[I:[^ ]+]] =
// SIMD: %[[PRED:.*]] = tensor.extract %[[MASK]][%[[I]]]
// SIMD: %[[OFF:.*]] = tensor.extract %[[WIDE]][%[[I]]]
// SIMD: %[[ADDR:.*]] = arith.index_cast %[[OFF]]
// SIMD: %[[VAL:.*]] = scf.if %[[PRED]]
// SIMD-NEXT: %[[READVIEW:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [%[[ADDR]]], sizes: [1]
// SIMD-NEXT: %[[READ:.*]] = memref.load %[[READVIEW]]
// SIMD-NEXT: scf.yield %[[READ]]
// SIMD-NEXT: } else {
// SIMD-NEXT: %[[FILL:.*]] = tensor.extract %[[OTHER]][%[[I]]]
// SIMD-NEXT: scf.yield %[[FILL]]
// SIMD: memref.store %[[VAL]], %[[BUF:.*]][%[[I]]]
// SIMD: %[[DATA:.*]] = bufferization.to_tensor %[[BUF]]
// SIMD-NOT: memref.store {{.*}}, %[[DST]]
// SIMD: scf.for %[[J:[^ ]+]] =
// SIMD: %[[WRITE:.*]] = tensor.extract %[[MASK]][%[[J]]]
// SIMD: %[[OFF2:.*]] = tensor.extract %[[WIDE]][%[[J]]]
// SIMD: %[[ADDR2:.*]] = arith.index_cast %[[OFF2]]
// SIMD: scf.if %[[WRITE]]
// SIMD-NEXT: %[[LANE:.*]] = tensor.extract %[[DATA]][%[[J]]]
// SIMD: %[[WRITEVIEW:.*]] = memref.reinterpret_cast %[[DST]] to offset: [%[[ADDR2]]], sizes: [1]
// SIMD: memref.store %[[LANE]], %[[STAGING:[a-zA-Z0-9_]+]][
// SIMD-NEXT: memref.copy %[[STAGING]], %[[WRITEVIEW]]
// MIX-LABEL: tt.func public @guarded_indirect(
// MIX-SAME: %{{[^:]+}}: memref<?xi32>{{[^,]*}}, %[[SRC:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[DST:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[MASK:[^:]+]]: tensor<4xi1>, %[[OTHER:[^:]+]]: tensor<4xf32>
// MIX: memref.copy
// MIX: %[[V:.*]] = func.call @triton_indirect_load(%[[SRC]], %[[IDX:[^,]+]], %[[MASK]], %[[OTHER]])
// MIX: func.call @triton_indirect_store(%[[DST]], %[[IDX]], %[[V]], %[[MASK]])
// END-LABEL: func.func @guarded_indirect
// END: return
tt.func public @guarded_indirect(%indices: !tt.ptr<i32>, %src: !tt.ptr<f32>,
                                %dst: !tt.ptr<f32>, %mask: tensor<4xi1>,
                                %other: tensor<4xf32>) {
  %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %ib = tt.splat %indices : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %ip = tt.addptr %ib, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
  %idx = tt.load %ip : tensor<4x!tt.ptr<i32>>
  %sb = tt.splat %src : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %sp = tt.addptr %sb, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %v = tt.load %sp, %mask, %other : tensor<4x!tt.ptr<f32>>
  %db = tt.splat %dst : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %dp = tt.addptr %db, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  tt.store %dp, %v, %mask : tensor<4x!tt.ptr<f32>>
  tt.return
}

// -----

// All lanes in this CTA target the same word. On SIMD, each iteration uses
// the word left by its predecessor. The VF returns the indivisible update.
// SIMD-LABEL: tt.func public @aliasing_atomics
// SIMD-NOT: memref.copy
// SIMD: scf.for
// SIMD: scf.if
// SIMD-NOT: memref.extract_strided_metadata
// SIMD: llvm.inttoptr
// SIMD: %[[OLD:.*]] = llvm.load volatile
// SIMD: %[[NEW:.*]] = arith.addi %[[OLD]]
// SIMD: llvm.store volatile %[[NEW]]
// SIMD: scf.yield %[[OLD]]
// MIX-LABEL: tt.func public @aliasing_atomics
// MIX: hivm.hir.custom
// MIX-SAME: operate=add
// END-LABEL: func.func @aliasing_atomics
// END: llvm.load volatile
tt.func public @aliasing_atomics(%p: !tt.ptr<i32>, %offset: i32, %mask: tensor<4xi1>) -> tensor<4xi32> {
  %address = tt.addptr %p, %offset : !tt.ptr<i32>, i32
  %ptr = tt.splat %address : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %one = arith.constant dense<1> : tensor<4xi32>
  %old = tt.atomic_rmw add, acq_rel, cta, %ptr, %one, %mask : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>, tensor<4xi1>) -> tensor<4xi32>
  tt.return %old : tensor<4xi32>
}

// -----

// An all-false predicate performs no memory access, even for a perfectly
// rectangular pointer. Only the original fill value may reach the return.
// SIMD-LABEL: tt.func public @empty_mask
// SIMD-NOT: memref.copy
// SIMD-NOT: memref.load
// SIMD: tt.return
// MIX-LABEL: tt.func public @empty_mask
// MIX: tt.return
// END-LABEL: func.func @empty_mask
// END: return
tt.func public @empty_mask(%p: !tt.ptr<f32>) -> tensor<4xf32> {
  %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %b = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %ptr = tt.addptr %b, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %off = arith.constant dense<false> : tensor<4xi1>
  %fill = arith.constant dense<-7.0> : tensor<4xf32>
  %v = tt.load %ptr, %off, %fill : tensor<4x!tt.ptr<f32>>
  tt.return %v : tensor<4xf32>
}

// -----

// A non-splat constant is still a per-lane predicate. A contiguous address
// alone cannot make the masked-off reads legal.
// SIMD-LABEL: tt.func public @constant_holes
// SIMD: %[[BITS:.*]] = arith.constant dense<[true, false, false, true]>
// SIMD-NOT: memref.copy
// SIMD: %[[BIT:.*]] = tensor.extract %[[BITS]]
// SIMD: scf.if %[[BIT]]
// SIMD: memref.load
// SIMD: } else {
// SIMD: scf.yield
// MIX-LABEL: tt.func public @constant_holes
// MIX: tt.return
// END-LABEL: func.func @constant_holes
// END: return
tt.func public @constant_holes(%p: !tt.ptr<i32>) -> tensor<4xi32> {
  %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %b = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %ptr = tt.addptr %b, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
  %mask = arith.constant dense<[true, false, false, true]> : tensor<4xi1>
  %fill = arith.constant dense<-9> : tensor<4xi32>
  %v = tt.load %ptr, %mask, %fill : tensor<4x!tt.ptr<i32>>
  tt.return %v : tensor<4xi32>
}

// -----

// Each lane returns the value observed by its own compare-exchange.
// SIMD-LABEL: tt.func public @aliasing_cas
// SIMD: %[[OLD:.*]] = llvm.load volatile
// SIMD: arith.cmpi eq, %[[OLD]]
// SIMD: arith.select
// SIMD: llvm.store volatile
// SIMD: memref.store %[[OLD]]
// MIX-LABEL: tt.func public @aliasing_cas
// MIX: hivm.hir.custom
// MIX-SAME: operate=cas
// END-LABEL: func.func @aliasing_cas
// END: llvm.load volatile
tt.func public @aliasing_cas(%p: !tt.ptr<i32>, %cmp: tensor<4xi32>, %new: tensor<4xi32>) -> tensor<4xi32> {
  %ptr = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %old = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %new : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  tt.return %old : tensor<4xi32>
}

// -----

// Unused results allow one native DMA atomic for a disjoint BF16 tile.
// SIMD-LABEL: tt.func public @unused_bf16_add
// SIMD: hivm.hir.store
// MIX-LABEL: tt.func public @unused_bf16_add
// MIX: hivm.hir.store
// END-LABEL: func.func @unused_bf16_add
// END: hivm.hir.store
tt.func public @unused_bf16_add(%p: !tt.ptr<bf16>, %v: tensor<16xbf16>) {
  %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %base = tt.splat %p : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %ptr = tt.addptr %base, %r : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %v : (tensor<16x!tt.ptr<bf16>>, tensor<16xbf16>) -> tensor<16xbf16>
  tt.return
}
