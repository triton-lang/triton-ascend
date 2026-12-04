// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -verify-each | FileCheck %s --check-prefix=LOWER --implicit-check-not=triton_indirect_load --implicit-check-not=triton_indirect_store
// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -add_dynamic_cv_pipeline="compile-on-910-95=true" -verify-each | FileCheck %s --check-prefix=PIPELINE --implicit-check-not=triton_indirect_load --implicit-check-not=triton_indirect_store

// Scalar store RMW must acquire the same scheduling guard as scalar loads,
// even when there is no packed load anywhere in the kernel.
// LOWER-LABEL: func.func @scalar_store_only
// LOWER-SAME: hivm.packed_bool_disable_subblock
// LOWER-SAME: parallel_mode = "simd"
// LOWER-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// LOWER-DAG: %[[NINE:.*]] = arith.constant 9 : index
// LOWER: %[[BASE:.*]] = arith.index_cast %{{.*}} : index to i64
// LOWER: hivm.hir.sync_block_lock
// LOWER: scf.for %[[OFFSET:[a-zA-Z0-9]+]] = %[[ZERO]] to %[[NINE]]
// LOWER: %[[LO:.*]] = arith.maxsi
// LOWER: %[[HI:.*]] = arith.minsi
// LOWER: %[[BYTEINDEX:.*]] = arith.index_cast %[[OFFSET]] : index to i64
// LOWER: %[[ONE:.*]] = arith.constant 1 : i64
// LOWER: %[[DELTA:.*]] = arith.muli %[[BYTEINDEX]], %[[ONE]] : i64
// LOWER: %[[ADDRESS:.*]] = arith.addi %[[BASE]], %[[DELTA]] : i64
// LOWER: %[[GM:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]])
// LOWER: annotation.mark %[[GM]] {address_space = #hivm.address_space<gm>}
// LOWER: %[[BYTE:.*]] = memref.reinterpret_cast %[[GM]] to offset: [0], sizes: [1], strides: [1]
// LOWER: %[[OLD:.*]] = memref.load %[[BYTE]][%{{.*}}] {disableDCache = 0 : i32}
// LOWER: %[[WIDE:.*]] = arith.extui %[[OLD]] : i8 to i32
// LOWER: %[[MERGE:.*]] = scf.for %{{[a-zA-Z0-9]+}} = %[[LO]] to %[[HI]] step %{{[a-zA-Z0-9]+}} iter_args(%[[ACC:[a-zA-Z0-9]+]] = %[[WIDE]]) -> (i32)
// LOWER-NOT: memref.load %[[BYTE]]
// LOWER-NOT: memref.store
// LOWER: memref.load %{{[a-zA-Z0-9_]+}}{{.*}}#hivm.address_space<ub>
// LOWER: %[[CLEAR:.*]] = arith.andi %[[ACC]], %{{.*}} : i32
// LOWER: %[[MERGED:.*]] = arith.ori %{{.*}}, %[[CLEAR]] : i32
// LOWER: scf.yield %[[MERGED]] : i32
// LOWER-NEXT: }
// LOWER-NEXT: %[[NEW:.*]] = arith.trunci %[[MERGE]] : i32 to i8
// LOWER-NEXT: memref.store %[[NEW]], %[[BYTE]][%{{.*}}] {disableDCache = 0 : i32}
// LOWER: hivm.hir.sync_block_unlock
// PIPELINE: module attributes {{.*}}triton_ascend.dynamic_cv_pipeline.rc = 2 : i32
// PIPELINE-LABEL: func.func @scalar_store_only
// PIPELINE-SAME: hivm.packed_bool_disable_subblock
// PIPELINE-SAME: parallel_mode = "simd"
// PIPELINE: hivm.hir.sync_block_lock
// PIPELINE: %[[POLD:.*]] = memref.load {{.*}} {disableDCache = 0 : i32}
// PIPELINE: %[[PSEED:.*]] = arith.extui %[[POLD]] : i8 to i32
// PIPELINE: %[[PMERGE:.*]] = scf.for {{.*}} iter_args(%{{[a-zA-Z0-9]+}} = %[[PSEED]]) -> (i32)
// PIPELINE: scf.yield
// PIPELINE-NEXT: }
// PIPELINE-NEXT: %[[PNEW:.*]] = arith.trunci %[[PMERGE]] : i32 to i8
// PIPELINE-NEXT: memref.store %[[PNEW]], {{.*}} {disableDCache = 0 : i32}
// PIPELINE: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @scalar_store_only(%dst: !tt.ptr<i8>, %input: tensor<64xi32>) {
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %three = arith.constant 3 : i32
    %start = tt.addptr %bits, %three : !tt.ptr<i1>, i32
    %base = tt.splat %start : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %zero = arith.constant dense<0> : tensor<64xi32>
    %keep = arith.cmpi sgt, %input, %zero : tensor<64xi32>
    tt.store %ptr, %keep {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return
  }

  // Dynamic rows include the real 67-row / row-start-64 boundary. The 3-bit
  // origin and 160-bit row pitch must retain scalar byte accesses under lock.
  // LOWER-LABEL: func.func @scalar_store_dynamic_rows
  // LOWER-SAME: hivm.packed_bool_disable_subblock
  // LOWER-SAME: parallel_mode = "simd"
  // LOWER: hivm.hir.sync_block_lock
  // LOWER: scf.for
  // LOWER: %[[FIRSTBYTE:.*]] = arith.floordivsi
  // LOWER: arith.floordivsi
  // LOWER: scf.for %{{[a-zA-Z0-9]+}} = %[[FIRSTBYTE]]
  // LOWER: %[[ROWBYTE:.*]] = memref.reinterpret_cast {{.*}} sizes: [1], strides: [1]
  // LOWER: memref.load %[[ROWBYTE]][%{{.*}}] {disableDCache = 0 : i32}
  // LOWER: scf.for {{.*}} iter_args(
  // LOWER: scf.yield
  // LOWER: memref.store {{.*}}, %[[ROWBYTE]][%{{.*}}] {disableDCache = 0 : i32}
  // LOWER: hivm.hir.pipe_barrier[<PIPE_ALL>]
  // LOWER: hivm.hir.sync_block_unlock
  // PIPELINE-LABEL: func.func @scalar_store_dynamic_rows
  // PIPELINE-SAME: hivm.packed_bool_disable_subblock
  // PIPELINE-SAME: parallel_mode = "simd"
  // PIPELINE: hivm.hir.sync_block_lock
  // PIPELINE: memref.store {{.*}} {disableDCache = 0 : i32}
  // PIPELINE: hivm.hir.sync_block_unlock
  tt.func public @scalar_store_dynamic_rows(%dst: !tt.ptr<i8>, %input: tensor<32x128xi32>, %rows: i64, %row_start: i32) {
    %nineteen = arith.constant 19 : i32
    %bytes = tt.addptr %dst, %nineteen : !tt.ptr<i8>, i32
    %bits = tt.bitcast %bytes : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %cols = arith.constant 118 : i64
    %pitch = arith.constant 160 : i64
    %one = arith.constant 1 : i64
    %three = arith.constant 3 : i32
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%pitch, %one], [%row_start, %three] {order = array<i32: 1, 0>} : <tensor<32x128xi1>>
    %zero = arith.constant dense<0> : tensor<32x128xi32>
    %keep = arith.cmpi sgt, %input, %zero : tensor<32x128xi32>
    tt.store %ptr, %keep {boundaryCheck = array<i32: 0, 1>, packed_bool} : !tt.ptr<tensor<32x128xi1>>
    tt.return
  }
}
