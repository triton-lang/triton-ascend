// RUN: triton-opt %s --triton-memory-access --verify-each --split-input-file | FileCheck %s --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --verify-each --split-input-file | FileCheck %s --check-prefix=END
// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --verify-each --split-input-file | FileCheck %s --check-prefix=END --implicit-check-not='!tt.ptr'

// Seven elements suffice for a four-lane stride-two load.
// CHECK-LABEL: tt.func public @stride_two
// CHECK: memref.reinterpret_cast {{.*}} sizes: [4], strides: [2]
// CHECK: memref.copy {{.*}} : memref<4xf32, strided<[2]>>
// END-LABEL: func.func @stride_two
// END: memref.copy
tt.func public @stride_two(%p: !tt.ptr<f32>) -> tensor<4xf32> {
  %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %two = arith.constant dense<2> : tensor<4xi32>
  %indices = arith.muli %r, %two : tensor<4xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %slots = tt.addptr %base, %indices : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %values = tt.load %slots : tensor<4x!tt.ptr<f32>>
  tt.return %values : tensor<4xf32>
}

// -----

// A physical pointer slot is one i64. The loaded address names the next GM read.
// CHECK-LABEL: tt.func public @pointer_table
// CHECK-SAME: memref<?xi64>
// CHECK: %[[ADDR:.*]] = memref.load {{.*}} : memref<?xi64>
// CHECK: hivm.hir.pointer_cast(%[[ADDR]])
// CHECK: memref.load {{.*}} : memref<?xf32>
// END-LABEL: func.func @pointer_table
// END: memref.load
tt.func public @pointer_table(%table: !tt.ptr<!tt.ptr<f32>>, %out: !tt.ptr<!tt.ptr<f32>>) -> f32 {
  %p = tt.load %table : !tt.ptr<!tt.ptr<f32>>
  tt.store %out, %p : !tt.ptr<!tt.ptr<f32>>
  %v = tt.load %p : !tt.ptr<f32>
  tt.return %v : f32
}

// -----

// CHECK-LABEL: tt.func public @contiguous_columns
// CHECK: scf.for
// CHECK: memref.subview
// CHECK: memref.copy
// END-LABEL: func.func @contiguous_columns
// END: memref.copy
tt.func public @contiguous_columns(%p: !tt.ptr<f32>, %rows: tensor<2xi32>) -> tensor<2x4xf32> {
  %col = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %c = tt.expand_dims %col {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %cols = tt.broadcast %c : tensor<1x4xi32> -> tensor<2x4xi32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %rr = tt.broadcast %r : tensor<2x1xi32> -> tensor<2x4xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
  %row_ptrs = tt.addptr %base, %rr : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %ptr = tt.addptr %row_ptrs, %cols : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %v = tt.load %ptr : tensor<2x4x!tt.ptr<f32>>
  tt.return %v : tensor<2x4xf32>
}

// -----

// Address arithmetic follows PtrAnalysis's no-overflow contract. A runtime
// origin alone needs neither a guard nor per-lane loads or stores.
// CHECK-LABEL: tt.func public @dynamic_columns
// CHECK-NOT: scf.
// CHECK: memref.reinterpret_cast {{.*}} sizes: [4], strides: [1]
// CHECK-NOT: scf.
// CHECK: memref.copy
// CHECK-NOT: scf.
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: scf.
// CHECK: tt.return
// END-LABEL: func.func @dynamic_columns
// END: memref.copy
// END: bufferization.materialize_in_destination
tt.func public @dynamic_columns(%p: !tt.ptr<f32>, %origin: i32, %value: tensor<4xf32>) -> tensor<4xf32> {
  %col = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %row = tt.splat %origin : i32 -> tensor<4xi32>
  %offset = arith.addi %row, %col : tensor<4xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %v = tt.load %ptr : tensor<4x!tt.ptr<f32>>
  tt.store %ptr, %value : tensor<4x!tt.ptr<f32>>
  tt.return %v : tensor<4xf32>
}

// -----

// Unknown divisibility follows the public bitcast contract: warn and require
// the caller to supply byte offsets divisible by four at runtime. Divide the
// complete offsets before scalarizing; no affine layout is assumed.
// CHECK-LABEL: tt.func public @widened_byte_addresses
// CHECK: %[[FOUR:.*]] = arith.constant dense<4> : tensor<8xi64>
// CHECK: %[[BYTES:.*]] = arith.extsi %arg1 : tensor<8xi32> to tensor<8xi64>
// CHECK: %[[WORDS:.*]] = arith.divsi %[[BYTES]], %[[FOUR]] : tensor<8xi64>
// CHECK: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %arg0
// CHECK: %[[ADDRESS:.*]] = arith.index_cast %[[BASE]] : index to i64
// CHECK: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]])
// CHECK: scf.for %[[LANE:[^ ]+]] =
// CHECK: %[[WORD:.*]] = tensor.extract %[[WORDS]][%[[LANE]]]
// CHECK: %[[INDEX:.*]] = arith.index_cast %[[WORD]] : i64 to index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [%[[INDEX]]], sizes: [1], strides: [1]
// CHECK: memref.load %[[VIEW]]
// END-LABEL: func.func @widened_byte_addresses
// END: memref.load
tt.func public @widened_byte_addresses(%p: !tt.ptr<i8>, %off: tensor<8xi32>) -> tensor<8xi32> {
  %base = tt.splat %p : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
  %bytes = tt.addptr %base, %off : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
  %words = tt.bitcast %bytes : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>>
  %v = tt.load %words : tensor<8x!tt.ptr<i32>>
  tt.return %v : tensor<8xi32>
}

// -----

// A dynamic stride controls DMA eligibility, independent of the origin.
// The zero stride reads one value. Negative strides keep the lane loop.
// CHECK-LABEL: tt.func public @dynamic_stride(
// CHECK: %[[STRIDE:.*]] = arith.index_cast %arg2 : i32 to index
// CHECK-NOT: arith.divui
// CHECK: %[[POS:.*]] = arith.cmpi sgt, %[[STRIDE]], %c0 : index
// CHECK-NOT: arith.divui
// CHECK: scf.if %[[POS]] -> (tensor<8xf32>)
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [8], strides: [%[[STRIDE]]]
// CHECK: memref.copy %[[VIEW]],
// CHECK: } else {
// CHECK: %[[FIRST:.*]] = memref.load
// CHECK: tt.splat %[[FIRST]]
// CHECK: %[[UNIFORM:.*]] = arith.cmpi eq, %[[STRIDE]], %c0 : index
// CHECK: %[[STOP:.*]] = arith.select %[[UNIFORM]], %c1, %c8
// CHECK: scf.for %[[I:[^ ]+]] = %c1 to %[[STOP]] step %c1
// CHECK: tensor.extract {{.*}}[%[[I]]]
// CHECK: memref.load
// CHECK: tt.return
// END-LABEL: func.func @dynamic_stride(
// END-NOT: arith.divui
// END: memref.copy
// END: memref.load
tt.func public @dynamic_stride(%p: !tt.ptr<f32>, %origin: i32, %stride: i32) -> tensor<8xf32> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %step = tt.splat %stride : i32 -> tensor<8xi32>
  %off = tt.splat %origin : i32 -> tensor<8xi32>
  %delta = arith.muli %i, %step : tensor<8xi32>
  %indices = arith.addi %off, %delta : tensor<8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %indices : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}
