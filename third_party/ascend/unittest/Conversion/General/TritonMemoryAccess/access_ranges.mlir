// RUN: triton-opt %s --triton-memory-access --verify-each --split-input-file | FileCheck %s
// RUN: triton-opt %s --triton-memory-access=compile-on-910-95=true --verify-each --split-input-file | FileCheck %s --check-prefix=BATCH

// The width is the minimum legal pitch for one matrix view. Smaller,
// zero and negative pitches keep the exact row origins.
// CHECK-LABEL: tt.func public @matrix_rows
// CHECK: %[[PITCH:.*]] = arith.index_cast %arg1 : i32 to index
// CHECK: %[[OK:.*]] = arith.cmpi sge, %[[PITCH]], %c16
// CHECK: scf.if %[[OK]]
// CHECK: %[[TILE:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [16, 16], strides: [%[[PITCH]], 1]
// CHECK: memref.copy %[[TILE]], {{.*}} : memref<16x16xf16
// CHECK: } else {
// CHECK: scf.for %[[ROW:[^ ]+]] =
// CHECK: memref.subview {{.*}}[%[[ROW]], 0] [1, 16]
// CHECK: memref.copy {{.*}} : memref<1x16xf16{{.*}}> to memref<1x16xf16
// CHECK-NOT: ExtractedLoadOrStore
// CHECK-NOT: hivm.parallel_loop
// CHECK: tt.dot
// BATCH-LABEL: tt.func public @matrix_rows
// BATCH: scf.if
// BATCH: memref.copy {{.*}} : memref<16x16xf16
// BATCH: } else {
// BATCH: memref.copy {{.*}} : memref<1x16xf16
// BATCH: } {hivm.parallel_loop}
// BATCH: tt.dot
tt.func public @matrix_rows(%p: !tt.ptr<f16>, %pitch: i32, %rhs: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %s = tt.splat %pitch : i32 -> tensor<16xi32>
  %rows = arith.muli %i, %s : tensor<16xi32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
  %rr = tt.broadcast %r : tensor<16x1xi32> -> tensor<16x16xi32>
  %c = tt.expand_dims %i {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %cc = tt.broadcast %c : tensor<1x16xi32> -> tensor<16x16xi32>
  %base = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %p0 = tt.addptr %base, %rr : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
  %ptr = tt.addptr %p0, %cc : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
  %v = tt.load %ptr : tensor<16x16x!tt.ptr<f16>>
  %dot = tt.dot %v, %rhs, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  tt.return %dot : tensor<16x16xf32>
}

// -----

// An irregular row origin leaves the K stride intact. Only a unit
// stride permits a row copy. Both branches retain the K tail padding.
// CHECK-LABEL: tt.func public @matrix_inner_stride
// CHECK: %[[STEP:.*]] = arith.index_cast %arg2 : i32 to index
// CHECK: %[[UNIT:.*]] = arith.cmpi eq, %[[STEP]], %c1 : index
// CHECK: scf.if %[[UNIT]] -> (tensor<16x16xf16>)
// CHECK: memref.copy {{.*}} : memref<1x?xf16
// CHECK: arith.select {{.*}}, %arg4
// CHECK: } else {
// CHECK: scf.for {{.*}} iter_args({{.*}} = %arg4)
// CHECK: scf.for
// CHECK: memref.load
// CHECK: tensor.insert
// CHECK-NOT: memref<1x1xf16
// CHECK: tt.dot
tt.func public @matrix_inner_stride(%p: !tt.ptr<f16>, %rows: tensor<16xi32>, %stride: i32, %k: i32, %pad: tensor<16x16xf16>, %rhs: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %step = tt.splat %stride : i32 -> tensor<16xi32>
  %cols = arith.muli %i, %step : tensor<16xi32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
  %rr = tt.broadcast %r : tensor<16x1xi32> -> tensor<16x16xi32>
  %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %cc = tt.broadcast %c : tensor<1x16xi32> -> tensor<16x16xi32>
  %offset = arith.addi %rr, %cc : tensor<16x16xi32>
  %base = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %ptr = tt.addptr %base, %offset : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
  %limit = tt.splat %k : i32 -> tensor<16xi32>
  %active = arith.cmpi slt, %i, %limit : tensor<16xi32>
  %m = tt.expand_dims %active {axis = 0 : i32} : tensor<16xi1> -> tensor<1x16xi1>
  %mask = tt.broadcast %m : tensor<1x16xi1> -> tensor<16x16xi1>
  %v = tt.load %ptr, %mask, %pad : tensor<16x16x!tt.ptr<f16>>
  %dot = tt.dot %v, %rhs, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  tt.return %dot : tensor<16x16xf32>
}

// -----

// When the entire row is masked, a zero-trip DMA cannot initialize the
// Cube tile. The static row path fills a local tile in the empty branch.
// The dynamic path must reject unit stride on an empty interval and start
// the gather at the pad value.
// CHECK-LABEL: tt.func public @empty_matrix_rows
// CHECK-DAG: %[[PAD:.*]] = arith.constant dense<0.000000e+00> : tensor<16x16xf16>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[ACTIVE:.*]] = arith.cmpi sgt, %{{.*}}, %c0 : index
// CHECK: %[[A:.*]] = scf.if %[[ACTIVE]] -> (tensor<16x16xf16>)
// CHECK: memref.copy {{.*}} : memref<1x?xf16
// CHECK: } else {
// CHECK-NEXT: %[[EMPTY:.*]] = memref.alloc() : memref<16x16xf16>
// CHECK-NEXT: linalg.fill ins(%[[ZERO]] : f16) outs(%[[EMPTY]] : memref<16x16xf16>)
// CHECK-NEXT: %[[FILLED:.*]] = bufferization.to_tensor %[[EMPTY]]
// CHECK-NEXT: scf.yield %[[FILLED]] : tensor<16x16xf16>
// CHECK: %[[UNIT:.*]] = arith.cmpi eq, %{{.*}}, %c1 : index
// CHECK: %[[FAST:.*]] = arith.andi %[[UNIT]], %[[ACTIVE]]
// CHECK: %[[B:.*]] = scf.if %[[FAST]] -> (tensor<16x16xf16>)
// CHECK: memref.copy {{.*}} : memref<1x?xf16
// CHECK: } else {
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[PAD]])
// CHECK: tensor.insert
// CHECK: tt.dot %[[A]], %[[B]]
tt.func public @empty_matrix_rows(%p: !tt.ptr<f16>, %rows: tensor<16xi32>, %stride: i32, %k: i32, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
  %rr = tt.broadcast %r : tensor<16x1xi32> -> tensor<16x16xi32>
  %c = tt.expand_dims %i {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %cc = tt.broadcast %c : tensor<1x16xi32> -> tensor<16x16xi32>
  %limit = tt.splat %k : i32 -> tensor<16xi32>
  %active = arith.cmpi slt, %i, %limit : tensor<16xi32>
  %m = tt.expand_dims %active {axis = 0 : i32} : tensor<16xi1> -> tensor<1x16xi1>
  %mask = tt.broadcast %m : tensor<1x16xi1> -> tensor<16x16xi1>
  %pad = arith.constant dense<0.0> : tensor<16x16xf16>
  %base = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %aoff = arith.addi %rr, %cc : tensor<16x16xi32>
  %a = tt.addptr %base, %aoff : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
  %lhs = tt.load %a, %mask, %pad : tensor<16x16x!tt.ptr<f16>>
  %step = tt.splat %stride : i32 -> tensor<16xi32>
  %scaled = arith.muli %i, %step : tensor<16xi32>
  %col = tt.expand_dims %scaled {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %cols = tt.broadcast %col : tensor<1x16xi32> -> tensor<16x16xi32>
  %boff = arith.addi %rr, %cols : tensor<16x16xi32>
  %b = tt.addptr %base, %boff : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
  %rhs = tt.load %b, %mask, %pad : tensor<16x16x!tt.ptr<f16>>
  %dot = tt.dot %lhs, %rhs, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  tt.return %dot : tensor<16x16xf32>
}

// -----

// A lane-dependent predicate prevents a row copy. Keep the matrix rank
// even for individual elements, and never read an inactive lane.
// CHECK-LABEL: tt.func public @masked_matrix
// CHECK: scf.for
// CHECK: scf.for
// CHECK: %[[ACTIVE:.*]] = tensor.extract %arg2
// CHECK: scf.if %[[ACTIVE]]
// CHECK: memref.copy {{.*}} : memref<1x1xf16{{.*}}> to memref<1x1xf16
// CHECK-NOT: ExtractedLoadOrStore
// CHECK: tt.dot
tt.func public @masked_matrix(%p: !tt.ptr<f16>, %offsets: tensor<16x16xi32>, %mask: tensor<16x16xi1>, %rhs: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %base = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %ptr = tt.addptr %base, %offsets : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
  %v = tt.load %ptr, %mask : tensor<16x16x!tt.ptr<f16>>
  %dot = tt.dot %v, %rhs, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  tt.return %dot : tensor<16x16xf32>
}

// -----

// Three adjacent 128-element batches do not require 512-element alignment
// when the program id is extended before the multiplication.
// BATCH-LABEL: tt.func public @batch_three
// BATCH: %[[MAX:.*]] = arith.constant 9223372036854775806 : index
// BATCH: %[[LIMIT:.*]] = arith.minsi {{.*}}, %[[MAX]] : index
// BATCH: arith.addi %[[LIMIT]],
// BATCH-NOT: triton_indirect_load
// BATCH: memref.copy
// BATCH: tt.return
tt.func public @batch_three(%p: !tt.ptr<f32>, %pid: i32, %n: i64) -> tensor<384xf32> {
  %wide = arith.extsi %pid : i32 to i64
  %step = arith.constant 384 : i64
  %origin = arith.muli %wide, %step : i64
  %block = tt.splat %origin : i64 -> tensor<384xi64>
  %lane = tt.make_range {start = 0 : i32, end = 384 : i32} : tensor<384xi32>
  %i = arith.extsi %lane : tensor<384xi32> to tensor<384xi64>
  %off = arith.addi %block, %i : tensor<384xi64>
  %limit = tt.splat %n : i64 -> tensor<384xi64>
  %mask = arith.cmpi sle, %off, %limit : tensor<384xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<384x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %off : tensor<384x!tt.ptr<f32>>, tensor<384xi64>
  %v = tt.load %ptr, %mask : tensor<384x!tt.ptr<f32>>
  tt.return %v : tensor<384xf32>
}

// -----

// A 16-aligned i64 origin can still end at INT64_MAX. Its exclusive
// upper bound cannot be represented, so keep the original comparison.
// BATCH-LABEL: tt.func public @unbounded_i64
// BATCH: arith.cmpi sle
// BATCH-NOT: memref.copy
// BATCH: triton_indirect_load
// BATCH: tt.return
tt.func public @unbounded_i64(%p: !tt.ptr<f32>, %pid: i64, %n: i64) -> tensor<16xf32> {
  %step = arith.constant 16 : i64
  %origin = arith.muli %pid, %step : i64
  %block = tt.splat %origin : i64 -> tensor<16xi64>
  %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %i = arith.extsi %lane : tensor<16xi32> to tensor<16xi64>
  %off = arith.addi %block, %i : tensor<16xi64>
  %limit = tt.splat %n : i64 -> tensor<16xi64>
  %mask = arith.cmpi sle, %off, %limit : tensor<16xi64>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %off : tensor<16x!tt.ptr<f32>>, tensor<16xi64>
  %v = tt.load %ptr, %mask : tensor<16x!tt.ptr<f32>>
  tt.return %v : tensor<16xf32>
}

// -----

// A constant loop bound proves that the shifted lane mask stays contiguous.
// BATCH-LABEL: tt.func public @bounded_loop
// BATCH: scf.for
// BATCH-NOT: triton_indirect_load
// BATCH: memref.copy
// BATCH: scf.yield
tt.func public @bounded_loop(%p: !tt.ptr<f32>, %n: i32) -> tensor<16xf32> {
  %zero = arith.constant 0 : i32
  %step = arith.constant 16 : i32
  %end = arith.constant 128 : i32
  %init = arith.constant dense<0.0> : tensor<16xf32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %limit = tt.splat %n : i32 -> tensor<16xi32>
  %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %result = scf.for %i = %zero to %end step %step iter_args(%acc = %init) -> tensor<16xf32> : i32 {
    %block = tt.splat %i : i32 -> tensor<16xi32>
    %off = arith.addi %block, %lane : tensor<16xi32>
    %ptr = tt.addptr %base, %off : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %mask = arith.cmpi slt, %off, %limit : tensor<16xi32>
    %v = tt.load %ptr, %mask, %init : tensor<16x!tt.ptr<f32>>
    %sum = arith.addf %acc, %v : tensor<16xf32>
    scf.yield %sum : tensor<16xf32>
  }
  tt.return %result : tensor<16xf32>
}

// -----

// Both the lower bound and the step are multiples of 16. The last lane
// fits in i64 even when the exclusive end of the tile would not.
// BATCH-LABEL: tt.func public @aligned_loop
// BATCH: scf.for
// BATCH: %[[BOUND:.*]] = arith.maxsi
// BATCH: %[[DISTANCE:.*]] = arith.subi %[[BOUND]],
// BATCH: arith.minui %[[DISTANCE]],
// BATCH-NOT: triton_indirect_load
// BATCH: memref.copy
// BATCH: scf.yield
tt.func public @aligned_loop(%p: !tt.ptr<f32>, %start: i64, %end: i64, %n: i64) -> tensor<16xf32> {
  %step = arith.constant 16 : i64
  %begin = arith.muli %start, %step : i64
  %init = arith.constant dense<0.0> : tensor<16xf32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %limit = tt.splat %n : i64 -> tensor<16xi64>
  %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %wide = arith.extsi %lane : tensor<16xi32> to tensor<16xi64>
  %result = scf.for %i = %begin to %end step %step iter_args(%acc = %init) -> tensor<16xf32> : i64 {
    %block = tt.splat %i : i64 -> tensor<16xi64>
    %off = arith.addi %block, %wide : tensor<16xi64>
    %ptr = tt.addptr %base, %off : tensor<16x!tt.ptr<f32>>, tensor<16xi64>
    %mask = arith.cmpi slt, %off, %limit : tensor<16xi64>
    %v = tt.load %ptr, %mask, %init : tensor<16x!tt.ptr<f32>>
    %sum = arith.addf %acc, %v : tensor<16xf32>
    scf.yield %sum : tensor<16xf32>
  }
  tt.return %result : tensor<16xf32>
}

// -----

// The integer round trip of the column mask still selects a rectangle.
// Two consecutive logical rows overlap, but the selected halves are disjoint.
// BATCH-LABEL: tt.func public @masked_half_rows
// BATCH-NOT: scf.for
// BATCH: %[[SRC:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [8, 4], strides: [4, 1]
// BATCH: %[[DST:.*]] = memref.subview {{.*}}[0, 4] [8, 4] [1, 1]
// BATCH: memref.copy %[[SRC]], %[[DST]]
// BATCH-NOT: scf.for
// BATCH: %[[OUT:.*]] = memref.reinterpret_cast %arg1 {{.*}} sizes: [8, 4], strides: [4, 1]
// BATCH: %[[HALF:.*]] = tensor.extract_slice {{.*}}[0, 4] [8, 4] [1, 1]
// BATCH: bufferization.materialize_in_destination %[[HALF]] in writable %[[OUT]]
// BATCH: tt.return
tt.func public @masked_half_rows(%p: !tt.ptr<f32>, %out: !tt.ptr<f32>) -> tensor<8x8xf32> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %four = arith.constant dense<4> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %rows = arith.muli %i, %four : tensor<8xi32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %rr = tt.broadcast %r : tensor<8x1xi32> -> tensor<8x8xi32>
  %c = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %cc = tt.broadcast %c : tensor<1x8xi32> -> tensor<8x8xi32>
  %offset = arith.addi %rr, %cc : tensor<8x8xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offset : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi32>
  %pred = arith.cmpi sge, %i, %four : tensor<8xi32>
  %bits = arith.select %pred, %one, %zero : tensor<8xi1>, tensor<8xi32>
  %valid = arith.cmpi ne, %bits, %zero : tensor<8xi32>
  %expand = tt.expand_dims %valid {axis = 0 : i32} : tensor<8xi1> -> tensor<1x8xi1>
  %mask = tt.broadcast %expand : tensor<1x8xi1> -> tensor<8x8xi1>
  %v = tt.load %ptr, %mask : tensor<8x8x!tt.ptr<f32>>
  %output = tt.splat %out : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
  %dst = tt.addptr %output, %offset : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi32>
  tt.store %dst, %v, %mask : tensor<8x8x!tt.ptr<f32>>
  tt.return %v : tensor<8x8xf32>
}

// -----

// Collapse a vector expanded for broadcasting in lockstep across all
// operands of the indirect store. The mask and offsets keep their order.
// BATCH-LABEL: tt.func public @store_column_vector
// BATCH: %[[OFF:.*]] = tensor.collapse_shape {{.*}} into tensor<16xi64>
// BATCH: %[[VAL:.*]] = tensor.collapse_shape %arg2 {{.*}} into tensor<16xf32>
// BATCH: %[[MASK:.*]] = tensor.collapse_shape %arg3 {{.*}} into tensor<16xi1>
// BATCH: call @triton_indirect_store{{.*}}(%arg0, %[[OFF]], %[[VAL]], %[[MASK]])
tt.func public @store_column_vector(%p: !tt.ptr<f32>, %i: tensor<16x1xi32>, %v: tensor<16x1xf32>, %mask: tensor<16x1xi1>) {
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %i : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
  tt.store %ptr, %v, %mask : tensor<16x1x!tt.ptr<f32>>
  tt.return
}
