// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd' --verify-each | FileCheck %s
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEMBASE

// The outer index selects a table. Only read its address after checking
// the width and the table predicate. Keep the UB subview at full rank for
// RegBase reshape propagation, including when a row loop is necessary.
// CHECK-LABEL: tt.func @masked_table(
// CHECK: %[[TILE:.*]] = memref.alloc() : memref<4x8x64xf32>
// CHECK: linalg.fill {{.*}} outs(%[[TILE]]
// CHECK: scf.for %[[Y:.*]] = %c0 to %c4 step %c1
// CHECK-NOT: scf.for
// CHECK: %[[LIVE:.*]] = arith.cmpi sgt, %[[N:.*]], %c0 : index
// CHECK-NEXT: scf.if %[[LIVE]]
// CHECK: %[[ENABLED:.*]] = tensor.extract %arg2[%[[Y]], %c0, %c0]
// CHECK-NEXT: scf.if %[[ENABLED]]
// CHECK: tensor.extract {{.*}}[%[[Y]], %c0, %c0] : tensor<4x8x64xi64>
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [1, 8, %[[N]]], strides: [1, 96, 1]
// CHECK: %[[DST:.*]] = memref.subview %[[TILE]][%[[Y]], 0, 0] [1, 8, %[[N]]] [1, 1, 1]
// CHECK: memref.copy %[[SRC]], %[[DST]] : memref<1x8x?xf32{{.*}}> to memref<1x8x?xf32
// A predicate that changes across rows must be sampled for each row.
// CHECK: scf.for %[[Y2:.*]] = %c0 to %c4 step %c1
// CHECK: scf.for %[[R:.*]] = %c0 to %c8 step %c1
// CHECK: %[[ROW:.*]] = tensor.extract %arg3[%[[Y2]], %[[R]], %c0]
// CHECK-NEXT: scf.if %[[ROW]]
// CHECK: memref.subview {{.*}}[%[[Y2]], %[[R]], 0] [1, 1, %[[N]]]
// CHECK: memref.copy {{.*}} : memref<1x1x?xf32{{.*}}> to memref<1x1x?xf32
// Short and wrapping pitches both require exact row addresses.
// CHECK-COUNT-2: memref.copy {{.*}} : memref<1x1x?xf32{{.*}}> to memref<1x1x?xf32
// A narrow row expression can also look like a disjoint whole tile.
// CHECK: memref.copy {{.*}} : memref<1x1x64xf32{{.*}}> to memref<1x1x64xf32
// An unknown i32 table index still permits a rectangular transfer.
// CHECK: memref.copy {{.*}} : memref<1x8x?xf32{{.*}}> to memref<1x8x?xf32
// CHECK: tt.return
// MEMBASE-LABEL: tt.func @masked_table(
// MEMBASE-COUNT-4: memref.copy {{.*}} : memref<?xf32{{.*}}> to memref<?xf32
// MEMBASE: memref.copy {{.*}} : memref<64xf32{{.*}}> to memref<64xf32
// MEMBASE: memref.copy {{.*}} : memref<?xf32{{.*}}> to memref<?xf32
// MEMBASE: tt.return
tt.func @masked_table(%src: !tt.ptr<f32>, %starts: tensor<4x1x1xi64>, %enabled: tensor<4x1x1xi1>, %rows: tensor<4x8x1xi1>, %n: i32, %origin: i32, %ids: tensor<4x1x1xi32>, %cond: i1) -> (tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>) {
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %pitch = arith.constant dense<96> : tensor<8xi32>
  %row = arith.muli %r, %pitch : tensor<8xi32>
  %r2 = tt.expand_dims %row {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %r3 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<1x8xi32> -> tensor<1x8x1xi32>
  %x = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %x2 = tt.expand_dims %x {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %x3 = tt.expand_dims %x2 {axis = 0 : i32} : tensor<1x64xi32> -> tensor<1x1x64xi32>
  %rb = tt.broadcast %r3 : tensor<1x8x1xi32> -> tensor<4x8x64xi32>
  %xb = tt.broadcast %x3 : tensor<1x1x64xi32> -> tensor<4x8x64xi32>
  %local = arith.addi %rb, %xb : tensor<4x8x64xi32>
  %wide = arith.extsi %local : tensor<4x8x64xi32> to tensor<4x8x64xi64>
  %origins = tt.broadcast %starts : tensor<4x1x1xi64> -> tensor<4x8x64xi64>
  %offset = arith.addi %origins, %wide : tensor<4x8x64xi64>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<4x8x64x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offset : tensor<4x8x64x!tt.ptr<f32>>, tensor<4x8x64xi64>
  %end = tt.splat %n : i32 -> tensor<1x1x64xi32>
  %valid = arith.cmpi slt, %x3, %end : tensor<1x1x64xi32>
  %cols = tt.broadcast %valid : tensor<1x1x64xi1> -> tensor<4x8x64xi1>
  %all = tt.broadcast %enabled : tensor<4x1x1xi1> -> tensor<4x8x64xi1>
  %each = tt.broadcast %rows : tensor<4x8x1xi1> -> tensor<4x8x64xi1>
  %mask = arith.andi %all, %cols : tensor<4x8x64xi1>
  %per_row = arith.andi %each, %cols : tensor<4x8x64xi1>
  %other = arith.constant dense<-7.0> : tensor<4x8x64xf32>
  %a = tt.load %ptr, %mask, %other : tensor<4x8x64x!tt.ptr<f32>>
  %b = tt.load %ptr, %per_row, %other : tensor<4x8x64x!tt.ptr<f32>>

  // The maximum dynamic width exceeds this pitch.
  %short = arith.constant dense<32> : tensor<8xi32>
  %step = arith.muli %r, %short : tensor<8xi32>
  %step2 = tt.expand_dims %step {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %step3 = tt.expand_dims %step2 {axis = 2 : i32} : tensor<1x8xi32> -> tensor<1x8x1xi32>
  %bcast = tt.broadcast %step3 : tensor<1x8x1xi32> -> tensor<4x8x64xi32>
  %overlap = arith.addi %bcast, %xb : tensor<4x8x64xi32>
  %p2 = tt.addptr %base, %overlap : tensor<4x8x64x!tt.ptr<f32>>, tensor<4x8x64xi32>
  %c = tt.load %p2, %mask, %other : tensor<4x8x64x!tt.ptr<f32>>

  // The apparent pitch is 64 but row origins wrap at i8 before widening.
  %r8 = arith.trunci %r : tensor<8xi32> to tensor<8xi8>
  %p8 = arith.constant dense<64> : tensor<8xi8>
  %wrap = arith.muli %r8, %p8 : tensor<8xi8>
  %ext = arith.extsi %wrap : tensor<8xi8> to tensor<8xi32>
  %ext2 = tt.expand_dims %ext {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %ext3 = tt.expand_dims %ext2 {axis = 2 : i32} : tensor<1x8xi32> -> tensor<1x8x1xi32>
  %extended = tt.broadcast %ext3 : tensor<1x8x1xi32> -> tensor<4x8x64xi32>
  %wrapped = arith.addi %extended, %xb : tensor<4x8x64xi32>
  %p3 = tt.addptr %base, %wrapped : tensor<4x8x64x!tt.ptr<f32>>, tensor<4x8x64xi32>
  %d = tt.load %p3, %mask, %other : tensor<4x8x64x!tt.ptr<f32>>
  // The added y*512 makes the apparent strides [512,64,1] disjoint.
  // With the i8 multiply above, row 2 still starts 128 elements before row 0.
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %bias = tt.splat %origin : i32 -> tensor<4xi32>
  %y = arith.addi %bias, %lane : tensor<4xi32>
  %c7 = arith.constant 7 : i32
  %upper = arith.minsi %n, %c7 : i32
  %limit = tt.splat %upper : i32 -> tensor<4xi32>
  %live = arith.cmpi slt, %y, %limit : tensor<4xi32>
  %m = tt.expand_dims %live {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %m3 = tt.expand_dims %m {axis = 2 : i32} : tensor<4x1xi1> -> tensor<4x1x1xi1>
  %cap = tt.broadcast %m3 : tensor<4x1x1xi1> -> tensor<4x8x64xi1>
  %step_y = arith.constant dense<512> : tensor<4xi32>
  %outer = arith.muli %lane, %step_y : tensor<4xi32>
  %y2 = tt.expand_dims %outer {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %y3 = tt.expand_dims %y2 {axis = 2 : i32} : tensor<4x1xi32> -> tensor<4x1x1xi32>
  %yb = tt.broadcast %y3 : tensor<4x1x1xi32> -> tensor<4x8x64xi32>
  // Looking through the condition alone would miss the narrow producer.
  %straight = arith.constant dense<64> : tensor<8xi32>
  %linear = arith.muli %r, %straight : tensor<8xi32>
  %selected = scf.if %cond -> (tensor<8xi32>) {
    scf.yield %ext : tensor<8xi32>
  } else {
    scf.yield %linear : tensor<8xi32>
  }
  %s2 = tt.expand_dims %selected {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %s3 = tt.expand_dims %s2 {axis = 2 : i32} : tensor<1x8xi32> -> tensor<1x8x1xi32>
  %sb = tt.broadcast %s3 : tensor<1x8x1xi32> -> tensor<4x8x64xi32>
  %combined = arith.addi %sb, %xb : tensor<4x8x64xi32>
  %narrow = arith.addi %yb, %combined : tensor<4x8x64xi32>
  %p4 = tt.addptr %base, %narrow : tensor<4x8x64x!tt.ptr<f32>>, tensor<4x8x64xi32>
  %e = tt.load %p4, %cap, %other : tensor<4x8x64x!tt.ptr<f32>>

  %step_table = arith.constant dense<768> : tensor<4x1x1xi32>
  %starts32 = arith.muli %ids, %step_table : tensor<4x1x1xi32>
  %tables = tt.broadcast %starts32 : tensor<4x1x1xi32> -> tensor<4x8x64xi32>
  %off32 = arith.addi %tables, %local : tensor<4x8x64xi32>
  %p5 = tt.addptr %base, %off32 : tensor<4x8x64x!tt.ptr<f32>>, tensor<4x8x64xi32>
  %f = tt.load %p5, %mask, %other : tensor<4x8x64x!tt.ptr<f32>>
  tt.return %a, %b, %c, %d, %e, %f : tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>, tensor<4x8x64xf32>
}

// The row mask is not necessarily a prefix. A signed wrap makes its
// leading lanes inactive, provided the signed upper bound is capped.
// CHECK-LABEL: tt.func @capped_rows(
// CHECK: arith.cmpi sgt, %arg2, %c2147483644_i32
// CHECK: %[[COUNT:.*]] = arith.minui
// CHECK: %[[START:.*]] = arith.index_cast {{.*}} : i32 to index
// CHECK: %[[NROWS:.*]] = arith.index_cast %[[COUNT]] : i32 to index
// CHECK: memref.subview {{.*}}[%[[START]], 0, 0] [%[[NROWS]], 1, 1]
// CHECK: memref.copy {{.*}} : memref<?x1x1xi64
// CHECK: tensor.extract_slice {{.*}}[%[[START]], 0, 0] [%[[NROWS]], 1, 1]
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: memref.copy {{.*}} : memref<?x1x1xi64
// CHECK: tt.return
tt.func @capped_rows(%src: !tt.ptr<i64>, %dst: !tt.ptr<i64>, %origin: i32, %end: i32) -> tensor<4x1x1xi64> {
  %c7 = arith.constant 7 : i32
  %upper = arith.minsi %end, %c7 : i32
  %limit = tt.splat %upper : i32 -> tensor<4xi32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %base = tt.splat %origin : i32 -> tensor<4xi32>
  %row = arith.addi %base, %lane : tensor<4xi32>
  %live = arith.cmpi slt, %row, %limit : tensor<4xi32>
  %m = tt.expand_dims %live {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %mask = tt.expand_dims %m {axis = 2 : i32} : tensor<4x1xi1> -> tensor<4x1x1xi1>
  %i = tt.expand_dims %lane {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %idx = tt.expand_dims %i {axis = 2 : i32} : tensor<4x1xi32> -> tensor<4x1x1xi32>
  %s = tt.splat %src : !tt.ptr<i64> -> tensor<4x1x1x!tt.ptr<i64>>
  %d = tt.splat %dst : !tt.ptr<i64> -> tensor<4x1x1x!tt.ptr<i64>>
  %p = tt.addptr %s, %idx : tensor<4x1x1x!tt.ptr<i64>>, tensor<4x1x1xi32>
  %q = tt.addptr %d, %idx : tensor<4x1x1x!tt.ptr<i64>>, tensor<4x1x1xi32>
  %other = arith.constant dense<0> : tensor<4x1x1xi64>
  %a = tt.load %p, %mask, %other : tensor<4x1x1x!tt.ptr<i64>>
  tt.store %q, %a, %mask : tensor<4x1x1x!tt.ptr<i64>>

  // With origin INT32_MAX-2 and end INT32_MAX the live lanes are
  // {0, 3}. A single row interval cannot represent this mask.
  %high = arith.constant 2147483646 : i32
  %wide = arith.minsi %end, %high : i32
  %bound = tt.splat %wide : i32 -> tensor<4xi32>
  %split = arith.cmpi slt, %row, %bound : tensor<4xi32>
  %v = tt.expand_dims %split {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %disjoint = tt.expand_dims %v {axis = 2 : i32} : tensor<4x1xi1> -> tensor<4x1x1xi1>
  %b = tt.load %p, %disjoint, %other : tensor<4x1x1x!tt.ptr<i64>>
  tt.return %b : tensor<4x1x1xi64>
}
