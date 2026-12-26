// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --verify-each | FileCheck %s

// Both branches are affine, with strides 1 and -2. Sample the selected
// tensor once so its origin and stride dominate all three loads.
// CHECK-LABEL: func.func @shared_descriptor_offset(
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: memref<?xf32>
// CHECK-SAME: %[[OUT:[a-zA-Z0-9_]+]]: memref<?xf32>
// CHECK-SAME: %[[FORWARD:[a-zA-Z0-9_]+]]: i1
// CHECK-SAME: %[[PRED:[a-zA-Z0-9_]+]]: i1
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK: %[[IDX:.*]] = scf.if %[[FORWARD]] -> (tensor<4xi32>)
// CHECK-DAG: %[[FIRST:.*]] = tensor.extract %[[IDX]][%[[ZERO]]]
// CHECK-DAG: %[[SECOND:.*]] = tensor.extract %[[IDX]][%[[ONE]]]
// CHECK-DAG: %[[START:.*]] = arith.index_cast %[[FIRST]] : i32 to index
// CHECK-DAG: %[[NEXT:.*]] = arith.index_cast %[[SECOND]] : i32 to index
// CHECK: %[[STRIDE:.*]] = arith.subi %[[NEXT]], %[[START]] : index
// CHECK: %[[POS:.*]] = arith.cmpi sgt, %[[STRIDE]], %[[ZERO]] : index
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.andi
// CHECK: %[[EARLY:.*]] = scf.if %[[POS]]
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[START]]], sizes: [4], strides: [%[[STRIDE]]]
// CHECK: memref.copy %[[SRC]],
// CHECK: } else {
// CHECK: %[[LANE0:.*]] = memref.load
// CHECK: linalg.fill ins(%[[LANE0]] : f32)
// CHECK: %[[UNIFORM:.*]] = arith.cmpi eq, %[[STRIDE]], %[[ZERO]]
// CHECK: %[[END:.*]] = arith.select %[[UNIFORM]], %[[ONE]], %[[FOUR]]
// CHECK: scf.for %[[IV:[^ ]+]] = %[[ONE]] to %[[END]] step %[[ONE]]
// CHECK: tensor.extract %{{.*}}[%[[IV]]]
// CHECK: %[[EXACT:.*]] = memref.load
// CHECK: tensor.insert %[[EXACT]] into %{{.*}}[%[[IV]]]
// CHECK: bufferization.materialize_in_destination %[[EARLY]]
// CHECK: scf.if %[[PRED]] {
// CHECK: scf.if %[[POS]] -> (tensor<4xf32>)
// CHECK: %[[THEN:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[START]]], sizes: [4], strides: [%[[STRIDE]]]
// CHECK: memref.copy %[[THEN]],
// CHECK: bufferization.materialize_in_destination
// CHECK: } else {
// CHECK: scf.if %[[POS]] -> (tensor<4xf32>)
// CHECK: %[[ELSE:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[START]]], sizes: [4], strides: [%[[STRIDE]]]
// CHECK: memref.copy %[[ELSE]],
// CHECK: bufferization.materialize_in_destination
// CHECK: return
module {
  tt.func public @shared_descriptor_offset(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>, %forward: i1, %pred: i1, %start: i32, %end: i32) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %offset = scf.if %forward -> (tensor<4xi32>) {
      %origin = tt.splat %start : i32 -> tensor<4xi32>
      %ascending = arith.addi %origin, %r : tensor<4xi32>
      scf.yield %ascending : tensor<4xi32>
    } else {
      %origin = tt.splat %end : i32 -> tensor<4xi32>
      %step = arith.constant dense<-2> : tensor<4xi32>
      %delta = arith.muli %r, %step : tensor<4xi32>
      %descending = arith.addi %origin, %delta : tensor<4xi32>
      scf.yield %descending : tensor<4xi32>
    }
    %b = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %o = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %o, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %early = tt.addptr %b, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %v = tt.load %early : tensor<4x!tt.ptr<f32>>
    tt.store %op, %v : tensor<4x!tt.ptr<f32>>
    scf.if %pred {
      %p = tt.addptr %b, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %x = tt.load %p : tensor<4x!tt.ptr<f32>>
      tt.store %op, %x : tensor<4x!tt.ptr<f32>>
    } else {
      %p = tt.addptr %b, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %x = tt.load %p : tensor<4x!tt.ptr<f32>>
      tt.store %op, %x : tensor<4x!tt.ptr<f32>>
    }
    tt.return
  }

  // The loaded offsets can begin with 0, 1 and then diverge from the range.
  // Each lane must use its own offset even when the first two samples agree.
  // CHECK-LABEL: func.func @unknown_offset(
  // CHECK-SAME: %[[INDICES:[a-zA-Z0-9_]+]]: memref<?xi32>
  // CHECK-SAME: %[[DATA:[a-zA-Z0-9_]+]]: memref<?xf32>
  // CHECK-SAME: memref<?xf32>
  // CHECK-SAME: %[[USE_RANGE:[a-zA-Z0-9_]+]]: i1
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
  // CHECK: %[[OFFSETS:.*]] = scf.if %[[USE_RANGE]] -> (tensor<4xi32>)
  // CHECK: } else {
  // CHECK: %[[INDEX_VIEW:.*]] = memref.reinterpret_cast %[[INDICES]] to offset: [0], sizes: [4], strides: [1]
  // CHECK: memref.copy %[[INDEX_VIEW]], %[[INDEX_BUF:[^ ]+]]
  // CHECK: %[[LOADED:.*]] = bufferization.to_tensor %[[INDEX_BUF]]
  // CHECK: scf.yield %[[LOADED]] : tensor<4xi32>
  // CHECK-NOT: tensor.extract %[[OFFSETS]]
  // CHECK-NOT: memref.reinterpret_cast %[[DATA]]
  // CHECK: %[[WIDE:.*]] = arith.extsi %[[OFFSETS]] : tensor<4xi32> to tensor<4xi64>
  // CHECK-NOT: tensor.extract %[[OFFSETS]]
  // CHECK-NOT: tensor.extract %[[WIDE]]
  // CHECK-NOT: scf.if
  // CHECK-NOT: memref.reinterpret_cast %[[DATA]]
  // CHECK: scf.for %[[LANE:[^ ]+]] = %[[ZERO]] to %[[FOUR]] step %[[ONE]]
  // CHECK: %[[OFFSET:.*]] = tensor.extract %[[WIDE]][%[[LANE]]]
  // CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFFSET]] : i64 to index
  // CHECK: %[[SRC:.*]] = memref.reinterpret_cast %[[DATA]] to offset: [%[[INDEX]]], sizes: [1], strides: [1]
  // CHECK: %[[VALUE:.*]] = memref.load %[[SRC]][%[[ZERO]]]
  // CHECK: memref.store %[[VALUE]], %[[BUF:[^ ]+]][%[[LANE]]]
  // CHECK: %[[TILE:.*]] = bufferization.to_tensor %[[BUF]]
  // CHECK: bufferization.materialize_in_destination %[[TILE]]
  // CHECK: return
  tt.func public @unknown_offset(%indices: !tt.ptr<i32>, %base: !tt.ptr<f32>, %out: !tt.ptr<f32>, %use_range: i1) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %offset = scf.if %use_range -> (tensor<4xi32>) {
      scf.yield %r : tensor<4xi32>
    } else {
      %ib = tt.splat %indices : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
      %ip = tt.addptr %ib, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
      %loaded = tt.load %ip : tensor<4x!tt.ptr<i32>>
      scf.yield %loaded : tensor<4xi32>
    }
    %b = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptr = tt.addptr %b, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
    %o = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %dest = tt.addptr %o, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %dest, %value : tensor<4x!tt.ptr<f32>>
    tt.return
  }

  // A scalar condition selects the whole offset tensor. The two sets of
  // row origins are arbitrary, but both arms advance by one within a row.
  // CHECK-LABEL: func.func @select_irregular_rows(
  // CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: memref<?xf32>
  // CHECK-SAME: memref<?xf32>
  // CHECK-SAME: %[[PRED:[a-zA-Z0-9_]+]]: i1
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
  // CHECK: %[[SELECTED:.*]] = arith.select %[[PRED]], %{{.*}}, %{{.*}} : tensor<4x32xi32>
  // CHECK: %[[WIDE:.*]] = arith.extsi %[[SELECTED]] : tensor<4x32xi32> to tensor<4x32xi64>
  // CHECK: scf.for %[[ROW:[^ ]+]] = %[[ZERO]] to %[[FOUR]] step %[[ONE]]
  // CHECK-NOT: scf.for
  // CHECK: %[[OFFSET:.*]] = tensor.extract %[[WIDE]][%[[ROW]], %[[ZERO]]]
  // CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFFSET]] : i64 to index
  // CHECK: %[[SRC:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[INDEX]]], sizes: [32], strides: [1]
  // CHECK: %[[DST:.*]] = memref.subview %[[BUF:[^ ]+]][%[[ROW]], 0] [1, 32] [1, 1]
  // CHECK: memref.copy %[[SRC]], %[[DST]]
  // CHECK: %[[TILE:.*]] = bufferization.to_tensor %[[BUF]]
  // CHECK: bufferization.materialize_in_destination %[[TILE]]
  // CHECK: return
  tt.func public @select_irregular_rows(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>, %pred: i1, %rows_a: tensor<4xi32>, %rows_b: tensor<4xi32>) {
    %a = tt.expand_dims %rows_a {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %b = tt.expand_dims %rows_b {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %origins_a = tt.broadcast %a : tensor<4x1xi32> -> tensor<4x32xi32>
    %origins_b = tt.broadcast %b : tensor<4x1xi32> -> tensor<4x32xi32>
    %col = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %col2d = tt.expand_dims %col {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %columns = tt.broadcast %col2d : tensor<1x32xi32> -> tensor<4x32xi32>
    %offset_a = arith.addi %origins_a, %columns : tensor<4x32xi32>
    %offset_b = arith.addi %origins_b, %columns : tensor<4x32xi32>
    %offset = arith.select %pred, %offset_a, %offset_b : tensor<4x32xi32>
    %src = tt.splat %base : !tt.ptr<f32> -> tensor<4x32x!tt.ptr<f32>>
    %ptr = tt.addptr %src, %offset : tensor<4x32x!tt.ptr<f32>>, tensor<4x32xi32>
    %value = tt.load %ptr : tensor<4x32x!tt.ptr<f32>>
    %row = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %pitch = arith.constant dense<32> : tensor<4xi32>
    %start = arith.muli %row, %pitch : tensor<4xi32>
    %start2d = tt.expand_dims %start {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %starts = tt.broadcast %start2d : tensor<4x1xi32> -> tensor<4x32xi32>
    %out_offset = arith.addi %starts, %columns : tensor<4x32xi32>
    %o = tt.splat %out : !tt.ptr<f32> -> tensor<4x32x!tt.ptr<f32>>
    %dest = tt.addptr %o, %out_offset : tensor<4x32x!tt.ptr<f32>>, tensor<4x32xi32>
    tt.store %dest, %value : tensor<4x32x!tt.ptr<f32>>
    tt.return
  }

  // A known zero stride needs one read, with no strided copy or lane loop.
  // CHECK-LABEL: func.func @uniform_offset(
  // CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: memref<?xf32>
  // CHECK-SAME: %[[OUT:[a-zA-Z0-9_]+]]: memref<?xf32>
  // CHECK-NOT: scf.for
  // CHECK: %[[SRC:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%{{.*}}], sizes: [1], strides: [1]
  // CHECK: %[[VALUE:.*]] = memref.load %[[SRC]]
  // CHECK-NOT: memref.load
  // CHECK: %[[TILE:.*]] = linalg.fill ins(%[[VALUE]] : f32)
  // CHECK-NOT: scf.for
  // CHECK: bufferization.materialize_in_destination %[[TILE]]
  // CHECK: return
  tt.func public @uniform_offset(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>, %index: i32) {
    %offset = tt.splat %index : i32 -> tensor<4xi32>
    %b = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptr = tt.addptr %b, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %o = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %dest = tt.addptr %o, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %dest, %value : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
