// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --verify-each | FileCheck %s

// One complete offset has an earlier unmarked user and two marked users in
// sibling regions. CFO's proof applies to this SSA, so sampled fields must
// dominate every use, including the earlier load.
// CHECK-LABEL: func.func @shared_descriptor_offset(
// CHECK-SAME: %[[INDEX_ARG:[a-zA-Z0-9_]+]]: memref<?xi32>
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: memref<?xf32>
// CHECK-SAME: %[[OUT:[a-zA-Z0-9_]+]]: memref<?xf32>
// CHECK-SAME: %[[PRED:[a-zA-Z0-9_]+]]: i1
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK: %[[IVIEW:.*]] = memref.reinterpret_cast %[[INDEX_ARG]]
// CHECK: memref.copy %[[IVIEW]], %[[IDXBUF:[^ ]+]] : {{.*}} to memref<4xi32>
// CHECK: %[[IDX:.*]] = bufferization.to_tensor %[[IDXBUF]]
// CHECK-DAG: %[[FIRST:.*]] = tensor.extract %[[IDX]][%[[ZERO]]]
// CHECK-DAG: %[[SECOND:.*]] = tensor.extract %[[IDX]][%[[ONE]]]
// CHECK-DAG: %[[START:.*]] = arith.index_cast %[[FIRST]] : i32 to index
// CHECK-DAG: %[[NEXT:.*]] = arith.index_cast %[[SECOND]] : i32 to index
// CHECK: %[[STRIDE:.*]] = arith.subi %[[NEXT]], %[[START]] : index
// CHECK: %[[POS:.*]] = arith.cmpi sgt, %[[STRIDE]], %[[ZERO]] : index
// CHECK: %[[SAFE:.*]] = arith.andi %[[POS]], %{{.*}}
// CHECK: %[[EARLY:.*]] = scf.if %[[SAFE]]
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
// CHECK: scf.if %{{.*}} -> (tensor<4xf32>)
// CHECK: %[[THEN:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[START]]], sizes: [4], strides: [%[[STRIDE]]]
// CHECK: memref.copy %[[THEN]],
// CHECK: bufferization.materialize_in_destination
// CHECK: } else {
// CHECK: scf.if %{{.*}} -> (tensor<4xf32>)
// CHECK: %[[ELSE:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[START]]], sizes: [4], strides: [%[[STRIDE]]]
// CHECK: memref.copy %[[ELSE]],
// CHECK: bufferization.materialize_in_destination
// CHECK: return
module {
  tt.func public @shared_descriptor_offset(%indices: !tt.ptr<i32>, %base: !tt.ptr<f32>, %out: !tt.ptr<f32>, %pred: i1) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ib = tt.splat %indices : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %offset = tt.load %ip : tensor<4x!tt.ptr<i32>>
    %b = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %o = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %o, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %early = tt.addptr %b, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %v = tt.load %early : tensor<4x!tt.ptr<f32>>
    tt.store %op, %v : tensor<4x!tt.ptr<f32>>
    scf.if %pred {
      %p = tt.addptr %b, %offset {PointerDescriptorRebuild, PointerDescriptorStructuredAxes = array<i32: 1>} : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %x = tt.load %p : tensor<4x!tt.ptr<f32>>
      tt.store %op, %x : tensor<4x!tt.ptr<f32>>
    } else {
      %p = tt.addptr %b, %offset {PointerDescriptorRebuild, PointerDescriptorStructuredAxes = array<i32: 1>} : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %x = tt.load %p : tensor<4x!tt.ptr<f32>>
      tt.store %op, %x : tensor<4x!tt.ptr<f32>>
    }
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
