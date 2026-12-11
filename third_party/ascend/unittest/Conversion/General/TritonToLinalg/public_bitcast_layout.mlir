// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --verify-each --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @bitcast_reverse
// CHECK: %[[CAP_REVERSE:.*]] = arith.constant 4 : index
// CHECK: hivm.hir.pointer_cast(%{{.*}}) [%[[CAP_REVERSE]]] : memref<?xi32>
// CHECK: memref.reinterpret_cast {{.*}}strides: [-1]
// CHECK: return
module {
  tt.func public @bitcast_reverse(%base: !tt.ptr<f32>, %out: !tt.ptr<i32>) {
    %cast = tt.bitcast %base : !tt.ptr<f32> -> !tt.ptr<i32>
    %b = tt.splat %cast : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %o = tt.splat %out : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %three = arith.constant dense<3> : tensor<4xi32>
    %offset = arith.subi %three, %r : tensor<4xi32>
    %p = tt.addptr %b, %offset : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %q = tt.addptr %o, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %p : tensor<4x!tt.ptr<i32>>
    tt.store %q, %v : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// A zero-stride read loads the same address once and broadcasts the value.
// CHECK-LABEL: func.func @bitcast_zero
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %arg2
// CHECK: %[[ADDRESS:.*]] = arith.index_cast %[[BASE]] : index to i64
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %arg3 to offset: [0], sizes: [4], strides: [1]
// CHECK: %[[CAP:.*]] = arith.constant 1 : index
// CHECK: %[[ORIGIN:.*]] = arith.constant 0 : index
// CHECK: %[[OFF:.*]] = arith.index_cast %[[ORIGIN]] : index to i64
// CHECK: %[[FOUR:.*]] = arith.constant 4 : i64
// CHECK: %[[BYTES:.*]] = arith.muli %[[OFF]], %[[FOUR]] : i64
// CHECK: %[[FIRST:.*]] = arith.addi %[[ADDRESS]], %[[BYTES]] : i64
// CHECK: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[FIRST]]) [%[[CAP]]] : memref<?xi32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [0], sizes: [1], strides: [1]
// CHECK: %[[VALUE:.*]] = memref.load %[[VIEW]][%[[ZERO]]]
// CHECK: %[[TILE:.*]] = linalg.fill ins(%[[VALUE]] : i32) outs({{.*}} : tensor<4xi32>)
// CHECK: bufferization.materialize_in_destination %[[TILE]] in writable %[[OUT]]
// CHECK: return
module {
  tt.func public @bitcast_zero(%base: !tt.ptr<f32>, %out: !tt.ptr<i32>) {
    %cast = tt.bitcast %base : !tt.ptr<f32> -> !tt.ptr<i32>
    %b = tt.splat %cast : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %o = tt.splat %out : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %offset = arith.constant dense<0> : tensor<4xi32>
    %p = tt.addptr %b, %offset : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %q = tt.addptr %o, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %p : tensor<4x!tt.ptr<i32>>
    tt.store %q, %v : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// Runtime i32 multiplication can wrap. Keep that width before forming each
// byte address, rather than replacing it with an unbounded memref stride.
// CHECK-LABEL: func.func @bitcast_dynamic
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %arg2
// CHECK: %[[ADDRESS:.*]] = arith.index_cast %[[BASE]] : index to i64
// CHECK: %[[OFF32:.*]] = arith.muli {{.*}} : tensor<4xi32>
// CHECK: %[[OFF64:.*]] = arith.extsi %[[OFF32]] : tensor<4xi32> to tensor<4xi64>
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %arg3 to offset: [0], sizes: [4], strides: [1]
// CHECK: %[[BUFFER:.*]] = memref.alloc() : memref<4xi32>
// CHECK: scf.for %[[IV:[^ ]+]] = %[[ZERO]] to %[[FOUR]] step %[[ONE]]
// CHECK: %[[OFF:.*]] = tensor.extract %[[OFF64]][%[[IV]]] : tensor<4xi64>
// CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFF]] : i64 to index
// CHECK: %[[CAP:.*]] = arith.constant 1 : index
// CHECK: %[[OFFSET:.*]] = arith.index_cast %[[INDEX]] : index to i64
// CHECK: %[[WIDTH:.*]] = arith.constant 4 : i64
// CHECK: %[[BYTES:.*]] = arith.muli %[[OFFSET]], %[[WIDTH]] : i64
// CHECK: %[[FIRST:.*]] = arith.addi %[[ADDRESS]], %[[BYTES]] : i64
// CHECK: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[FIRST]]) [%[[CAP]]] : memref<?xi32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [0], sizes: [1], strides: [1]
// CHECK: %[[VALUE:.*]] = memref.load %[[VIEW]][%[[ZERO]]]
// CHECK: memref.store %[[VALUE]], %[[BUFFER]][%[[IV]]]
// CHECK: %[[TILE:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: bufferization.materialize_in_destination %[[TILE]] in writable %[[OUT]]
// CHECK: return
module {
  tt.func public @bitcast_dynamic(%base: !tt.ptr<f32>, %out: !tt.ptr<i32>, %stride: i32) {
    %cast = tt.bitcast %base : !tt.ptr<f32> -> !tt.ptr<i32>
    %b = tt.splat %cast : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %o = tt.splat %out : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %s = tt.splat %stride : i32 -> tensor<4xi32>
    %offset = arith.muli %r, %s : tensor<4xi32>
    %p = tt.addptr %b, %offset : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %q = tt.addptr %o, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %p : tensor<4x!tt.ptr<i32>>
    tt.store %q, %v : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @bitcast_matrix
// CHECK: %[[CAP_MATRIX:.*]] = arith.constant 16 : index
// CHECK: hivm.hir.pointer_cast(%{{.*}}) [%[[CAP_MATRIX]]] : memref<?xi32>
// CHECK: memref.reinterpret_cast {{.*}}strides: [8, 1]
// CHECK: return
module {
  tt.func public @bitcast_matrix(%base: !tt.ptr<f32>, %out: !tt.ptr<i32>) {
    %cast = tt.bitcast %base : !tt.ptr<f32> -> !tt.ptr<i32>
    %b = tt.splat %cast : !tt.ptr<i32> -> tensor<2x8x!tt.ptr<i32>>
    %o = tt.splat %out : !tt.ptr<i32> -> tensor<2x8x!tt.ptr<i32>>
    %row = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %col = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %eight = arith.constant dense<8> : tensor<2xi32>
    %r = arith.muli %row, %eight : tensor<2xi32>
    %rx = tt.expand_dims %r {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %cx = tt.expand_dims %col {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rb = tt.broadcast %rx : tensor<2x1xi32> -> tensor<2x8xi32>
    %cb = tt.broadcast %cx : tensor<1x8xi32> -> tensor<2x8xi32>
    %offset = arith.addi %rb, %cb : tensor<2x8xi32>
    %p = tt.addptr %b, %offset : tensor<2x8x!tt.ptr<i32>>, tensor<2x8xi32>
    %q = tt.addptr %o, %offset : tensor<2x8x!tt.ptr<i32>>, tensor<2x8xi32>
    %v = tt.load %p : tensor<2x8x!tt.ptr<i32>>
    tt.store %q, %v : tensor<2x8x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// A local reverse view must start at the lowest address, with the first
// logical element at offset three. Rebasing to base+3 with offset zero would
// put three accessed elements before the described allocation.
// CHECK-LABEL: func.func @local_reverse_carrier
// CHECK: %[[SPAN:.*]] = arith.constant 4 : index
// CHECK: %[[CAST:.*]] = hivm.hir.pointer_cast({{.*}}) [%[[SPAN]]] : memref<?xi32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[CAST]] to offset: [3], sizes: [4], strides: [-1]
// CHECK: memref.load %[[VIEW]]
// CHECK: return
module {
  func.func @local_reverse_carrier(%address: i64, %index: index) -> i32 {
    %placeholder = arith.constant 1 : index
    %base = hivm.hir.pointer_cast(%address) [%placeholder] {ScalarPointerCarrier} : memref<?xi32>
    %view = memref.reinterpret_cast %base to offset: [3], sizes: [4], strides: [-1] : memref<?xi32> to memref<4xi32, strided<[-1], offset: 3>>
    %value = memref.load %view[%index] : memref<4xi32, strided<[-1], offset: 3>>
    return %value : i32
  }
}

// -----

// A runtime-sized view must derive its byte-address carrier's capacity from
// the size SSA value while preserving the view's size and stride.
// CHECK-LABEL: func.func @dynamic_size_carrier(
// CHECK-SAME: %[[ADDRESS:[a-zA-Z0-9_]+]]: i64, %[[SIZE:[a-zA-Z0-9_]+]]: index, %[[INDEX:[a-zA-Z0-9_]+]]: index
// CHECK: %[[LAST:.*]] = arith.subi %[[SIZE]], %{{.*}} : index
// CHECK: %[[EXTENT:.*]] = arith.muli %[[LAST]], %{{.*}} : index
// CHECK: %[[MIN:.*]] = arith.minsi %{{.*}}, %[[EXTENT]] : index
// CHECK: %[[MAX:.*]] = arith.maxsi %{{.*}}, %[[EXTENT]] : index
// CHECK: %[[SPAN:.*]] = arith.subi %[[MAX]], %[[MIN]] : index
// CHECK: %[[CAPACITY:.*]] = arith.addi %[[SPAN]], %{{.*}} : index
// CHECK: %[[CAST:.*]] = hivm.hir.pointer_cast({{.*}}) [%[[CAPACITY]]] : memref<?xi32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[CAST]] to offset: [%{{.*}}], sizes: [%[[SIZE]]], strides: [2]
// CHECK: memref.load %[[VIEW]][%[[INDEX]]]
// CHECK: return
module {
  func.func @dynamic_size_carrier(%address: i64, %size: index, %index: index) -> i32 {
    %placeholder = arith.constant 1 : index
    %base = hivm.hir.pointer_cast(%address) [%placeholder] {ScalarPointerCarrier} : memref<?xi32>
    %view = memref.reinterpret_cast %base to offset: [5], sizes: [%size], strides: [2] : memref<?xi32> to memref<?xi32, strided<[2], offset: 5>>
    %value = memref.load %view[%index] : memref<?xi32, strided<[2], offset: 5>>
    return %value : i32
  }
}
