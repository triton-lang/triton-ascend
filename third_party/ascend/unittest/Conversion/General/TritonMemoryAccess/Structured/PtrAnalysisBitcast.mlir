// RUN: triton-opt --triton-memory-access --triton-to-linalg --split-input-file %s | FileCheck %s

// A bool pointer is byte-addressed by the frontend before the load.
// Only two independent bytes are read. The last axis repeats those bytes.
module {
  tt.func public @bool_load_bitcast_broadcast(%base: !tt.ptr<i1>) -> tensor<2x4xi8> {
    %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %o = tt.expand_dims %r {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %b = tt.broadcast %o : tensor<2x1xi32> -> tensor<2x4xi32>
    %sp = tt.splat %base : !tt.ptr<i1> -> tensor<2x4x!tt.ptr<i1>>
    %p = tt.addptr %sp, %b : tensor<2x4x!tt.ptr<i1>>, tensor<2x4xi32>
    %bc = tt.bitcast %p : tensor<2x4x!tt.ptr<i1>> -> tensor<2x4x!tt.ptr<i8>>
    %v = tt.load %bc : tensor<2x4x!tt.ptr<i8>>
    tt.return %v : tensor<2x4xi8>
  }
}

// CHECK-LABEL: func.func @bool_load_bitcast_broadcast(
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 1], strides: [1, 1]
// CHECK: memref.copy %[[VIEW]], %[[TMP:[^ ]+]] : memref<2x1xi8, strided<[1, 1]>> to memref<2x1xi8>
// CHECK: %[[VAL:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<2x1xi8>
// CHECK: %[[SMALL:.*]] = tensor.{{(collapse_shape|reshape)}} %[[VAL]]
// CHECK: %[[BCAST:.*]] = linalg.broadcast ins(%[[SMALL]] : tensor<{{[^>]+}}xi8>) outs({{.*}} : tensor<2x4xi8>) dimensions = [1]
// CHECK: return %[[BCAST]] : tensor<2x4xi8>

// -----

// The middle singleton stays in the logical [2,1,4] result.
module {
  tt.func public @bool_load_bitcast_middle_axis(%base: !tt.ptr<i1>) -> tensor<2x1x4xi8> {
    %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %e1 = tt.expand_dims %r {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %e2 = tt.expand_dims %e1 {axis = 2 : i32} : tensor<2x1xi32> -> tensor<2x1x1xi32>
    %o = tt.broadcast %e2 : tensor<2x1x1xi32> -> tensor<2x1x4xi32>
    %sp = tt.splat %base : !tt.ptr<i1> -> tensor<2x1x4x!tt.ptr<i1>>
    %p = tt.addptr %sp, %o : tensor<2x1x4x!tt.ptr<i1>>, tensor<2x1x4xi32>
    %bc = tt.bitcast %p : tensor<2x1x4x!tt.ptr<i1>> -> tensor<2x1x4x!tt.ptr<i8>>
    %v = tt.load %bc : tensor<2x1x4x!tt.ptr<i8>>
    tt.return %v : tensor<2x1x4xi8>
  }
}

// CHECK-LABEL: func.func @bool_load_bitcast_middle_axis(
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 1, 1], strides: [1, 1, 1]
// CHECK: memref.copy %[[VIEW]], %[[TMP:[^ ]+]] : memref<2x1x1xi8, strided<[1, 1, 1]>> to memref<2x1x1xi8>
// CHECK: %[[VAL:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<2x1x1xi8>
// CHECK: %[[SMALL:.*]] = tensor.{{(collapse_shape|reshape)}} %[[VAL]]
// CHECK: %[[BCAST:.*]] = linalg.broadcast ins(%[[SMALL]] : tensor<{{[^>]+}}xi8>) outs({{.*}} : tensor<2x1x4xi8>) dimensions = [2]
// CHECK: return %[[BCAST]] : tensor<2x1x4xi8>

// -----

// An i8 pointer with the same offsets is the control for the bool bitcast.
module {
  tt.func public @i8_load_no_bitcast_broadcast(%base: !tt.ptr<i8>) -> tensor<2x4xi8> {
    %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %o = tt.expand_dims %r {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %b = tt.broadcast %o : tensor<2x1xi32> -> tensor<2x4xi32>
    %sp = tt.splat %base : !tt.ptr<i8> -> tensor<2x4x!tt.ptr<i8>>
    %p = tt.addptr %sp, %b : tensor<2x4x!tt.ptr<i8>>, tensor<2x4xi32>
    %v = tt.load %p : tensor<2x4x!tt.ptr<i8>>
    tt.return %v : tensor<2x4xi8>
  }
}

// CHECK-LABEL: func.func @i8_load_no_bitcast_broadcast(
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 1], strides: [1, 1]
// CHECK: memref.copy %[[VIEW]], %[[TMP:[^ ]+]] : memref<2x1xi8, strided<[1, 1]>> to memref<2x1xi8>
// CHECK: %[[VAL:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<2x1xi8>
// CHECK: %[[SMALL:.*]] = tensor.{{(collapse_shape|reshape)}} %[[VAL]]
// CHECK: %[[BCAST:.*]] = linalg.broadcast ins(%[[SMALL]] : tensor<{{[^>]+}}xi8>) outs({{.*}} : tensor<2x4xi8>) dimensions = [1]
// CHECK: return %[[BCAST]] : tensor<2x4xi8>
