// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --implicit-check-not=memref.store --implicit-check-not=memref.load --implicit-check-not=triton_indirect

// The parent row can be shorter than the block's 1024 columns, and its pitch
// is dynamic. Copy only the checked interval of each row. Neither the empty
// right edge nor a negative row origin may create a GM access.
// CHECK-LABEL: tt.func @copy_checked_rows(
// CHECK: %[[TILE:.*]] = memref.alloc() : memref<4x1024xf16>
// CHECK: linalg.fill ins({{.*}} : f16) outs(%[[TILE]] : memref<4x1024xf16>)
// CHECK: scf.for
// CHECK: scf.if
// CHECK: %[[INPUT:.*]] = memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [%{{.*}}], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[TILE]]
// CHECK: memref.copy %[[INPUT]], %[[ROW]]
// CHECK: scf.for
// CHECK: scf.if
// CHECK: %[[OUTPUT:.*]] = memref.reinterpret_cast %arg1 to offset: [%{{.*}}], sizes: [%{{.*}}], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview
// CHECK: memref.copy %[[ROW]], %[[OUTPUT]]
// CHECK: tt.return
tt.func @copy_checked_rows(%input: !tt.ptr<f16>, %output: !tt.ptr<f16>, %rows: i64, %cols: i64, %pitch: i64, %row: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i64
  %src = tt.make_tensor_ptr %input, [%rows, %cols], [%pitch, %one], [%row, %zero] {order = array<i32: 1, 0>} : <tensor<4x1024xf16>>
  %dst = tt.make_tensor_ptr %output, [%rows, %cols], [%pitch, %one], [%row, %zero] {order = array<i32: 1, 0>} : <tensor<4x1024xf16>>
  %value = tt.load %src {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<4x1024xf16>>
  tt.store %dst, %value {boundaryCheck = array<i32: 0, 1>} : !tt.ptr<tensor<4x1024xf16>>
  tt.return
}
