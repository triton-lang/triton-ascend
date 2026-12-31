// RUN: triton-opt %s '--triton-convert-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each --split-input-file | FileCheck %s --check-prefixes=CHECK,TEMPLATE
// RUN: triton-opt %s '--triton-convert-memory-access=compile-on-910-95=true compile-mode=simd' --verify-each --split-input-file | FileCheck %s --check-prefixes=CHECK,SIMD

// The empty column interval starts past the last lane. Recovering a
// rectangle for the rows must not construct an out-of-bounds slice.
// CHECK-LABEL: tt.func @empty_columns(
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK-NOT: call @triton_indirect_store
// CHECK-NOT: materialize_in_destination
// CHECK: tt.return
tt.func @empty_columns(%dst: !tt.ptr<f32>, %value: tensor<4x1x16xf32>, %origin: i32, %end: i32) {
  %c7 = arith.constant 7 : i32
  %upper = arith.minsi %end, %c7 : i32
  %limit = tt.splat %upper : i32 -> tensor<4xi32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %base = tt.splat %origin : i32 -> tensor<4xi32>
  %row = arith.addi %base, %lane : tensor<4xi32>
  %live = arith.cmpi slt, %row, %limit : tensor<4xi32>
  %m = tt.expand_dims %live {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %m3 = tt.expand_dims %m {axis = 2 : i32} : tensor<4x1xi1> -> tensor<4x1x1xi1>
  %rows = tt.broadcast %m3 : tensor<4x1x1xi1> -> tensor<4x1x16xi1>
  %pitch = arith.constant dense<16> : tensor<4xi32>
  %i = arith.muli %lane, %pitch : tensor<4xi32>
  %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %i3 = tt.expand_dims %i2 {axis = 2 : i32} : tensor<4x1xi32> -> tensor<4x1x1xi32>
  %y = tt.broadcast %i3 : tensor<4x1x1xi32> -> tensor<4x1x16xi32>
  %col = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %c2 = tt.expand_dims %col {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %c3 = tt.expand_dims %c2 {axis = 0 : i32} : tensor<1x16xi32> -> tensor<1x1x16xi32>
  %x = tt.broadcast %c3 : tensor<1x1x16xi32> -> tensor<4x1x16xi32>
  %width = arith.constant dense<16> : tensor<1x1x16xi32>
  %empty = arith.cmpi sge, %c3, %width : tensor<1x1x16xi32>
  %cols = tt.broadcast %empty : tensor<1x1x16xi1> -> tensor<4x1x16xi1>
  %mask = arith.andi %rows, %cols : tensor<4x1x16xi1>
  %off = arith.addi %y, %x : tensor<4x1x16xi32>
  %ptrs = tt.splat %dst : !tt.ptr<f32> -> tensor<4x1x16x!tt.ptr<f32>>
  %ptr = tt.addptr %ptrs, %off : tensor<4x1x16x!tt.ptr<f32>>, tensor<4x1x16xi32>
  tt.store %ptr, %value, %mask : tensor<4x1x16x!tt.ptr<f32>>
  tt.return
}

// -----

// A dynamic outer pitch does not establish a disjoint whole tile. Even
// if SIMD can merge eight rows, keep the short-row template preference.
// CHECK-LABEL: tt.func @short_rows(
// TEMPLATE: call @triton_indirect_load
// SIMD: memref.copy {{.*}} : memref<1x8x16xf32
// CHECK: tt.return
tt.func @short_rows(%src: !tt.ptr<f32>, %pitch: i64, %origin: i32, %end: i32) -> tensor<4x8x16xf32> {
  %c7 = arith.constant 7 : i32
  %upper = arith.minsi %end, %c7 : i32
  %limit = tt.splat %upper : i32 -> tensor<4xi32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %base = tt.splat %origin : i32 -> tensor<4xi32>
  %row = arith.addi %base, %lane : tensor<4xi32>
  %live = arith.cmpi slt, %row, %limit : tensor<4xi32>
  %m = tt.expand_dims %live {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %m3 = tt.expand_dims %m {axis = 2 : i32} : tensor<4x1xi1> -> tensor<4x1x1xi1>
  %mask = tt.broadcast %m3 : tensor<4x1x1xi1> -> tensor<4x8x16xi1>
  %idx = arith.extsi %lane : tensor<4xi32> to tensor<4xi64>
  %step = tt.splat %pitch : i64 -> tensor<4xi64>
  %i = arith.muli %idx, %step : tensor<4xi64>
  %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<4xi64> -> tensor<4x1xi64>
  %i3 = tt.expand_dims %i2 {axis = 2 : i32} : tensor<4x1xi64> -> tensor<4x1x1xi64>
  %y = tt.broadcast %i3 : tensor<4x1x1xi64> -> tensor<4x8x16xi64>
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %width = arith.constant dense<32> : tensor<8xi32>
  %off = arith.muli %r, %width : tensor<8xi32>
  %r2 = tt.expand_dims %off {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %r3 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<1x8xi32> -> tensor<1x8x1xi32>
  %rb = tt.broadcast %r3 : tensor<1x8x1xi32> -> tensor<4x8x16xi32>
  %col = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %c2 = tt.expand_dims %col {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %c3 = tt.expand_dims %c2 {axis = 0 : i32} : tensor<1x16xi32> -> tensor<1x1x16xi32>
  %x = tt.broadcast %c3 : tensor<1x1x16xi32> -> tensor<4x8x16xi32>
  %local = arith.addi %rb, %x : tensor<4x8x16xi32>
  %wide = arith.extsi %local : tensor<4x8x16xi32> to tensor<4x8x16xi64>
  %offset = arith.addi %y, %wide : tensor<4x8x16xi64>
  %ptrs = tt.splat %src : !tt.ptr<f32> -> tensor<4x8x16x!tt.ptr<f32>>
  %ptr = tt.addptr %ptrs, %offset : tensor<4x8x16x!tt.ptr<f32>>, tensor<4x8x16xi64>
  %a = tt.load %ptr, %mask : tensor<4x8x16x!tt.ptr<f32>>
  tt.return %a : tensor<4x8x16xf32>
}
