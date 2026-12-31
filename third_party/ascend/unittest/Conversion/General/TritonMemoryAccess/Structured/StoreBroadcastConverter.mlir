// RUN: triton-opt --triton-memory-access --triton-to-linalg --split-input-file %s | FileCheck %s
// RUN: triton-opt --triton-memory-access --verify-each --split-input-file %s | FileCheck %s --check-prefix=ALIAS

// Pointer, value, and mask all repeat the same row. The destination
// receives one copy of the active prefix of that row.
module {
  tt.func public @kernel_store_same_axis_broadcast(%X_ptr: !tt.ptr<f32>, %Out_ptr: !tt.ptr<f32>, %YM: i32) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32
    %offsety = tt.get_program_id y : i32
    %offsety_0 = arith.muli %offsety, %c64_i32 : i32
    %offsety_1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %offsety_2 = tt.splat %offsety_0 : i32 -> tensor<64xi32>
    %offsety_3 = arith.addi %offsety_2, %offsety_1 : tensor<64xi32>
    %val = tt.expand_dims %offsety_3 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %val_4 = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %val_5 = tt.addptr %val_4, %val : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %val_6 = tt.load %val_5 : tensor<1x64x!tt.ptr<f32>>
    %val_7 = tt.broadcast %val_6 : tensor<1x64xf32> -> tensor<256x64xf32>
    %ptr = tt.splat %Out_ptr : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %ptr_8 = tt.addptr %ptr, %val : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %ptr_9 = tt.broadcast %ptr_8 : tensor<1x64x!tt.ptr<f32>> -> tensor<256x64x!tt.ptr<f32>>
    %mask = tt.splat %YM : i32 -> tensor<64xi32>
    %mask_10 = arith.cmpi slt, %offsety_3, %mask : tensor<64xi32>
    %mask_11 = tt.expand_dims %mask_10 {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
    %0 = tt.broadcast %mask_11 : tensor<1x64xi1> -> tensor<256x64xi1>
    tt.store %ptr_9, %val_7, %0 : tensor<256x64x!tt.ptr<f32>>
    tt.return
  }
}
// CHECK-LABEL: func.func @kernel_store_same_axis_broadcast(
// CHECK: %[[VAL:.*]] = bufferization.to_tensor {{.*}} : memref<1x64xf32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}}sizes: [1, 64], strides: [64, 1]
// CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[VAL]][0, 0] [1, %[[WIDTH:[a-zA-Z0-9_]+]]] [1, 1] : tensor<1x64xf32> to tensor<1x?xf32>
// CHECK: %[[DST:.*]] = memref.subview %[[VIEW]][0, 0] [1, %[[WIDTH]]] [1, 1]
// CHECK: bufferization.materialize_in_destination %[[SLICE]] in writable %[[DST]]

// -----

// Without a mask the entire 64-element row is written once.
module {
  tt.func public @kernel_store_no_mask_broadcast(%X_ptr: !tt.ptr<f32>, %Out_ptr: !tt.ptr<f32>) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32
    %offsety = tt.get_program_id y : i32
    %offsety_0 = arith.muli %offsety, %c64_i32 : i32
    %offsety_1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %offsety_2 = tt.splat %offsety_0 : i32 -> tensor<64xi32>
    %offsety_3 = arith.addi %offsety_2, %offsety_1 : tensor<64xi32>
    %val = tt.expand_dims %offsety_3 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %val_4 = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %val_5 = tt.addptr %val_4, %val : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %val_6 = tt.load %val_5 : tensor<1x64x!tt.ptr<f32>>
    %val_7 = tt.broadcast %val_6 : tensor<1x64xf32> -> tensor<256x64xf32>
    %ptr = tt.splat %Out_ptr : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %ptr_8 = tt.addptr %ptr, %val : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %ptr_9 = tt.broadcast %ptr_8 : tensor<1x64x!tt.ptr<f32>> -> tensor<256x64x!tt.ptr<f32>>
    tt.store %ptr_9, %val_7 : tensor<256x64x!tt.ptr<f32>>
    tt.return
  }
}
// CHECK-LABEL: func.func @kernel_store_no_mask_broadcast(
// CHECK: %[[IN:.*]] = memref.reinterpret_cast {{.*}} sizes: [1, 64], strides: [64, 1]
// CHECK: memref.copy %[[IN]], %[[TMP:[^ ]+]]
// CHECK: %[[VAL:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<1x64xf32>
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast {{.*}} sizes: [1, 64], strides: [64, 1]
// CHECK: bufferization.materialize_in_destination %[[VAL]] in writable %[[OUT]] : (tensor<1x64xf32>


// -----

// The pointer is the canonical form of a non-singleton zero-stride dimension:
// an addptr over the non-zero-stride axis, followed by a one-dimensional
// pointer broadcast. StoreConverter must defer this legal form to the later
// pointer-broadcast lowering instead of rebuilding a lower-rank store.
module {
  tt.func public @zero_stride_store_broadcast(
      %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %offsets = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %offsets_2d = tt.expand_dims %offsets {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %ptr_splat = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %ptr_small = tt.addptr %ptr_splat, %offsets_2d : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %ptr = tt.broadcast %ptr_small : tensor<1x64x!tt.ptr<f32>> -> tensor<16x64x!tt.ptr<f32>>
    %zero = arith.constant 0.000000e+00 : f32
    %value = tt.splat %zero : f32 -> tensor<16x64xf32>
    %mask = arith.constant dense<true> : tensor<16x64xi1>
    tt.store %ptr, %value, %mask : tensor<16x64x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-LABEL: func.func @zero_stride_store_broadcast(
// CHECK: %[[C0:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[ZERO:.*]] = linalg.fill ins(%[[C0]] : f32) outs({{.*}} : tensor<1x64xf32>)
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [1, 64], strides: [64, 1]
// CHECK: bufferization.materialize_in_destination %[[ZERO]] in writable %[[OUT]] : (tensor<1x64xf32>, memref<1x64xf32, strided<[64, 1]>>)

// -----

// The two rows alias. A column can be active only in the second row,
// so forwarding the first row's mask or value would lose a write.
// ALIAS-LABEL: tt.func @varying_rows_store(
// ALIAS-SAME: %[[V:[^:]+]]: tensor<2x4xf32>, %[[M:[^:]+]]: tensor<2x4xi1>
// ALIAS: scf.for %[[I:[^ ]+]] =
// ALIAS: scf.for %[[J:[^ ]+]] =
// ALIAS: %[[ACTIVE:.*]] = tensor.extract %[[M]][%[[I]], %[[J]]]
// ALIAS: scf.if %[[ACTIVE]] {
// ALIAS: %[[VALUE:.*]] = tensor.extract %[[V]][%[[I]], %[[J]]]
// ALIAS: memref.store %[[VALUE]],
tt.func @varying_rows_store(%base: !tt.ptr<f32>, %v: tensor<2x4xf32>, %mask: tensor<2x4xi1>) {
  %cols = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %offset = tt.expand_dims %cols {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<1x4x!tt.ptr<f32>>
  %row = tt.addptr %p, %offset : tensor<1x4x!tt.ptr<f32>>, tensor<1x4xi32>
  %rows = tt.broadcast %row : tensor<1x4x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
  tt.store %rows, %v, %mask : tensor<2x4x!tt.ptr<f32>>
  tt.return
}
