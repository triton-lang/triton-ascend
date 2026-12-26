// RUN: triton-opt --triton-memory-access --triton-to-linalg --split-input-file %s | FileCheck %s

// The pointer repeats the same 64 addresses in every row. The row mask is
// independent of the column, so read the row once if any row is active.
// The original row mask still determines which result lanes receive other.
module {
  tt.func public @kernel_load_diff_axis_broadcast(%X_ptr: !tt.ptr<f32>, %Out_ptr: !tt.ptr<f32>, %M: i32) attributes {noinline = false} {
    %offsets = arith.constant dense<64> : tensor<256x1xi32>
    %val = arith.constant dense<7.000000e+00> : tensor<256x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %offsetx = tt.get_program_id x : i32
    %offsetx_0 = arith.muli %offsetx, %c256_i32 : i32
    %offsetx_1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %offsetx_2 = tt.splat %offsetx_0 : i32 -> tensor<256xi32>
    %offsetx_3 = arith.addi %offsetx_2, %offsetx_1 : tensor<256xi32>
    %offsety = tt.get_program_id y : i32
    %offsety_4 = arith.muli %offsety, %c64_i32 : i32
    %offsety_5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %offsety_6 = tt.splat %offsety_4 : i32 -> tensor<64xi32>
    %offsety_7 = arith.addi %offsety_6, %offsety_5 : tensor<64xi32>
    %ptr = tt.expand_dims %offsety_7 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %ptr_8 = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %ptr_9 = tt.addptr %ptr_8, %ptr : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %mask = tt.splat %M : i32 -> tensor<256xi32>
    %mask_10 = arith.cmpi slt, %offsetx_3, %mask : tensor<256xi32>
    %mask_11 = tt.expand_dims %mask_10 {axis = 1 : i32} : tensor<256xi1> -> tensor<256x1xi1>
    %val_12 = tt.broadcast %ptr_9 : tensor<1x64x!tt.ptr<f32>> -> tensor<256x64x!tt.ptr<f32>>
    %val_13 = tt.broadcast %mask_11 : tensor<256x1xi1> -> tensor<256x64xi1>
    %val_14 = tt.load %val_12, %val_13, %val : tensor<256x64x!tt.ptr<f32>>
    %offsets_15 = tt.expand_dims %offsetx_3 {axis = 1 : i32} : tensor<256xi32> -> tensor<256x1xi32>
    %offsets_16 = arith.muli %offsets_15, %offsets : tensor<256x1xi32>
    %offsets_17 = tt.broadcast %offsets_16 : tensor<256x1xi32> -> tensor<256x64xi32>
    %offsets_18 = tt.broadcast %ptr : tensor<1x64xi32> -> tensor<256x64xi32>
    %offsets_19 = arith.addi %offsets_17, %offsets_18 : tensor<256x64xi32>
    %0 = tt.splat %Out_ptr : !tt.ptr<f32> -> tensor<256x64x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offsets_19 : tensor<256x64x!tt.ptr<f32>>, tensor<256x64xi32>
    tt.store %1, %val_14 : tensor<256x64x!tt.ptr<f32>>
    tt.return
  }
}
// CHECK-LABEL: func.func @kernel_load_diff_axis_broadcast(
// CHECK: %[[PADDING:.*]] = arith.constant 7.000000e+00 : f32
// CHECK: %[[OTHER:.*]] = linalg.fill ins(%[[PADDING]] : f32) outs({{.*}} : tensor<256x64xf32>)
// CHECK-NOT: linalg.reduce
// CHECK: %[[ANY:.*]] = arith.cmpi sgt, {{.*}}, %c0 : index
// CHECK: %[[GUARDED:.*]] = scf.if %[[ANY]] -> (tensor<1x64xf32>) {
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} sizes: [1, 64], strides: [64, 1]
// CHECK: memref.copy %[[VIEW]], %[[TMP:[^ ]+]]
// CHECK: %[[SMALL:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<1x64xf32>
// CHECK: scf.yield %[[SMALL]]
// CHECK: } else {
// CHECK-NOT: memref.copy
// CHECK-NOT: memref.load
// CHECK: scf.yield
// CHECK: %[[ACTIVE:.*]] = tensor.extract_slice {{.*}}[0, 0] [%[[COUNT:[^,]+]], 64] [1, 1] : tensor<256x64xf32> to tensor<?x64xf32>
// CHECK: tensor.insert_slice %[[ACTIVE]] into %[[OTHER]][0, 0] [%[[COUNT]], 64] [1, 1] : tensor<?x64xf32> into tensor<256x64xf32>

// -----

// The same row mask with no explicit other operand.
module {
  tt.func public @kernel_load_diff_axis_broadcast_no_other(%X_ptr: !tt.ptr<f32>, %Out_ptr: !tt.ptr<f32>, %M: i32) attributes {noinline = false} {
    %offsets = arith.constant dense<64> : tensor<256x1xi32>
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %offsetx = tt.get_program_id x : i32
    %offsetx_0 = arith.muli %offsetx, %c256_i32 : i32
    %offsetx_1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %offsetx_2 = tt.splat %offsetx_0 : i32 -> tensor<256xi32>
    %offsetx_3 = arith.addi %offsetx_2, %offsetx_1 : tensor<256xi32>
    %offsety = tt.get_program_id y : i32
    %offsety_4 = arith.muli %offsety, %c64_i32 : i32
    %offsety_5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %offsety_6 = tt.splat %offsety_4 : i32 -> tensor<64xi32>
    %offsety_7 = arith.addi %offsety_6, %offsety_5 : tensor<64xi32>
    %ptr = tt.expand_dims %offsety_7 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %ptr_8 = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %ptr_9 = tt.addptr %ptr_8, %ptr : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %mask = tt.splat %M : i32 -> tensor<256xi32>
    %mask_10 = arith.cmpi slt, %offsetx_3, %mask : tensor<256xi32>
    %mask_11 = tt.expand_dims %mask_10 {axis = 1 : i32} : tensor<256xi1> -> tensor<256x1xi1>
    %val_12 = tt.broadcast %ptr_9 : tensor<1x64x!tt.ptr<f32>> -> tensor<256x64x!tt.ptr<f32>>
    %val_13 = tt.broadcast %mask_11 : tensor<256x1xi1> -> tensor<256x64xi1>
    %val_14 = tt.load %val_12, %val_13 : tensor<256x64x!tt.ptr<f32>>
    %offsets_15 = tt.expand_dims %offsetx_3 {axis = 1 : i32} : tensor<256xi32> -> tensor<256x1xi32>
    %offsets_16 = arith.muli %offsets_15, %offsets : tensor<256x1xi32>
    %offsets_17 = tt.broadcast %offsets_16 : tensor<256x1xi32> -> tensor<256x64xi32>
    %offsets_18 = tt.broadcast %ptr : tensor<1x64xi32> -> tensor<256x64xi32>
    %offsets_19 = arith.addi %offsets_17, %offsets_18 : tensor<256x64xi32>
    %0 = tt.splat %Out_ptr : !tt.ptr<f32> -> tensor<256x64x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offsets_19 : tensor<256x64x!tt.ptr<f32>>, tensor<256x64xi32>
    tt.store %1, %val_14 : tensor<256x64x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-LABEL: func.func @kernel_load_diff_axis_broadcast_no_other(
// CHECK: %[[PADDING:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[OTHER:.*]] = linalg.fill ins(%[[PADDING]] : f32) outs({{.*}} : tensor<256x64xf32>)
// CHECK-NOT: linalg.reduce
// CHECK: %[[ANY:.*]] = arith.cmpi sgt, {{.*}}, %c0 : index
// CHECK: %[[GUARDED:.*]] = scf.if %[[ANY]] -> (tensor<1x64xf32>) {
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} sizes: [1, 64], strides: [64, 1]
// CHECK: memref.copy %[[VIEW]], %[[TMP:[^ ]+]]
// CHECK: %[[SMALL:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<1x64xf32>
// CHECK: scf.yield %[[SMALL]]
// CHECK: } else {
// CHECK-NOT: memref.copy
// CHECK-NOT: memref.load
// CHECK: scf.yield
// CHECK: %[[ACTIVE:.*]] = tensor.extract_slice {{.*}}[0, 0] [%[[COUNT:[^,]+]], 64] [1, 1] : tensor<256x64xf32> to tensor<?x64xf32>
// CHECK: tensor.insert_slice %[[ACTIVE]] into %[[OTHER]][0, 0] [%[[COUNT]], 64] [1, 1] : tensor<?x64xf32> into tensor<256x64xf32>

// -----

// Here the frontend applies the column mask directly to a [1,64] load
// before broadcasting its result to all 256 output rows.
module {
  tt.func public @kernel_load_same_axis_broadcast(%X_ptr: !tt.ptr<f32>, %Out_ptr: !tt.ptr<f32>, %YM: i32) attributes {noinline = false} {
    %offsets = arith.constant dense<64> : tensor<256x1xi32>
    %val = arith.constant dense<0.000000e+00> : tensor<1x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %offsetx = tt.get_program_id x : i32
    %offsetx_0 = arith.muli %offsetx, %c256_i32 : i32
    %offsetx_1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %offsetx_2 = tt.splat %offsetx_0 : i32 -> tensor<256xi32>
    %offsetx_3 = arith.addi %offsetx_2, %offsetx_1 : tensor<256xi32>
    %offsety = tt.get_program_id y : i32
    %offsety_4 = arith.muli %offsety, %c64_i32 : i32
    %offsety_5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %offsety_6 = tt.splat %offsety_4 : i32 -> tensor<64xi32>
    %offsety_7 = arith.addi %offsety_6, %offsety_5 : tensor<64xi32>
    %ptr = tt.expand_dims %offsety_7 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %ptr_8 = tt.splat %X_ptr : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
    %ptr_9 = tt.addptr %ptr_8, %ptr : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
    %mask = tt.splat %YM : i32 -> tensor<64xi32>
    %mask_10 = arith.cmpi slt, %offsety_7, %mask : tensor<64xi32>
    %mask_11 = tt.expand_dims %mask_10 {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
    %val_12 = tt.load %ptr_9, %mask_11, %val : tensor<1x64x!tt.ptr<f32>>
    %offsets_13 = tt.expand_dims %offsetx_3 {axis = 1 : i32} : tensor<256xi32> -> tensor<256x1xi32>
    %offsets_14 = arith.muli %offsets_13, %offsets : tensor<256x1xi32>
    %offsets_15 = tt.broadcast %offsets_14 : tensor<256x1xi32> -> tensor<256x64xi32>
    %offsets_16 = tt.broadcast %ptr : tensor<1x64xi32> -> tensor<256x64xi32>
    %offsets_17 = arith.addi %offsets_15, %offsets_16 : tensor<256x64xi32>
    %0 = tt.splat %Out_ptr : !tt.ptr<f32> -> tensor<256x64x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offsets_17 : tensor<256x64x!tt.ptr<f32>>, tensor<256x64xi32>
    %2 = tt.broadcast %val_12 : tensor<1x64xf32> -> tensor<256x64xf32>
    tt.store %1, %2 : tensor<256x64x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-LABEL: func.func @kernel_load_same_axis_broadcast(
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast {{.*}} sizes: [1, 64], strides: [64, 1]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1x64xf32>
// CHECK: %[[READ:.*]] = memref.subview %[[SRC]][0, 0] [1, %[[LEN:[a-zA-Z0-9_]+]]] [1, 1]
// CHECK: %[[DST:.*]] = memref.subview %[[TMP]][0, 0] [1, %[[LEN]]] [1, 1]
// CHECK: memref.copy %[[READ]], %[[DST]]
// CHECK: %[[ONE_ROW:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<1x64xf32>
// CHECK: %[[OUTPUT:.*]] = memref.reinterpret_cast %arg3 {{.*}} sizes: [256, 64], strides: [64, 1]
// CHECK: %[[ROW_DATA:.*]] = tensor.collapse_shape %[[ONE_ROW]] {{.*}} : tensor<1x64xf32> into tensor<64xf32>
// CHECK: %[[TILE:.*]] = linalg.broadcast ins(%[[ROW_DATA]] : tensor<64xf32>) outs({{.*}} : tensor<256x64xf32>) dimensions = [0]
// CHECK: bufferization.materialize_in_destination %[[TILE]] in writable %[[OUTPUT]]
