// RUN: triton-opt %s --discrete-mask-access-conversion --triton-to-unstructure --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s --implicit-check-not=tensor.extract

// Both batches use the same four row IDs. Keep the batch axis in the copy.
// An invalid ID must set the row extent to zero using the existing index read.
// CHECK-LABEL: func.func @batched_gather(
// CHECK: %[[ID32:.*]] = tensor.extract %{{.*}}[%{{.*}}] {{.*}} : tensor<4xi32>
// CHECK: %[[ID:.*]] = arith.extsi %[[ID32]] : i32 to i64
// CHECK: %[[LO:.*]] = arith.cmpi sge, %[[ID]],
// CHECK: %[[HI:.*]] = arith.cmpi slt, %[[ID]],
// CHECK: %[[VALID:.*]] = arith.andi %[[LO]], %[[HI]]
// CHECK: %[[LIMIT:.*]] = arith.index_castui %[[VALID]] : i1 to index
// CHECK: %[[CLIP:.*]] = arith.minsi %{{.*}}, %[[LIMIT]] : index
// CHECK: %[[HEIGHT:.*]] = arith.maxsi %[[CLIP]],
// CHECK: %[[SRC:.*]] = memref.subview %{{.*}}[0, 0, 0] [2, %[[HEIGHT]], %{{.*}}] [1, 1, 1] : memref<2x1x64xf16
// CHECK: memref.copy %[[SRC]],
// CHECK: tensor.extract_slice {{.*}} : tensor<2x4x64xf16> to tensor<2x?x?xf16>
tt.func public @batched_gather(%src: !tt.ptr<f16>, %ids: !tt.ptr<i32>, %dst: !tt.ptr<f16>, %num_src: i32, %num_out: i32, %width: i32) {
  %zero = arith.constant dense<0.000000e+00> : tensor<2x4x64xf16>
  %step = arith.constant 64 : i32
  %start_col = arith.constant 0 : i32
  %zeros = arith.constant dense<0> : tensor<4xi64>
  %missing = arith.constant dense<-1> : tensor<4xi32>
  %rows_per_tile = arith.constant 4 : i64
  %batch_i32 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
  %batch = arith.extsi %batch_i32 : tensor<2xi32> to tensor<2xi64>
  %pid = tt.get_program_id x : i32
  %pid64 = arith.extsi %pid : i32 to i64
  %first_row = arith.muli %pid64, %rows_per_tile : i64
  %lanes = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %lanes64 = arith.extsi %lanes : tensor<4xi32> to tensor<4xi64>
  %origin = tt.splat %first_row : i64 -> tensor<4xi64>
  %rows = arith.addi %origin, %lanes64 : tensor<4xi64>
  %nout64 = arith.extsi %num_out : i32 to i64
  %out_limit = tt.splat %nout64 : i64 -> tensor<4xi64>
  %in_bounds = arith.cmpi slt, %rows, %out_limit : tensor<4xi64>
  %ids_base = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %ids_ptr = tt.addptr %ids_base, %rows : tensor<4x!tt.ptr<i32>>, tensor<4xi64>
  %ids32 = tt.load %ids_ptr, %in_bounds, %missing : tensor<4x!tt.ptr<i32>>
  %index = arith.extsi %ids32 : tensor<4xi32> to tensor<4xi64>

  %lo = arith.cmpi sge, %index, %zeros : tensor<4xi64>
  %nsrc64 = arith.extsi %num_src : i32 to i64
  %src_limit = tt.splat %nsrc64 : i64 -> tensor<4xi64>
  %hi = arith.cmpi slt, %index, %src_limit : tensor<4xi64>
  %valid = arith.andi %lo, %hi : tensor<4xi1>

  %col_lanes = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %out1 = tt.expand_dims %in_bounds {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
  %out2 = tt.expand_dims %out1 {axis = 2 : i32} : tensor<1x4xi1> -> tensor<1x4x1xi1>
  %widths = tt.splat %width : i32 -> tensor<1x1x64xi32>
  %out_rows = tt.broadcast %out2 : tensor<1x4x1xi1> -> tensor<1x4x64xi1>

  %batch1 = tt.expand_dims %batch {axis = 1 : i32} : tensor<2xi64> -> tensor<2x1xi64>
  %batch2 = tt.expand_dims %batch1 {axis = 2 : i32} : tensor<2x1xi64> -> tensor<2x1x1xi64>
  %src_rows_per_batch = tt.splat %nsrc64 : i64 -> tensor<2x1x1xi64>
  %first_src = arith.muli %batch2, %src_rows_per_batch : tensor<2x1x1xi64>
  %idx1 = tt.expand_dims %index {axis = 0 : i32} : tensor<4xi64> -> tensor<1x4xi64>
  %idx2 = tt.expand_dims %idx1 {axis = 2 : i32} : tensor<1x4xi64> -> tensor<1x4x1xi64>
  %src_batches = tt.broadcast %first_src : tensor<2x1x1xi64> -> tensor<2x4x1xi64>
  %indices = tt.broadcast %idx2 : tensor<1x4x1xi64> -> tensor<2x4x1xi64>
  %src_rows = arith.addi %src_batches, %indices : tensor<2x4x1xi64>
  %width64 = arith.extsi %width : i32 to i64
  %stride = tt.splat %width64 : i64 -> tensor<2x4x1xi64>
  %src_offsets = arith.muli %src_rows, %stride : tensor<2x4x1xi64>
  %src_tile = tt.broadcast %src_offsets : tensor<2x4x1xi64> -> tensor<2x4x64xi64>

  %out_rows_per_batch = tt.splat %nout64 : i64 -> tensor<2x1x1xi64>
  %first_out = arith.muli %batch2, %out_rows_per_batch : tensor<2x1x1xi64>
  %row1 = tt.expand_dims %rows {axis = 0 : i32} : tensor<4xi64> -> tensor<1x4xi64>
  %row2 = tt.expand_dims %row1 {axis = 2 : i32} : tensor<1x4xi64> -> tensor<1x4x1xi64>
  %out_batches = tt.broadcast %first_out : tensor<2x1x1xi64> -> tensor<2x4x1xi64>
  %output_rows = tt.broadcast %row2 : tensor<1x4x1xi64> -> tensor<2x4x1xi64>
  %dst_rows = arith.addi %out_batches, %output_rows : tensor<2x4x1xi64>
  %dst_offsets = arith.muli %dst_rows, %stride : tensor<2x4x1xi64>
  %dst_tile = tt.broadcast %dst_offsets : tensor<2x4x1xi64> -> tensor<2x4x64xi64>
  %valid1 = tt.expand_dims %valid {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
  %valid2 = tt.expand_dims %valid1 {axis = 2 : i32} : tensor<1x4xi1> -> tensor<1x4x1xi1>
  %valid_rows = tt.broadcast %valid2 : tensor<1x4x1xi1> -> tensor<1x4x64xi1>
  %src_base = tt.splat %src : !tt.ptr<f16> -> tensor<2x4x64x!tt.ptr<f16>>
  %dst_base = tt.splat %dst : !tt.ptr<f16> -> tensor<2x4x64x!tt.ptr<f16>>

  scf.for %start = %start_col to %width step %step  : i32 {
    %col_base = tt.splat %start : i32 -> tensor<64xi32>
    %cols = arith.addi %col_base, %col_lanes : tensor<64xi32>
    %col1 = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %col2 = tt.expand_dims %col1 {axis = 1 : i32} : tensor<1x64xi32> -> tensor<1x1x64xi32>
    %prefix = arith.cmpi slt, %col2, %widths : tensor<1x1x64xi32>
    %col_mask = tt.broadcast %prefix : tensor<1x1x64xi1> -> tensor<1x4x64xi1>
    %bounds = arith.andi %out_rows, %col_mask : tensor<1x4x64xi1>
    %cols64 = arith.extsi %col2 : tensor<1x1x64xi32> to tensor<1x1x64xi64>
    %col_offsets = tt.broadcast %cols64 : tensor<1x1x64xi64> -> tensor<2x4x64xi64>
    %src_off = arith.addi %src_tile, %col_offsets : tensor<2x4x64xi64>
    %dst_off = arith.addi %dst_tile, %col_offsets : tensor<2x4x64xi64>
    %safe = arith.andi %bounds, %valid_rows : tensor<1x4x64xi1>
    %src_ptr = tt.addptr %src_base, %src_off : tensor<2x4x64x!tt.ptr<f16>>, tensor<2x4x64xi64>
    %read_mask = tt.broadcast %safe : tensor<1x4x64xi1> -> tensor<2x4x64xi1>
    %values = tt.load %src_ptr, %read_mask, %zero : tensor<2x4x64x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_base, %dst_off : tensor<2x4x64x!tt.ptr<f16>>, tensor<2x4x64xi64>
    %write_mask = tt.broadcast %bounds : tensor<1x4x64xi1> -> tensor<2x4x64xi1>
    tt.store %dst_ptr, %values, %write_mask : tensor<2x4x64x!tt.ptr<f16>>
  }
  tt.return
}
