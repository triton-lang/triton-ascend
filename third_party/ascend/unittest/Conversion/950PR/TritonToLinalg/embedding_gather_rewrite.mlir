// RUN: triton-opt %s --triton-to-unstructure='compile-on-910-95=true compile-mode=simd_simt_template enable-embedding-gather=true enable-row-scatter=true' \
// RUN:                --triton-to-linalg='compile-on-910-95=true compile-mode=simd_simt_template' --split-input-file \
// RUN: | FileCheck %s

// Row-wise fp32 gather (base + index[:, None] * ROW + columns[None, :]) with
// 128B rows: rewritten to ascend.gather_out_to_ub and lowered to a
// triton__gather_out_to_ub call.
// CHECK-LABEL: func.func @row_gather
// CHECK: func.func private @triton__gather_out_to_ub
// CHECK: call @triton__gather_out_to_ub
// CHECK-NOT: call @triton_indirect_load
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  tt.func public @row_gather(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                             %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                             %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c128 = arith.constant dense<128> : tensor<64x128xi32>
    %idx_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %idx_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %idx_ptr = tt.addptr %idx_base, %idx_range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %idx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>>
    %cols = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %idx_col = tt.expand_dims %idx : tensor<64xi32> -> tensor<64x1xi32>
    %cols_row = tt.expand_dims %cols : tensor<128xi32> -> tensor<1x128xi32>
    %idx_b = tt.broadcast %idx_col : tensor<64x1xi32> -> tensor<64x128xi32>
    %cols_b = tt.broadcast %cols_row : tensor<1x128xi32> -> tensor<64x128xi32>
    %row_off = arith.muli %idx_b, %c128 : tensor<64x128xi32>
    %offsets = arith.addi %row_off, %cols_b : tensor<64x128xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src_base, %offsets : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    %val = tt.load %src_ptr : tensor<64x128x!tt.ptr<f32>>
    %dst_base = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %cols_b : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    tt.store %dst_ptr, %val : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// Same access with a mask that is uniform along the row (invalid rows carry
// row number -1): rewritten. Masked-off rows get an out-of-range row number
// and nothing is gathered for them.
// CHECK-LABEL: func.func @row_gather_masked
// CHECK: call @triton__gather_out_to_ub
// CHECK-NOT: arith.select
// CHECK-NOT: call @triton_indirect_load
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  tt.func public @row_gather_masked(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                    %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                    %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c128 = arith.constant dense<128> : tensor<64x128xi32>
    %bound = arith.constant dense<64> : tensor<64xi32>
    %idx_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %idx_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %idx_ptr = tt.addptr %idx_base, %idx_range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %idx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>>
    %mask_row = arith.cmpi slt, %idx, %bound : tensor<64xi1>
    %cols = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %idx_col = tt.expand_dims %idx : tensor<64xi32> -> tensor<64x1xi32>
    %cols_row = tt.expand_dims %cols : tensor<128xi32> -> tensor<1x128xi32>
    %mask_col = tt.expand_dims %mask_row : tensor<64xi1> -> tensor<64x1xi1>
    %idx_b = tt.broadcast %idx_col : tensor<64x1xi32> -> tensor<64x128xi32>
    %cols_b = tt.broadcast %cols_row : tensor<1x128xi32> -> tensor<64x128xi32>
    %mask_b = tt.broadcast %mask_col : tensor<64x1xi1> -> tensor<64x128xi1>
    %row_off = arith.muli %idx_b, %c128 : tensor<64x128xi32>
    %offsets = arith.addi %row_off, %cols_b : tensor<64x128xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src_base, %offsets : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    %val = tt.load %src_ptr, %mask_b : tensor<64x128x!tt.ptr<f32>>
    %dst_base = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %cols_b : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    tt.store %dst_ptr, %val : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// Row mask with `other`: the gather is followed by a select that fills the
// masked-off rows.
// CHECK-LABEL: func.func @row_gather_masked_other
// CHECK: call @triton__gather_out_to_ub
// CHECK: arith.select
// CHECK-NOT: call @triton_indirect_load
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  tt.func public @row_gather_masked_other(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                          %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %c128 = arith.constant dense<128> : tensor<64x128xi32>
    %bound = arith.constant dense<64> : tensor<64xi32>
    %other_v = arith.constant dense<0.000000e+00> : tensor<64x128xf32>
    %idx_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %idx_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %idx_ptr = tt.addptr %idx_base, %idx_range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %idx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>>
    %mask_row = arith.cmpi slt, %idx, %bound : tensor<64xi1>
    %cols = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %idx_col = tt.expand_dims %idx : tensor<64xi32> -> tensor<64x1xi32>
    %cols_row = tt.expand_dims %cols : tensor<128xi32> -> tensor<1x128xi32>
    %mask_col = tt.expand_dims %mask_row : tensor<64xi1> -> tensor<64x1xi1>
    %idx_b = tt.broadcast %idx_col : tensor<64x1xi32> -> tensor<64x128xi32>
    %cols_b = tt.broadcast %cols_row : tensor<1x128xi32> -> tensor<64x128xi32>
    %mask_b = tt.broadcast %mask_col : tensor<64x1xi1> -> tensor<64x128xi1>
    %row_off = arith.muli %idx_b, %c128 : tensor<64x128xi32>
    %offsets = arith.addi %row_off, %cols_b : tensor<64x128xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src_base, %offsets : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    %val = tt.load %src_ptr, %mask_b, %other_v : tensor<64x128x!tt.ptr<f32>>
    %dst_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %cols_b : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    tt.store %dst_ptr, %val : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// A mask that varies along the row cannot skip whole rows: not rewritten.
// CHECK-LABEL: func.func @row_gather_column_mask
// CHECK-NOT: call @triton__gather_out_to_ub
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  tt.func public @row_gather_column_mask(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                          %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %c128 = arith.constant dense<128> : tensor<64x128xi32>
    %limit = arith.constant dense<100> : tensor<128xi32>
    %idx_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %idx_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %idx_ptr = tt.addptr %idx_base, %idx_range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %idx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>>
    %cols = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %mask_col = arith.cmpi slt, %cols, %limit : tensor<128xi1>
    %mask_row = tt.expand_dims %mask_col : tensor<128xi1> -> tensor<1x128xi1>
    %mask_b = tt.broadcast %mask_row : tensor<1x128xi1> -> tensor<64x128xi1>
    %idx_col = tt.expand_dims %idx : tensor<64xi32> -> tensor<64x1xi32>
    %cols_row = tt.expand_dims %cols : tensor<128xi32> -> tensor<1x128xi32>
    %idx_b = tt.broadcast %idx_col : tensor<64x1xi32> -> tensor<64x128xi32>
    %cols_b = tt.broadcast %cols_row : tensor<1x128xi32> -> tensor<64x128xi32>
    %row_off = arith.muli %idx_b, %c128 : tensor<64x128xi32>
    %offsets = arith.addi %row_off, %cols_b : tensor<64x128xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src_base, %offsets : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    %val = tt.load %src_ptr, %mask_b : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// Row-wise masked scatter (base + index[:, None] * ROW + columns[None, :]):
// rewritten to ascend.scatter_ub_to_out.
// CHECK-LABEL: func.func @row_scatter_masked
// CHECK: func.func private @triton_scatter_ub_to_out
// CHECK: call @triton_scatter_ub_to_out
// CHECK-NOT: call @triton_indirect_store
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  tt.func public @row_scatter_masked(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                      %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                      %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c128 = arith.constant dense<128> : tensor<64x128xi32>
    %bound = arith.constant dense<64> : tensor<64xi32>
    %idx_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %idx_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %idx_ptr = tt.addptr %idx_base, %idx_range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %idx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>>
    %mask_row = arith.cmpi slt, %idx, %bound : tensor<64xi1>
    %cols = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %idx_col = tt.expand_dims %idx : tensor<64xi32> -> tensor<64x1xi32>
    %cols_row = tt.expand_dims %cols : tensor<128xi32> -> tensor<1x128xi32>
    %mask_col = tt.expand_dims %mask_row : tensor<64xi1> -> tensor<64x1xi1>
    %idx_b = tt.broadcast %idx_col : tensor<64x1xi32> -> tensor<64x128xi32>
    %cols_b = tt.broadcast %cols_row : tensor<1x128xi32> -> tensor<64x128xi32>
    %mask_b = tt.broadcast %mask_col : tensor<64x1xi1> -> tensor<64x128xi1>
    %row_off = arith.muli %idx_b, %c128 : tensor<64x128xi32>
    %offsets = arith.addi %row_off, %cols_b : tensor<64x128xi32>
    %val_base = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %val_ptr = tt.addptr %val_base, %cols_b : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    %val = tt.load %val_ptr : tensor<64x128x!tt.ptr<f32>>
    %dst_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %offsets : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    tt.store %dst_ptr, %val, %mask_b : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// Unmasked row-wise scatter.
// CHECK-LABEL: func.func @row_scatter
// CHECK: call @triton_scatter_ub_to_out
// CHECK-NOT: call @triton_indirect_store
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  tt.func public @row_scatter(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                               %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                               %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c128 = arith.constant dense<128> : tensor<64x128xi32>
    %idx_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %idx_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %idx_ptr = tt.addptr %idx_base, %idx_range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %idx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>>
    %cols = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %idx_col = tt.expand_dims %idx : tensor<64xi32> -> tensor<64x1xi32>
    %cols_row = tt.expand_dims %cols : tensor<128xi32> -> tensor<1x128xi32>
    %idx_b = tt.broadcast %idx_col : tensor<64x1xi32> -> tensor<64x128xi32>
    %cols_b = tt.broadcast %cols_row : tensor<1x128xi32> -> tensor<64x128xi32>
    %row_off = arith.muli %idx_b, %c128 : tensor<64x128xi32>
    %offsets = arith.addi %row_off, %cols_b : tensor<64x128xi32>
    %val_base = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %val_ptr = tt.addptr %val_base, %cols_b : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    %val = tt.load %val_ptr : tensor<64x128x!tt.ptr<f32>>
    %dst_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %offsets : tensor<64x128x!tt.ptr<f32>>, tensor<64x128xi32>
    tt.store %dst_ptr, %val : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// 16-element (64B) rows stay on the existing lowering.
// CHECK-LABEL: func.func @row_gather_short_row
// CHECK-NOT: call @triton__gather_out_to_ub
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  tt.func public @row_gather_short_row(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                        %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                        %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c16 = arith.constant dense<16> : tensor<64x16xi32>
    %idx_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %idx_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %idx_ptr = tt.addptr %idx_base, %idx_range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %idx = tt.load %idx_ptr : tensor<64x!tt.ptr<i32>>
    %cols = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %idx_col = tt.expand_dims %idx : tensor<64xi32> -> tensor<64x1xi32>
    %cols_row = tt.expand_dims %cols : tensor<16xi32> -> tensor<1x16xi32>
    %idx_b = tt.broadcast %idx_col : tensor<64x1xi32> -> tensor<64x16xi32>
    %cols_b = tt.broadcast %cols_row : tensor<1x16xi32> -> tensor<64x16xi32>
    %row_off = arith.muli %idx_b, %c16 : tensor<64x16xi32>
    %offsets = arith.addi %row_off, %cols_b : tensor<64x16xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src_base, %offsets : tensor<64x16x!tt.ptr<f32>>, tensor<64x16xi32>
    %val = tt.load %src_ptr : tensor<64x16x!tt.ptr<f32>>
    %dst_base = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %cols_b : tensor<64x16x!tt.ptr<f32>>, tensor<64x16xi32>
    tt.store %dst_ptr, %val : tensor<64x16x!tt.ptr<f32>>
    tt.return
  }
}
