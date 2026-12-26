// RUN: triton-opt '--discrete-mask-access-conversion=compile-on-910-95=true compile-mode=simd_simt_template' --split-input-file --verify-each %s | FileCheck %s

// A two-dimensional tile with strides [8, 1] is a flat 32-byte interval. The
// flat bound becomes the load mask; the row predicate is restored with select
// before the generic discrete-mask path sends the load to the SIMT template.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: tt.func public @contiguous_2d_prefix
  // CHECK-NOT: MixCompileDiscreteMask
  // CHECK: %[[LOAD:.*]] = tt.load %{{.*}}, %{{.*}}, %{{.*}} {was_bool_to_int8 = true} : tensor<32x!tt.ptr<i8>>
  // CHECK: %[[TILE:.*]] = tt.reshape %[[LOAD]] : tensor<32xi8> -> tensor<4x8xi8>
  // CHECK: arith.select {{.*}}, %[[TILE]]
  tt.func public @contiguous_2d_prefix(%src: !tt.ptr<i1>, %out: !tt.ptr<i8>,
                                        %rows: i32, %values: i32) {
    %c8 = arith.constant dense<8> : tensor<4x1xi64>
    %other = arith.constant dense<0> : tensor<4x8xi8>
    %row32 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %row = arith.extsi %row32 : tensor<4xi32> to tensor<4xi64>
    %rowLimit = arith.extsi %rows : i32 to i64
    %rowLimits = tt.splat %rowLimit : i64 -> tensor<4xi64>
    %rowMask = arith.cmpi slt, %row, %rowLimits : tensor<4xi64>
    %rowExpanded = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi64> -> tensor<4x1xi64>
    %rowScaled = arith.muli %rowExpanded, %c8 : tensor<4x1xi64>
    %rowOffsets = tt.broadcast %rowScaled : tensor<4x1xi64> -> tensor<4x8xi64>
    %column32 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %columnExpanded = tt.expand_dims %column32 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %column = arith.extsi %columnExpanded : tensor<1x8xi32> to tensor<1x8xi64>
    %columnOffsets = tt.broadcast %column : tensor<1x8xi64> -> tensor<4x8xi64>
    %offsets = arith.addi %rowOffsets, %columnOffsets : tensor<4x8xi64>
    %rowMaskExpanded = tt.expand_dims %rowMask {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %rowMasks = tt.broadcast %rowMaskExpanded : tensor<4x1xi1> -> tensor<4x8xi1>
    %flatLimit = arith.extsi %values : i32 to i64
    %flatLimits = tt.splat %flatLimit : i64 -> tensor<4x8xi64>
    %flatMask = arith.cmpi slt, %offsets, %flatLimits : tensor<4x8xi64>
    %mask = arith.andi %rowMasks, %flatMask : tensor<4x8xi1>
    %base = tt.splat %src : !tt.ptr<i1> -> tensor<4x8x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %offsets : tensor<4x8x!tt.ptr<i1>>, tensor<4x8xi64>
    %bytePtr = tt.bitcast %ptr : tensor<4x8x!tt.ptr<i1>> -> tensor<4x8x!tt.ptr<i8>>
    %loaded = tt.load %bytePtr, %mask, %other {was_bool_to_int8 = true} : tensor<4x8x!tt.ptr<i8>>
    %outBase = tt.splat %out : !tt.ptr<i8> -> tensor<4x8x!tt.ptr<i8>>
    %outPtr = tt.addptr %outBase, %offsets : tensor<4x8x!tt.ptr<i8>>, tensor<4x8xi64>
    tt.store %outPtr, %loaded : tensor<4x8x!tt.ptr<i8>>
    tt.return
  }
}

// -----

// Strides [16, 1] leave gaps and must not be flattened as a contiguous tile.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: tt.func public @noncontiguous_2d_prefix
  // CHECK: tt.load %{{.*}}, %{{.*}}, %{{.*}} {MixCompileDiscreteMask} : tensor<4x8x!tt.ptr<i32>>
  tt.func public @noncontiguous_2d_prefix(%src: !tt.ptr<i32>, %out: !tt.ptr<i32>,
                                           %rows: i32, %values: i32) {
    %c16 = arith.constant dense<16> : tensor<4x1xi32>
    %other = arith.constant dense<0> : tensor<4x8xi32>
    %row = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %rowLimits = tt.splat %rows : i32 -> tensor<4xi32>
    %rowMask = arith.cmpi slt, %row, %rowLimits : tensor<4xi32>
    %rowExpanded = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %rowScaled = arith.muli %rowExpanded, %c16 : tensor<4x1xi32>
    %rowOffsets = tt.broadcast %rowScaled : tensor<4x1xi32> -> tensor<4x8xi32>
    %column = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %columnExpanded = tt.expand_dims %column {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %columnOffsets = tt.broadcast %columnExpanded : tensor<1x8xi32> -> tensor<4x8xi32>
    %offsets = arith.addi %rowOffsets, %columnOffsets : tensor<4x8xi32>
    %rowMaskExpanded = tt.expand_dims %rowMask {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %rowMasks = tt.broadcast %rowMaskExpanded : tensor<4x1xi1> -> tensor<4x8xi1>
    %flatLimits = tt.splat %values : i32 -> tensor<4x8xi32>
    %flatMask = arith.cmpi slt, %offsets, %flatLimits : tensor<4x8xi32>
    %mask = arith.andi %rowMasks, %flatMask : tensor<4x8xi1>
    %base = tt.splat %src : !tt.ptr<i32> -> tensor<4x8x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %offsets : tensor<4x8x!tt.ptr<i32>>, tensor<4x8xi32>
    %loaded = tt.load %ptr, %mask, %other : tensor<4x8x!tt.ptr<i32>>
    %outBase = tt.splat %out : !tt.ptr<i32> -> tensor<4x8x!tt.ptr<i32>>
    %outPtr = tt.addptr %outBase, %offsets : tensor<4x8x!tt.ptr<i32>>, tensor<4x8xi32>
    tt.store %outPtr, %loaded : tensor<4x8x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// Additional non-prefix predicates stay exact by being re-applied with select.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: tt.func public @extra_mask_via_select
  // CHECK-NOT: MixCompileDiscreteMask
  // CHECK: %[[LOAD:.*]] = tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<32x!tt.ptr<i32>>
  // CHECK: %[[TILE:.*]] = tt.reshape %[[LOAD]] : tensor<32xi32> -> tensor<4x8xi32>
  // CHECK: arith.select {{.*}}, %[[TILE]]
  tt.func public @extra_mask_via_select(%src: !tt.ptr<i32>, %out: !tt.ptr<i32>,
                                        %rows: i32, %values: i32) {
    %c8 = arith.constant dense<8> : tensor<4x1xi32>
    %zero = arith.constant dense<0> : tensor<4x8xi32>
    %row = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %rowLimits = tt.splat %rows : i32 -> tensor<4xi32>
    %rowMask = arith.cmpi slt, %row, %rowLimits : tensor<4xi32>
    %rowExpanded = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %rowScaled = arith.muli %rowExpanded, %c8 : tensor<4x1xi32>
    %rowOffsets = tt.broadcast %rowScaled : tensor<4x1xi32> -> tensor<4x8xi32>
    %column = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %columnExpanded = tt.expand_dims %column {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %columnOffsets = tt.broadcast %columnExpanded : tensor<1x8xi32> -> tensor<4x8xi32>
    %offsets = arith.addi %rowOffsets, %columnOffsets : tensor<4x8xi32>
    %rowMaskExpanded = tt.expand_dims %rowMask {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %rowMasks = tt.broadcast %rowMaskExpanded : tensor<4x1xi1> -> tensor<4x8xi1>
    %flatLimits = tt.splat %values : i32 -> tensor<4x8xi32>
    %flatMask = arith.cmpi slt, %offsets, %flatLimits : tensor<4x8xi32>
    %prefixMask = arith.andi %rowMasks, %flatMask : tensor<4x8xi1>
    %extraMask = arith.cmpi sgt, %offsets, %zero : tensor<4x8xi32>
    %mask = arith.andi %prefixMask, %extraMask : tensor<4x8xi1>
    %base = tt.splat %src : !tt.ptr<i32> -> tensor<4x8x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %offsets : tensor<4x8x!tt.ptr<i32>>, tensor<4x8xi32>
    %loaded = tt.load %ptr, %mask, %zero : tensor<4x8x!tt.ptr<i32>>
    %outBase = tt.splat %out : !tt.ptr<i32> -> tensor<4x8x!tt.ptr<i32>>
    %outPtr = tt.addptr %outBase, %offsets : tensor<4x8x!tt.ptr<i32>>, tensor<4x8xi32>
    tt.store %outPtr, %loaded : tensor<4x8x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// A dynamic i64 row bound is the shape produced by the bit-pack kernel, whose
// row offsets are global rather than tile-local. This must flatten without any
// assumption about the bound magnitude.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: tt.func public @i64_row_bound
  // CHECK-NOT: MixCompileDiscreteMask
  // CHECK: %[[LOAD:.*]] = tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<32x!tt.ptr<i32>>
  // CHECK: %[[TILE:.*]] = tt.reshape %[[LOAD]] : tensor<32xi32> -> tensor<4x8xi32>
  // CHECK: arith.select {{.*}}, %[[TILE]]
  tt.func public @i64_row_bound(%src: !tt.ptr<i32>, %out: !tt.ptr<i32>,
                                %rows: i64, %values: i64) {
    %c8 = arith.constant dense<8> : tensor<4x1xi64>
    %other = arith.constant dense<0> : tensor<4x8xi32>
    %row32 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %row = arith.extsi %row32 : tensor<4xi32> to tensor<4xi64>
    %rowLimits = tt.splat %rows : i64 -> tensor<4xi64>
    %rowMask = arith.cmpi slt, %row, %rowLimits : tensor<4xi64>
    %rowExpanded = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi64> -> tensor<4x1xi64>
    %rowScaled = arith.muli %rowExpanded, %c8 : tensor<4x1xi64>
    %rowOffsets = tt.broadcast %rowScaled : tensor<4x1xi64> -> tensor<4x8xi64>
    %column32 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %columnExpanded = tt.expand_dims %column32 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %column = arith.extsi %columnExpanded : tensor<1x8xi32> to tensor<1x8xi64>
    %columnOffsets = tt.broadcast %column : tensor<1x8xi64> -> tensor<4x8xi64>
    %offsets = arith.addi %rowOffsets, %columnOffsets : tensor<4x8xi64>
    %rowMaskExpanded = tt.expand_dims %rowMask {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %rowMasks = tt.broadcast %rowMaskExpanded : tensor<4x1xi1> -> tensor<4x8xi1>
    %flatLimits = tt.splat %values : i64 -> tensor<4x8xi64>
    %flatMask = arith.cmpi slt, %offsets, %flatLimits : tensor<4x8xi64>
    %mask = arith.andi %rowMasks, %flatMask : tensor<4x8xi1>
    %base = tt.splat %src : !tt.ptr<i32> -> tensor<4x8x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %offsets : tensor<4x8x!tt.ptr<i32>>, tensor<4x8xi64>
    %loaded = tt.load %ptr, %mask, %other : tensor<4x8x!tt.ptr<i32>>
    %outBase = tt.splat %out : !tt.ptr<i32> -> tensor<4x8x!tt.ptr<i32>>
    %outPtr = tt.addptr %outBase, %offsets : tensor<4x8x!tt.ptr<i32>>, tensor<4x8xi64>
    tt.store %outPtr, %loaded : tensor<4x8x!tt.ptr<i32>>
    tt.return
  }
}
