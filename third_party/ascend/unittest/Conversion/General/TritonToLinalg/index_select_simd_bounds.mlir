// RUN: triton-opt --triton-to-linalg="named-ops=True" --split-input-file %s | FileCheck %s

// Static in-bounds read must keep the zero-overhead fast path (no fill, no scf.if).
// CHECK-LABEL: func.func @index_select_simd_static_in_bounds
// CHECK: %[[OUT:.*]] = memref.alloc() : memref<4x16xf32>
// CHECK: memref.reinterpret_cast {{.*}} : memref<?xf32> to memref<?x16xf32
// CHECK-NOT: linalg.fill
// CHECK-NOT: scf.if
// CHECK: scf.for
// CHECK: %[[SRC_SV:.*]] = memref.subview {{.*}}[{{.*}}, 0] [1, 16] [1, 1] : memref<?x16xf32{{.*}}> to memref<1x16xf32, strided<[16, 1], offset: ?>>
// CHECK: %[[DST_SV:.*]] = memref.subview %[[OUT]][{{.*}}, 0] [1, 16] [1, 1] : memref<4x16xf32> to memref<1x16xf32, strided<[16, 1], offset: ?>>
// CHECK: annotation.mark %[[DST_SV]] {hfusion.stride_align_dims = array<i32: 0>, hfusion.stride_align_value_in_byte = array<i32: 32>}
// CHECK: memref.copy %[[SRC_SV]], %[[DST_SV]] : memref<1x16xf32, strided<[16, 1], offset: ?>> to memref<1x16xf32, strided<[16, 1], offset: ?>>
// CHECK: } {hivm.parallel_loop}
// CHECK: bufferization.to_tensor %[[OUT]] restrict writable {index_select_simd} : memref<4x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_static_in_bounds(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
    %c0 = arith.constant 0 : index
    %c-1 = arith.constant -1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %indices = arith.constant dense<[7, 0, 3, 5]> : tensor<4xi32>
    %result = ascend.index_select_simd %src, %indices, 0, [%c8, %c16], [%c-1, %c0], [-1, 16] : !tt.ptr<f32>, tensor<4xi32> -> tensor<4x16xf32>
    %offsets = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %dst_ptrs = tt.addptr %dsts, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %flat = tt.reshape %result : tensor<4x16xf32> -> tensor<64xf32>
    tt.store %dst_ptrs, %flat : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Static oversized read (including index_cast of i32 constexprs emitted by the
// Python frontend) must zero-fill outputBuffer before the loop and clamp the
// subview copy length to src_shape - src_offset (16 - 8 = 8).
// CHECK-LABEL: func.func @index_select_simd_static_oversized
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[OUT:.*]] = memref.alloc() : memref<4x16xf32>
// CHECK: %[[SRC_MEM:.*]] = memref.reinterpret_cast {{.*}} : memref<?xf32> to memref<?x16xf32
// CHECK: linalg.fill ins(%[[ZERO]] : f32) outs(%[[OUT]] : memref<4x16xf32>)
// CHECK-NOT: scf.if
// CHECK: scf.for
// CHECK: %[[SRC_SV:.*]] = memref.subview %[[SRC_MEM]][{{.*}}, 8] [1, 8] [1, 1] : memref<?x16xf32{{.*}}> to memref<1x8xf32, strided<[16, 1], offset: ?>>
// CHECK: %[[DST_SV:.*]] = memref.subview %[[OUT]][{{.*}}, 0] [1, 8] [1, 1] : memref<4x16xf32> to memref<1x8xf32, strided<[16, 1], offset: ?>>
// CHECK: annotation.mark %[[DST_SV]] {hfusion.stride_align_dims = array<i32: 0>, hfusion.stride_align_value_in_byte = array<i32: 32>}
// CHECK: memref.copy %[[SRC_SV]], %[[DST_SV]] : memref<1x8xf32, strided<[16, 1], offset: ?>> to memref<1x8xf32, strided<[16, 1], offset: ?>>
// CHECK: } {hivm.parallel_loop}
// CHECK: bufferization.to_tensor %[[OUT]] restrict writable {index_select_simd} : memref<4x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_static_oversized(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
    %c-1_i32 = arith.constant -1 : i32
    %c8_i32 = arith.constant 8 : i32
    %c16_i32 = arith.constant 16 : i32
    %c-1 = arith.index_cast %c-1_i32 : i32 to index
    %c8 = arith.index_cast %c8_i32 : i32 to index
    %c16 = arith.index_cast %c16_i32 : i32 to index
    %indices = arith.constant dense<[7, 0, 3, 5]> : tensor<4xi32>
    %result = ascend.index_select_simd %src, %indices, 0, [%c8, %c16], [%c-1, %c8], [-1, 16] : !tt.ptr<f32>, tensor<4xi32> -> tensor<4x16xf32>
    %offsets = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %dst_ptrs = tt.addptr %dsts, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %flat = tt.reshape %result : tensor<4x16xf32> -> tensor<64xf32>
    tt.store %dst_ptrs, %flat : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Static completely out-of-bounds offset (src_offset >= src_shape) must only
// zero-fill the output buffer and skip loop/subview/copy emission completely.
// CHECK-LABEL: func.func @index_select_simd_static_oob_empty
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[OUT:.*]] = memref.alloc() : memref<4x16xf32>
// CHECK: linalg.fill ins(%[[ZERO]] : f32) outs(%[[OUT]] : memref<4x16xf32>)
// CHECK-NOT: memref.subview
// CHECK-NOT: memref.copy
// CHECK-NOT: scf.for
// CHECK: bufferization.to_tensor %[[OUT]] restrict writable {index_select_simd} : memref<4x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_static_oob_empty(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
    %c-1 = arith.constant -1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %indices = arith.constant dense<[7, 0, 3, 5]> : tensor<4xi32>
    %result = ascend.index_select_simd %src, %indices, 0, [%c8, %c16], [%c-1, %c16], [-1, 16] : !tt.ptr<f32>, tensor<4xi32> -> tensor<4x16xf32>
    %offsets = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %dst_ptrs = tt.addptr %dsts, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %flat = tt.reshape %result : tensor<4x16xf32> -> tensor<64xf32>
    tt.store %dst_ptrs, %flat : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Dynamic src_shape and src_offset must clamp loop-invariantly, define zeroVal
// outside the unlikely zero-fill branch, and wrap scf.for {hivm.parallel_loop}
// externally (never placing scf.if inside the parallel loop).
// CHECK-LABEL: func.func @index_select_simd_dynamic_bounds
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[OUT:.*]] = memref.alloc() : memref<4x16xf32>
// CHECK: %[[SRC_MEM:.*]] = memref.reinterpret_cast {{.*}} : memref<?xf32> to memref<?x?xf32
// CHECK: %[[CLAMPED_OFF:.*]] = arith.maxsi %{{.*}}, %[[C0]] : index
// CHECK: %[[DIFF:.*]] = arith.subi %{{.*}}, %[[CLAMPED_OFF]] : index
// CHECK: %[[REM:.*]] = arith.maxsi %[[DIFF]], %[[C0]] : index
// CHECK: %[[COPY_SZ:.*]] = arith.minsi %[[REM]], %[[C16]] : index
// CHECK: %[[NEEDS_FILL:.*]] = arith.cmpi slt, %[[COPY_SZ]], %[[C16]] : index
// CHECK: %[[HAS_VALID:.*]] = arith.cmpi sgt, %[[COPY_SZ]], %[[C0]] : index
// CHECK: scf.if %[[NEEDS_FILL]] {
// CHECK:   linalg.fill ins(%[[ZERO]] : f32) outs(%[[OUT]] : memref<4x16xf32>)
// CHECK: } {hivm.unlikely_condition}
// CHECK: scf.if %[[HAS_VALID]] {
// CHECK:   scf.for
// CHECK-NOT: scf.if
// CHECK:   %[[SRC_SV:.*]] = memref.subview %[[SRC_MEM]][{{.*}}, %[[CLAMPED_OFF]]] [1, %[[COPY_SZ]]] [1, 1]
// CHECK:   %[[DST_SV:.*]] = memref.subview %[[OUT]][{{.*}}, 0] [1, %[[COPY_SZ]]] [1, 1]
// CHECK:   annotation.mark %[[DST_SV]] {hfusion.stride_align_dims = array<i32: 0>, hfusion.stride_align_value_in_byte = array<i32: 32>}
// CHECK:   memref.copy %[[SRC_SV]], %[[DST_SV]]
// CHECK:   } {hivm.parallel_loop}
// CHECK: }
// CHECK: bufferization.to_tensor %[[OUT]] restrict writable {index_select_simd} : memref<4x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_dynamic_bounds(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %src_cols: i32, %off_col: i32) attributes {noinline = false} {
    %c-1 = arith.constant -1 : index
    %c8 = arith.constant 8 : index
    %cols_idx = arith.index_cast %src_cols : i32 to index
    %off_idx = arith.index_cast %off_col : i32 to index
    %indices = arith.constant dense<[7, 0, 3, 5]> : tensor<4xi32>
    %result = ascend.index_select_simd %src, %indices, 0, [%c8, %cols_idx], [%c-1, %off_idx], [-1, 16] : !tt.ptr<f32>, tensor<4xi32> -> tensor<4x16xf32>
    %offsets = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %dst_ptrs = tt.addptr %dsts, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %flat = tt.reshape %result : tensor<4x16xf32> -> tensor<64xf32>
    tt.store %dst_ptrs, %flat : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// 3D multi-axis truncation along both non-selected dimensions (dim=1):
// axis 0: min(4, 8 - 6) = 2; axis 2: min(8, 16 - 12) = 4.
// CHECK-LABEL: func.func @index_select_simd_3d_multi_axis_truncation
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[OUT:.*]] = memref.alloc() : memref<4x2x8xf32>
// CHECK: linalg.fill ins(%[[ZERO]] : f32) outs(%[[OUT]] : memref<4x2x8xf32>)
// CHECK: scf.for
// CHECK: %[[SRC_SV:.*]] = memref.subview {{.*}}[6, {{.*}}, 12] [2, 1, 4] [1, 1, 1]
// CHECK: %[[DST_SV:.*]] = memref.subview %[[OUT]][0, {{.*}}, 0] [2, 1, 4] [1, 1, 1]
// CHECK: annotation.mark %[[DST_SV]] {hfusion.stride_align_dims = array<i32: 1>, hfusion.stride_align_value_in_byte = array<i32: 32>}
// CHECK: memref.copy %[[SRC_SV]], %[[DST_SV]]
// CHECK: } {hivm.parallel_loop}
// CHECK: bufferization.to_tensor %[[OUT]] restrict writable {index_select_simd} : memref<4x2x8xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_3d_multi_axis_truncation(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
    %c-1 = arith.constant -1 : index
    %c6 = arith.constant 6 : index
    %c8 = arith.constant 8 : index
    %c10 = arith.constant 10 : index
    %c12 = arith.constant 12 : index
    %c16 = arith.constant 16 : index
    %indices = arith.constant dense<[1, 3]> : tensor<2xi32>
    %result = ascend.index_select_simd %src, %indices, 1, [%c8, %c10, %c16], [%c6, %c-1, %c12], [4, -1, 8] : !tt.ptr<f32>, tensor<2xi32> -> tensor<4x2x8xf32>
    %offsets = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %dst_ptrs = tt.addptr %dsts, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %flat = tt.reshape %result : tensor<4x2x8xf32> -> tensor<64xf32>
    tt.store %dst_ptrs, %flat : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Oversized read with bool-as-i8 ABI must zero-fill i8 and preserve attributes.
// CHECK-LABEL: func.func @index_select_simd_bool_oversized
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i8
// CHECK: %[[OUT:.*]] = memref.alloc() : memref<2x8xi8>
// CHECK: linalg.fill ins(%[[ZERO]] : i8) outs(%[[OUT]] : memref<2x8xi8>)
// CHECK: scf.for
// CHECK: memref.copy {{.*}} {was_bool_to_int8 = true} : memref<1x3xi8
// CHECK: bufferization.to_tensor %[[OUT]] restrict writable {index_select_simd, was_bool_to_int8 = true} : memref<2x8xi8>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_bool_oversized(%src: !tt.ptr<i8>, %dst: !tt.ptr<i8>) attributes {noinline = false} {
    %c-1 = arith.constant -1 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c8 = arith.constant 8 : index
    %indices = arith.constant dense<[1, 3]> : tensor<2xi32>
    %result = ascend.index_select_simd %src, %indices, 0, [%c4, %c8], [%c-1, %c5], [-1, 8] {was_bool_to_int8 = true} : !tt.ptr<i8>, tensor<2xi32> -> tensor<2x8xi8>
    %offsets = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %dsts = tt.splat %dst : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %dst_ptrs = tt.addptr %dsts, %offsets : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    %flat = tt.reshape %result : tensor<2x8xi8> -> tensor<16xi8>
    tt.store %dst_ptrs, %flat : tensor<16x!tt.ptr<i8>>
    tt.return
  }
}
