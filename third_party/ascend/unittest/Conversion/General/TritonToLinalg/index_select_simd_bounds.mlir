// RUN: triton-opt --triton-to-linalg="named-ops=True" --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @index_select_simd_static_oversized
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<4x16xf32>
// CHECK: linalg.fill ins(%{{.*}} : f32) outs(%[[ALLOC]] : memref<4x16xf32>)
// CHECK: scf.for
// CHECK: %[[SRC_SUB:.*]] = memref.subview %{{.*}}[%{{.*}}, 8] [1, 8] [1, 1] : memref<?x16xf32{{.*}}> to memref<1x8xf32
// CHECK: %[[DST_SUB:.*]] = memref.subview %[[ALLOC]][%{{.*}}, 0] [1, 8] [1, 1] : memref<4x16xf32> to memref<1x8xf32
// CHECK: memref.copy %[[SRC_SUB]], %[[DST_SUB]] : memref<1x8xf32
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_static_oversized(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
    %c-1 = arith.constant -1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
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

// CHECK-LABEL: func.func @index_select_simd_static_empty
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<4x16xf32>
// CHECK: linalg.fill ins(%{{.*}} : f32) outs(%[[ALLOC]] : memref<4x16xf32>)
// CHECK-NOT: memref.copy
// CHECK: bufferization.to_tensor %[[ALLOC]] restrict writable {index_select_simd} : memref<4x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_static_empty(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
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

// CHECK-LABEL: func.func @index_select_simd_dynamic_bounds
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<4x16xf32>
// CHECK: arith.maxsi
// CHECK: arith.minsi
// CHECK: arith.subi
// CHECK: arith.minsi
// CHECK: linalg.fill ins(%{{.*}} : f32) outs(%[[ALLOC]] : memref<4x16xf32>)
// CHECK: scf.if
// CHECK: scf.for
// CHECK: memref.subview {{.*}}[1, %{{.*}}] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_dynamic_bounds(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %cols: i32, %off: i32) attributes {noinline = false} {
    %c-1 = arith.constant -1 : index
    %c8 = arith.constant 8 : index
    %cols_idx = arith.index_cast %cols : i32 to index
    %off_idx = arith.index_cast %off : i32 to index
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

// CHECK-LABEL: func.func @index_select_simd_inbounds_fastpath
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<4x8xf32>
// CHECK-NOT: linalg.fill
// CHECK-NOT: scf.if
// CHECK: scf.for
// CHECK: memref.copy {{.*}} : memref<1x8xf32
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @index_select_simd_inbounds_fastpath(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
    %c-1 = arith.constant -1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %indices = arith.constant dense<[7, 0, 3, 5]> : tensor<4xi32>
    %result = ascend.index_select_simd %src, %indices, 0, [%c8, %c16], [%c-1, %c8], [-1, 8] : !tt.ptr<f32>, tensor<4xi32> -> tensor<4x8xf32>
    %offsets = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %dst_ptrs = tt.addptr %dsts, %offsets : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %flat = tt.reshape %result : tensor<4x8xf32> -> tensor<32xf32>
    tt.store %dst_ptrs, %flat : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}
