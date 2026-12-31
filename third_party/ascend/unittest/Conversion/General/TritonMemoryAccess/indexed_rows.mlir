// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefixes=REG,SPLIT --implicit-check-not=hivm.parallel_loop
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd' --verify-each | FileCheck %s --check-prefixes=SIMD,SPLIT --implicit-check-not=hivm.parallel_loop --implicit-check-not=triton_indirect

// An indexed row with no complementary slice users keeps the ordinary
// template cutoff, including the exact 128-byte boundary.
// REG-LABEL: tt.func @indexed_64(
// REG-NOT: scf.for
// REG: %[[T:.*]] = {{.*}}call @triton_indirect_load{{.*}} -> tensor<4x16xf32>
// REG: tt.return %[[T]]
// SIMD-LABEL: tt.func @indexed_64(
// SIMD: scf.for %[[I:.*]] = %c0 to %c4 step %c1
// SIMD: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [{{.*}}], sizes: [16], strides: [1]
// SIMD: %[[DST:.*]] = memref.subview {{.*}}[%[[I]], 0] [1, 16]
// SIMD: memref.copy %[[SRC]], %[[DST]]
// SIMD-NEXT: } {ExtractedLoadOrStore}
// SIMD: tt.return
tt.func @indexed_64(%src: !tt.ptr<f32>, %starts: tensor<4xi32>) -> tensor<4x16xf32> {
  %c = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %i = tt.expand_dims %starts {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %j = tt.expand_dims %c {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %r = tt.broadcast %i : tensor<4x1xi32> -> tensor<4x16xi32>
  %k = tt.broadcast %j : tensor<1x16xi32> -> tensor<4x16xi32>
  %offset = arith.addi %r, %k : tensor<4x16xi32>
  %b = tt.splat %src : !tt.ptr<f32> -> tensor<4x16x!tt.ptr<f32>>
  %p = tt.addptr %b, %offset : tensor<4x16x!tt.ptr<f32>>, tensor<4x16xi32>
  %v = tt.load %p : tensor<4x16x!tt.ptr<f32>>
  tt.return %v : tensor<4x16xf32>
}

// REG-LABEL: tt.func @indexed_128(
// REG-NOT: scf.for
// REG: %[[T:.*]] = {{.*}}call @triton_indirect_load{{.*}} -> tensor<4x32xf32>
// REG: tt.return %[[T]]
// SIMD-LABEL: tt.func @indexed_128(
// SIMD: scf.for %[[I:.*]] = %c0 to %c4 step %c1
// SIMD: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [{{.*}}], sizes: [32], strides: [1]
// SIMD: %[[DST:.*]] = memref.subview {{.*}}[%[[I]], 0] [1, 32]
// SIMD: memref.copy %[[SRC]], %[[DST]]
// SIMD-NEXT: } {ExtractedLoadOrStore}
// SIMD: tt.return
tt.func @indexed_128(%src: !tt.ptr<f32>, %starts: tensor<4xi32>) -> tensor<4x32xf32> {
  %c = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %i = tt.expand_dims %starts {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %j = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %r = tt.broadcast %i : tensor<4x1xi32> -> tensor<4x32xi32>
  %k = tt.broadcast %j : tensor<1x32xi32> -> tensor<4x32xi32>
  %offset = arith.addi %r, %k : tensor<4x32xi32>
  %b = tt.splat %src : !tt.ptr<f32> -> tensor<4x32x!tt.ptr<f32>>
  %p = tt.addptr %b, %offset : tensor<4x32x!tt.ptr<f32>>, tensor<4x32xi32>
  %v = tt.load %p : tensor<4x32x!tt.ptr<f32>>
  tt.return %v : tensor<4x32xf32>
}

// REG-LABEL: tt.func @indexed_256(
// REG-NOT: call @triton_indirect_load
// REG: scf.for
// REG: memref.copy {{.*}} : memref<64xf32
// REG: } {ExtractedLoadOrStore}
// SIMD-LABEL: tt.func @indexed_256(
// SIMD: scf.for %[[I:.*]] = %c0 to %c4 step %c1
// SIMD: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [{{.*}}], sizes: [64], strides: [1]
// SIMD: %[[DST:.*]] = memref.subview {{.*}}[%[[I]], 0] [1, 64]
// SIMD: memref.copy %[[SRC]], %[[DST]]
// SIMD-NEXT: } {ExtractedLoadOrStore}
// SIMD: tt.return
tt.func @indexed_256(%src: !tt.ptr<f32>, %starts: tensor<4xi32>) -> tensor<4x64xf32> {
  %c = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %i = tt.expand_dims %starts {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %j = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %r = tt.broadcast %i : tensor<4x1xi32> -> tensor<4x64xi32>
  %k = tt.broadcast %j : tensor<1x64xi32> -> tensor<4x64xi32>
  %offset = arith.addi %r, %k : tensor<4x64xi32>
  %b = tt.splat %src : !tt.ptr<f32> -> tensor<4x64x!tt.ptr<f32>>
  %p = tt.addptr %b, %offset : tensor<4x64x!tt.ptr<f32>>, tensor<4x64xi32>
  %v = tt.load %p : tensor<4x64x!tt.ptr<f32>>
  tt.return %v : tensor<4x64xf32>
}

// A single source operation has four strided consumers. It needs no
// preceding load-pair optimization to get independent aligned row copies.
// SPLIT-LABEL: tt.func @indexed_split_four(
// SPLIT-NOT: call @triton_indirect_load
// SPLIT: scf.for %[[I:.*]] = %c0 to %c4 step %c1
// SPLIT: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [{{.*}}], sizes: [16], strides: [1]
// SPLIT: %[[DST:.*]] = memref.subview {{.*}}[%[[I]], 0] [1, 16]
// SPLIT: memref.copy %[[SRC]], %[[DST]]
// SPLIT-NEXT: } {ExtractedLoadOrStore, hivm.parallel_loop}
// SPLIT-COUNT-4: tensor.extract_slice
// SPLIT: tt.return
tt.func @indexed_split_four(%src: !tt.ptr<f32>, %starts: tensor<4xi32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) {
  %c = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %i = tt.expand_dims %starts {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %j = tt.expand_dims %c {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %r = tt.broadcast %i : tensor<4x1xi32> -> tensor<4x16xi32>
  %k = tt.broadcast %j : tensor<1x16xi32> -> tensor<4x16xi32>
  %offset = arith.addi %r, %k : tensor<4x16xi32>
  %b = tt.splat %src : !tt.ptr<f32> -> tensor<4x16x!tt.ptr<f32>>
  %p = tt.addptr %b, %offset : tensor<4x16x!tt.ptr<f32>>, tensor<4x16xi32>
  %v = tt.load %p : tensor<4x16x!tt.ptr<f32>>
  %s0 = tensor.extract_slice %v[0, 0] [4, 4] [1, 4] : tensor<4x16xf32> to tensor<4x4xf32>
  %s1 = tensor.extract_slice %v[0, 1] [4, 4] [1, 4] : tensor<4x16xf32> to tensor<4x4xf32>
  %s2 = tensor.extract_slice %v[0, 2] [4, 4] [1, 4] : tensor<4x16xf32> to tensor<4x4xf32>
  %s3 = tensor.extract_slice %v[0, 3] [4, 4] [1, 4] : tensor<4x16xf32> to tensor<4x4xf32>
  tt.return %s0, %s1, %s2, %s3 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>
}
