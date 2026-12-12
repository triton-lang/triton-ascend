// RUN: triton-opt --triton-memory-access --triton-to-linalg --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @kernel
// CHECK: %[[VALUES:.*]] = bufferization.to_tensor {{.*}} : memref<2x16xi32>
// CHECK: %[[OFFSETS:.*]] = arith.addi {{.*}} : tensor<2x16xi64>
// The two clamped loop bounds guard the atomic update, including empty tiles.
// CHECK: %[[RLIMIT:.*]] = arith.minsi {{.*}}, %c2 : index
// CHECK: %[[RSIZE:.*]] = arith.subi %[[RLIMIT]], %[[RSTART:.*]] : index
// CHECK: %[[HEIGHT:.*]] = arith.maxsi %[[RSIZE]], %c0 : index
// CHECK: %[[CLIMIT:.*]] = arith.minsi {{.*}}, %c16 : index
// CHECK: %[[CSIZE:.*]] = arith.subi %[[CLIMIT]], %[[CSTART:.*]] : index
// CHECK: %[[WIDTH:.*]] = arith.maxsi %[[CSIZE]], %c0 : index
// CHECK: hivm.hir.dcci
// CHECK: %[[REND:.*]] = arith.addi %[[RSTART]], %[[HEIGHT]] : index
// CHECK: scf.for %[[ROW:[^ ]+]] = %[[RSTART]] to %[[REND]] step
// CHECK: %[[CEND:.*]] = arith.addi %[[CSTART]], %[[WIDTH]] : index
// CHECK: scf.for %[[COL:[^ ]+]] = %[[CSTART]] to %[[CEND]] step
// CHECK: %[[OFFSET:.*]] = tensor.extract %[[OFFSETS]][%[[ROW]], %[[COL]]]
// CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFFSET]] : i64 to index
// CHECK: %[[VALUE:.*]] = tensor.extract %[[VALUES]][%[[ROW]], %[[COL]]]
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[INDEX]]], sizes: [1], strides: [1]
// CHECK: %[[SINGLE:.*]] = tensor.from_elements %[[VALUE]] : tensor<1xi32>
// CHECK: %[[INPUT:.*]] = bufferization.to_memref %[[SINGLE]] : memref<1xi32>
// CHECK: hivm.hir.store ins(%[[INPUT]] : memref<1xi32>) outs(%[[DST]] : memref<1xi32, strided<[1], offset: ?>>) atomic = <add>

module {
  tt.func public @kernel(%a_ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out_ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %M: i32 , %N: i32 {tt.divisibility = 16 : i32} ) attributes {noinline = false} {
    %desc = arith.constant 1 : i64
    %c16_i32 = arith.constant 16 : i32
    %c2_i32 = arith.constant 2 : i32
    %moffset = tt.get_program_id x : i32
    %moffset_0 = arith.muli %moffset, %c2_i32 : i32
    %noffset = tt.get_program_id y : i32
    %noffset_1 = arith.muli %noffset, %c16_i32 : i32
    %midx = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %midx_2 = tt.expand_dims %midx {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %midx_3 = tt.splat %moffset_0 : i32 -> tensor<2x1xi32>
    %midx_4 = arith.addi %midx_3, %midx_2 : tensor<2x1xi32>
    %nidx = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %nidx_5 = tt.expand_dims %nidx {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %nidx_6 = tt.splat %noffset_1 : i32 -> tensor<1x16xi32>
    %nidx_7 = arith.addi %nidx_6, %nidx_5 : tensor<1x16xi32>
    %idx = tt.splat %N : i32 -> tensor<2x1xi32>
    %idx_8 = arith.muli %midx_4, %idx : tensor<2x1xi32>
    %idx_9 = tt.broadcast %idx_8 : tensor<2x1xi32> -> tensor<2x16xi32>
    %idx_10 = tt.broadcast %nidx_7 : tensor<1x16xi32> -> tensor<2x16xi32>
    %idx_11 = arith.addi %idx_9, %idx_10 : tensor<2x16xi32>
    %val = tt.splat %a_ptr : !tt.ptr<i32> -> tensor<2x16x!tt.ptr<i32>>
    %val_12 = tt.addptr %val, %idx_11 : tensor<2x16x!tt.ptr<i32>>, tensor<2x16xi32>
    %val_13 = tt.load %val_12 : tensor<2x16x!tt.ptr<i32>>
    %desc_14 = arith.extsi %N : i32 to i64
    %desc_15 = tt.make_tensor_descriptor %out_ptr, [%M, %N], [%desc_14, %desc] : <i32>, <tensor<2x16xsi32>>
    tt.descriptor_reduce add, %desc_15[%moffset_0, %noffset_1], %val_13 : !tt.tensordesc<tensor<2x16xsi32>>, tensor<2x16xi32>
    tt.return
  }
}
