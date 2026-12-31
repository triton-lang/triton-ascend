// RUN: triton-opt %s --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEM
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=REG
// RUN: triton-opt %s --triton-convert-memory-access --verify-each | FileCheck %s --check-prefix=RAW

// The low three bits select a contiguous column. A direct Convert still
// copies one 8-element run at a time. The 32-byte run remains below the
// RegBase template threshold.
// OPT-LABEL: tt.func @restore_rows(
// OPT: %[[V:.*]] = tt.load {{.*}} : tensor<4x8x!tt.ptr<f32>>
// OPT-NOT: tt.reshape
// OPT: tt.store {{.*}}, %[[V]] : tensor<4x8x!tt.ptr<f32>>
// MEM-LABEL: tt.func @restore_rows(
// MEM-NOT: scf.for
// MEM: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [0], sizes: [4, 8], strides: [16, 1]
// MEM: memref.copy %[[SRC]]
// MEM: %[[DST:.*]] = memref.reinterpret_cast %arg1 to offset: [0], sizes: [4, 8], strides: [16, 1]
// MEM: bufferization.materialize_in_destination {{.*}} in writable %[[DST]]
// MEM-NOT: scf.for
// MEM: tt.return
// REG-LABEL: tt.func @restore_rows(
// REG: call @triton_indirect_load
// REG: call @triton_indirect_store
// RAW-LABEL: tt.func @restore_rows(
// RAW: scf.for
// RAW: memref.copy {{.*}} : memref<8xf32
// RAW: scf.for
// RAW: memref.copy {{.*}} to memref<8xf32
// RAW: tt.return
tt.func @restore_rows(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %width = arith.constant dense<8> : tensor<32xi32>
  %pitch = arith.constant dense<16> : tensor<32xi32>
  %row = arith.divsi %i, %width : tensor<32xi32>
  %col = arith.remsi %i, %width : tensor<32xi32>
  %start = arith.muli %row, %pitch : tensor<32xi32>
  %idx = arith.addi %start, %col : tensor<32xi32>
  %s = tt.splat %src : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
  %d = tt.splat %dst : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
  %sp = tt.addptr %s, %idx : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
  %dp = tt.addptr %d, %idx : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
  %v = tt.load %sp : tensor<32x!tt.ptr<f32>>
  tt.store %dp, %v : tensor<32x!tt.ptr<f32>>
  tt.return
}
