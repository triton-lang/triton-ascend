// RUN: split-file %s %t
// RUN: triton-opt %t/compute.mlir --triton-to-linalg=global-kernel=false --verify-each | FileCheck %s --check-prefix=COMPUTE
// RUN: triton-opt %t/call.mlir --triton-to-linalg --verify-each | FileCheck %s --check-prefix=CALL
// RUN: triton-opt %t/vf.mlir --triton-to-linalg --verify-each | FileCheck %s --check-prefix=VF
// RUN: not triton-opt %t/raw_load.mlir --triton-to-linalg 2>&1 | FileCheck %s --check-prefix=RAW
// RUN: triton-opt %t/raw_load.mlir --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEMORY --implicit-check-not=global_kernel
// RUN: triton-opt %t/raw_load.mlir --triton-memory-access --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEMORY --implicit-check-not=global_kernel
// RUN: triton-opt %t/raw_load.mlir --triton-memory-access --triton-to-linalg --verify-each | FileCheck %s --check-prefix=LOAD
// RUN: triton-opt %t/gather.mlir '--triton-memory-access=compile-on-910-95=true compile-mode=simd' --triton-to-linalg=compile-on-910-95=true --verify-each | FileCheck %s --check-prefix=SIMD --implicit-check-not=triton_indirect_load
// RUN: triton-opt %t/gather.mlir '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --triton-to-linalg=compile-on-910-95=true --verify-each | FileCheck %s --check-prefix=TEMPLATE

//--- compute.mlir
// COMPUTE-LABEL: func.func @standalone_splat
// COMPUTE-SAME: (%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) -> tensor<4xi32>
// COMPUTE-SAME: global_kernel = "local"
// COMPUTE: %[[D:.*]] = arith.subi %arg6, %arg4 : i32
// COMPUTE: %[[T:.*]] = linalg.fill ins(%[[D]] : i32) outs({{.*}} : tensor<4xi32>)
// COMPUTE: return %[[T]] : tensor<4xi32>
tt.func public @standalone_splat() -> tensor<4xi32> {
  %pid = tt.get_program_id y : i32
  %count = tt.get_num_programs z : i32
  %delta = arith.subi %pid, %count : i32
  %t = tt.splat %delta : i32 -> tensor<4xi32>
  tt.return %t : tensor<4xi32>
}

//--- call.mlir
// Standalone numerical calls use the source signature during inlining.
// CALL-LABEL: func.func @caller(
// CALL-NOT: call @tensor_helper
// CALL: return {{.*}} : i32
tt.func public @tensor_helper(%v: tensor<4xi32>) -> i32 {
  %c0 = arith.constant 0 : index
  %x = tensor.extract %v[%c0] : tensor<4xi32>
  tt.return %x : i32
}
tt.func public @caller(%x: i32) -> i32 {
  %v = tt.splat %x : i32 -> tensor<4xi32>
  %result = tt.call @tensor_helper(%v) : (tensor<4xi32>) -> i32
  tt.return %result : i32
}

//--- vf.mlir
// VF-LABEL: func.func @uses_vf
// VF-SAME: parallel_mode = "mix_simd_simt"
// VF: call @vector_library
func.func private @vector_library(i32) -> i32 attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>}
tt.func public @uses_vf(%x: i32) -> i32 {
  %result = func.call @vector_library(%x) : (i32) -> i32
  tt.return %result : i32
}

//--- raw_load.mlir
// RAW: error: {{(failed to legalize operation|failed to convert remaining Triton operations)}}
// MEMORY-LABEL: tt.func public @handoff
// MEMORY-SAME: (%{{[A-Za-z0-9_]+}}: i64) -> i32
// MEMORY-DAG: %[[PID:.*]] = tt.get_program_id x : i32
// MEMORY-DAG: %[[V:.*]] = memref.load {{.*}} : memref<{{[^>]*}}i32
// MEMORY: %[[R:.*]] = arith.subi %[[V]], %[[PID]] : i32
// MEMORY: tt.return %[[R]] : i32
// LOAD-LABEL: func.func @handoff(
// LOAD: %[[V:.*]] = memref.load {{.*}} : memref<{{[^>]*}}i32
// LOAD: %[[R:.*]] = arith.subi %[[V]], %{{[^ ]+}} : i32
// LOAD: return %[[R]] : i32
tt.func public @handoff(%address: i64) -> i32 {
  %pid = tt.get_program_id x : i32
  %p = tt.int_to_ptr %address : i64 -> !tt.ptr<i32>
  %v = tt.load %p : !tt.ptr<i32>
  %r = arith.subi %v, %pid : i32
  tt.return %r : i32
}

//--- gather.mlir
// SIMD-LABEL: func.func @gather(
// SIMD-SAME: parallel_mode = "simd"
// SIMD: scf.for
// SIMD: memref.load {{.*}} : memref<{{[^>]*}}f32
// SIMD: return
// TEMPLATE-LABEL: func.func @gather(
// TEMPLATE-SAME: parallel_mode = "mix_simd_simt"
// TEMPLATE: %[[DATA:.*]] = {{(func\.)?}}call @triton_indirect_load{{[^(]*}}(
// TEMPLATE: return %[[DATA]] : tensor<8xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @gather(%p: !tt.ptr<f32>, %offsets: tensor<8xi64>) -> tensor<8xf32> {
    %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
    %data = tt.load %ptr : tensor<8x!tt.ptr<f32>>
    tt.return %data : tensor<8xf32>
  }
}
