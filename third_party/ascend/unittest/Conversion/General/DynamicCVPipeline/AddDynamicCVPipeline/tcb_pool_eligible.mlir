// RUN: triton-opt %s '--add_dynamic_cv_pipeline=compile-on-910-95=True' -verify-each | FileCheck %s --implicit-check-not=triton_ascend.dynamic_cv_pipeline.rc --implicit-check-not=ssbuffer.legacy_load_pipeline
// RUN: sed 's/@tcb_pool_eligible(/@parallel_nsa_compression_bwd_kernel_dkv(/' %s | triton-opt '--add_dynamic_cv_pipeline=compile-on-910-95=True' -verify-each | FileCheck %s --implicit-check-not=triton_ascend.dynamic_cv_pipeline.rc --implicit-check-not=ssbuffer.legacy_load_pipeline
// RUN: triton-opt %s '--add_dynamic_cv_pipeline=compile-on-910-95=True' --debug-only=pack-memref,unify-alloc-block,move-load-into-user -o /dev/null 2>&1 | FileCheck %s --check-prefix=PACKED-PATH --implicit-check-not='[unify-alloc-block]' --implicit-check-not='[move-load-into-user]'
// RUN: sed 's/@tcb_pool_eligible(/@parallel_nsa_compression_bwd_kernel_dkv(/' %s | triton-opt '--add_dynamic_cv_pipeline=compile-on-910-95=True' --debug-only=pack-memref,unify-alloc-block,move-load-into-user -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY-PATH --implicit-check-not='[pack-memref]'

// Renaming the entry symbol selects the legacy load pipeline.
// PACKED-PATH: [pack-memref] packed load unit of
// LEGACY-PATH: [unify-alloc-block] Before:
// LEGACY-PATH: [move-load-into-user] before

// Two matmul results form two double-buffered Cube-to-Vector queues.
// CHECK: module attributes {{.*}}hivm.dynamic_plan = true
// CHECK-LABEL: func.func @{{(tcb_pool_eligible|parallel_nsa_compression_bwd_kernel_dkv)}}(
// CHECK-DAG: hivm.tcore_type = #hivm.tcore_type<VECTOR>
// CHECK-DAG: hivm.tcore_type = #hivm.tcore_type<CUBE>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.intra_buf_count = 2 : i32, ssbuffer.inter_core_buf_count = 2 : i32} {
  func.func @tcb_pool_eligible(%q_gm: memref<16x16xf16>, %k: tensor<16x16xf16>,
                             %v: tensor<16x16xf16>, %out: memref<16x16xf32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<16x16xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %init) -> tensor<16x16xf32> : i32 {
      %q_local = memref.alloc() : memref<16x16xf16>
      memref.copy %q_gm, %q_local : memref<16x16xf16> to memref<16x16xf16>
      %q = bufferization.to_tensor %q_local restrict writable : memref<16x16xf16> to tensor<16x16xf16>
      %qk = linalg.matmul ins(%q, %k : tensor<16x16xf16>, tensor<16x16xf16>)
          outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      %p32 = math.exp %qk : tensor<16x16xf32>
      %p = arith.truncf %p32 : tensor<16x16xf32> to tensor<16x16xf16>
      %pv = linalg.matmul ins(%p, %v : tensor<16x16xf16>, tensor<16x16xf16>)
          outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      %next = arith.addf %acc, %pv : tensor<16x16xf32>
      scf.yield %next : tensor<16x16xf32>
    }
    bufferization.materialize_in_destination %result in restrict writable %out
        : (tensor<16x16xf32>, memref<16x16xf32>) -> ()
    return
  }
}
