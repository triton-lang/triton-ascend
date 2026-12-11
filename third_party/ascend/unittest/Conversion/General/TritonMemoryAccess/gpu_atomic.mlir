// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefix=VF --implicit-check-not=llvm.atomicrmw
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=GPU

// VF-LABEL: tt.func public @gpu_old
// VF: hivm.hir.dcci
// VF-NOT: scf.for
// VF: hivm.hir.custom
// VF-SAME: operate=add
// VF-NOT: scf.for
// VF: hivm.hir.dcci
// VF: tt.return
// GPU-LABEL: tt.func public @gpu_old
// Aliased lanes must obtain old values from successive target atomic calls.
// GPU: scf.for
// GPU-NOT: memref.copy
// GPU: %[[RESULT:.*]] = scf.while
// GPU: arith.addi {{.*}} : i32
// GPU: %[[OLD:.*]] = hfusion.atomic_cas
// GPU-SAME: -> tensor<1xi32>
// GPU: %[[SCALAR:.*]] = tensor.extract %[[OLD]][{{.*}}]
// GPU: %[[RETRY:.*]] = arith.cmpi ne, %[[SCALAR]], {{.*}} : i32
// GPU: scf.condition(%[[RETRY]]) %[[SCALAR]] : i32
// GPU: memref.store %[[RESULT]],
// GPU: tt.return
tt.func public @gpu_old(%p: !tt.ptr<i32>) -> tensor<4xi32> {
  %ptr = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %one = arith.constant dense<1> : tensor<4xi32>
  %old = tt.atomic_rmw add, acq_rel, gpu, %ptr, %one : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>) -> tensor<4xi32>
  tt.return %old : tensor<4xi32>
}

// VF-LABEL: tt.func public @halfword_xchg
// VF: arith.andi
// VF: scf.while
// VF: arith.ori
// VF: hivm.hir.custom
// VF-SAME: operate=cas
// VF: scf.condition
// VF: tt.return
// GPU-LABEL: tt.func public @halfword_xchg
// GPU: scf.for
// GPU-NOT: memref.copy
// GPU: %[[OLD:.*]] = hfusion.atomic_xchg
// GPU-SAME: -> tensor<1xi16>
// GPU: %[[SCALAR:.*]] = tensor.extract %[[OLD]][{{.*}}]
// GPU: memref.store %[[SCALAR]],
// GPU: tt.return
tt.func public @halfword_xchg(%p: !tt.ptr<i16>, %v: tensor<4xi16>) -> tensor<4xi16> {
  %ptr = tt.splat %p : !tt.ptr<i16> -> tensor<4x!tt.ptr<i16>>
  %old = tt.atomic_rmw exch, relaxed, gpu, %ptr, %v : (tensor<4x!tt.ptr<i16>>, tensor<4xi16>) -> tensor<4xi16>
  tt.return %old : tensor<4xi16>
}
