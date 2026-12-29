// RUN: triton-opt %s --graph-optimize='compile-on-910-95=true' --verify-each | FileCheck %s --implicit-check-not=arith.remsi --implicit-check-not=arith.divsi
// RUN: triton-opt %s --graph-optimize='compile-on-910-95=true' --triton-to-structured='compile-on-910-95=true' \
// RUN:   --triton-to-unstructure='compile-on-910-95=true compile-mode=simd_simt_template' --bubble-up-operation \
// RUN:   --triton-to-linalg='compile-on-910-95=true compile-mode=simd_simt_template' --verify-each \
// RUN:   | FileCheck %s --check-prefix=LOWER --implicit-check-not=triton_indirect_store

// A tile can straddle rows. The reconstructed offset must reuse precisely
// the index guarded by the tail mask, even when 3000 does not divide 4096.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: tt.func public @masked_store(
  // CHECK: %[[I:.*]] = arith.addi
  // CHECK: %[[MASK:.*]] = arith.cmpi slt, %[[I]],
  // CHECK: %[[PTR:.*]] = tt.addptr %{{.*}}, %[[I]]
  // CHECK: tt.store %[[PTR]], %{{.*}}, %[[MASK]]
  // LOWER-LABEL: func.func @masked_store(
  // LOWER: %[[BASE:.*]] = memref.reinterpret_cast {{.*}}strides: [1]
  // LOWER: %[[TAIL:.*]] = memref.subview %[[BASE]]
  // LOWER: bufferization.materialize_in_destination {{.*}} %[[TAIL]]
  tt.func public @masked_store(%y: !tt.ptr<f16>, %n: i32) {
    %block = arith.constant 4096 : i32
    %w = arith.constant dense<3000> : tensor<4096xi32>
    %value = arith.constant dense<1.0> : tensor<4096xf16>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %block : i32
    %start = tt.splat %base : i32 -> tensor<4096xi32>
    %lane = tt.make_range {start = 0 : i32, end = 4096 : i32} : tensor<4096xi32>
    %i = arith.addi %start, %lane : tensor<4096xi32>
    %end = tt.splat %n : i32 -> tensor<4096xi32>
    %mask = arith.cmpi slt, %i, %end : tensor<4096xi32>
    %r = arith.remsi %i, %w : tensor<4096xi32>
    %q = arith.divsi %i, %w : tensor<4096xi32>
    %p = arith.muli %q, %w : tensor<4096xi32>
    %dst = arith.addi %r, %p : tensor<4096xi32>
    %out = tt.splat %y : !tt.ptr<f16> -> tensor<4096x!tt.ptr<f16>>
    %ptr = tt.addptr %out, %dst : tensor<4096x!tt.ptr<f16>>, tensor<4096xi32>
    tt.store %ptr, %value, %mask : tensor<4096x!tt.ptr<f16>>
    tt.return
  }
}
