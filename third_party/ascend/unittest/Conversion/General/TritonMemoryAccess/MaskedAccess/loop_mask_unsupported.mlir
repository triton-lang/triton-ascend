// RUN: triton-opt '--triton-memory-access=compile-mode=simd' %s --verify-each | FileCheck %s
// RUN: triton-opt '--triton-memory-access=compile-mode=simd_simt_template' %s --verify-each | FileCheck %s

// A changing non-prefix mask guards every read and is carried into the next iteration.
// CHECK-LABEL: tt.func public @unsupported_loop_mask(
// CHECK-DAG: %[[INIT:.*]] = arith.constant dense<true> : tensor<16xi1>
// CHECK-DAG: %[[PAD:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[LOOP:.*]]:2 = scf.for {{.*}} iter_args(%[[HISTORY:[^ ]+]] = %[[INIT]], %[[ACC:[^ ]+]] = {{[^)]+}})
// CHECK: %[[CMP:.*]] = arith.cmpi sge
// CHECK: %[[MASK:.*]] = arith.andi %[[HISTORY]], %[[CMP]] : tensor<16xi1>
// CHECK: %[[INDEX:.*]] = arith.index_cast
// CHECK: %[[NONNEG:.*]] = arith.maxsi %[[INDEX]],
// CHECK: %[[START:.*]] = arith.minsi %[[NONNEG]],
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<16xf32>
// CHECK: linalg.fill ins(%[[PAD]] : f32) outs(%[[TMP]] : memref<16xf32>)
// CHECK: scf.for %[[I:[^ ]+]] = %[[START]] to
// CHECK: %[[P:.*]] = tensor.extract %[[HISTORY]][%[[I]]]
// CHECK: %[[LANE:.*]] = scf.if %[[P]] -> (f32)
// CHECK: %[[ADDR:.*]] = memref.reinterpret_cast %arg0
// CHECK: %[[VALUE:.*]] = memref.load %[[ADDR]]
// CHECK: scf.yield %[[VALUE]] : f32
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[PAD]] : f32
// CHECK: memref.store %[[LANE]], %[[TMP]][%[[I]]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: %[[SUM:.*]] = arith.addf %[[ACC]], %[[T]]
// CHECK: scf.yield %[[MASK]], %[[SUM]] : tensor<16xi1>, tensor<16xf32>
// CHECK: bufferization.materialize_in_destination %[[LOOP]]#1
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @unsupported_loop_mask(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>, %steps: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %init = arith.constant dense<true> : tensor<16xi1>
    %zeros = arith.constant dense<0.0> : tensor<16xf32>
    %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %result:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%mask = %init, %acc = %zeros) -> (tensor<16xi1>, tensor<16xf32>) : i32 {
      %bound = tt.splat %i : i32 -> tensor<16xi32>
      %current = arith.cmpi sge, %lane, %bound : tensor<16xi32>
      %next = arith.andi %mask, %current : tensor<16xi1>
      %value = tt.load %ptrs, %next, %zeros : tensor<16x!tt.ptr<f32>>
      %sum = arith.addf %acc, %value : tensor<16xf32>
      scf.yield %next, %sum : tensor<16xi1>, tensor<16xf32>
    }
    %output = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %output_ptrs = tt.addptr %output, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %output_ptrs, %result#1 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
