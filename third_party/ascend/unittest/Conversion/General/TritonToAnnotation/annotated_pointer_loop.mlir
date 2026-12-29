// RUN: triton-opt %s --triton-control-flow-opt --triton-to-annotation --triton-decompose-pointers --verify-each | FileCheck %s --check-prefix=DECOMP --implicit-check-not=ascend.annotation
// RUN: triton-opt %s --triton-control-flow-opt --triton-to-annotation --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEM --implicit-check-not=ascend.annotation --implicit-check-not=tt.load
// RUN: triton-opt %s --triton-control-flow-opt --triton-to-annotation --triton-decompose-pointers --triton-optimize-memory-access --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each | FileCheck %s --check-prefix=MEM --implicit-check-not=ascend.annotation --implicit-check-not=tt.load

// DECOMP-LABEL: tt.func public @annotated_pointer_loop
// DECOMP: scf.for {{.*}} iter_args({{.*}}) -> (index, tensor<16xf32>)
// DECOMP: %[[PTR:.*]] = tt.addptr
// DECOMP: %[[VALUE:.*]] = tt.load %[[PTR]]
// DECOMP: annotation.mark %[[VALUE]] {group = 7 : i32, tagged} : tensor<16xf32>
// DECOMP: scf.yield

// MEM-LABEL: tt.func public @annotated_pointer_loop
// MEM: scf.for
// MEM: annotation.mark %[[LOADED:.*]] {group = 7 : i32, tagged} : tensor<16xf32>
// MEM: scf.yield {{.*}}, %[[LOADED]] : index, tensor<16xf32>

tt.func public @annotated_pointer_loop(%src: !tt.ptr<f32>, %n: index,
                                      %initial: tensor<16xf32>) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %step = arith.constant dense<16> : tensor<16xi32>
  %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %p = tt.addptr %base, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %result:2 = scf.for %i = %c0 to %n step %c1
      iter_args(%ptr = %p, %prev = %initial) -> (tensor<16x!tt.ptr<f32>>, tensor<16xf32>) {
    %value = tt.load %ptr : tensor<16x!tt.ptr<f32>>
    ascend.annotation %value {group = 7 : i32, tagged} : tensor<16xf32>
    %next = tt.addptr %ptr, %step : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    scf.yield %next, %value : tensor<16x!tt.ptr<f32>>, tensor<16xf32>
  }
  tt.return %result#1 : tensor<16xf32>
}
