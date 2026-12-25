// RUN: triton-opt  '--triton-to-structured=enable-mask-fallback-conversion=false optimize-dynamic-offset=true'  --split-input-file %s | FileCheck %s

module {
  tt.func public @test_promote_pointer_iter(%base_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> !tt.ptr<f32> {
    %c1_i32 = arith.constant 1 : i32
    %c0_f32 = arith.constant 0.000000e+00 : f32
    %true_mask = arith.constant 1 : i1
    %c0_index = arith.constant 0 : index
    %c10_index = arith.constant 10 : index
    %c1_index = arith.constant 1 : index
    %final_ptr = scf.for %iv = %c0_index to %c10_index step %c1_index iter_args(%ptr = %base_ptr) -> (!tt.ptr<f32>) {
      %data = tt.load %ptr, %true_mask, %c0_f32 : !tt.ptr<f32>
      %new_ptr = tt.addptr %ptr, %c1_i32 : !tt.ptr<f32>, i32
      scf.yield %new_ptr : !tt.ptr<f32>
    }
    tt.return %final_ptr : !tt.ptr<f32>
  }
}

// CHECK-LABEL:   tt.func public @test_promote_pointer_iter(
// CHECK-SAME:                                %[[VAL_0:.*]]: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> !tt.ptr<f32> {
// CHECK:           %[[VAL_1:.*]] = arith.constant 1 : i32
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_3:.*]] = arith.constant 10 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_5:.*]] = scf.for %[[VAL_6:.*]] = %[[VAL_2]] to %[[VAL_3]] step %[[VAL_4]] iter_args(%[[VAL_7:.*]] = %[[VAL_0]]) -> (!tt.ptr<f32>) {
// CHECK:             %[[VAL_8:.*]] = tt.addptr %[[VAL_7]], %[[VAL_1]] : !tt.ptr<f32>, i32
// CHECK:             scf.yield %[[VAL_8]] : !tt.ptr<f32>
// CHECK:           }
// CHECK:           tt.return %[[VAL_5]] : !tt.ptr<f32>
// CHECK:         }
