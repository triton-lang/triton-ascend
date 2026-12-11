// RUN: triton-opt %s --triton-memory-access | FileCheck %s

// CHECK-LABEL: tt.func @test_unstructure_splatandloadscenario(
// CHECK-NOT: scf.for
// CHECK: %[[P:.*]] = memref.reinterpret_cast %arg0 to offset: [{{(%c)?10}}]
// CHECK: %[[V:.*]] = memref.load %[[P]]
// CHECK: {{(tt.splat|linalg.fill)}} {{.*}}%[[V]]
// CHECK-NOT: memref.load
// CHECK: tt.return
tt.func @test_unstructure_splatandloadscenario(%base: !tt.ptr<f32>) -> tensor<128xf32> {
    %offset = arith.constant 10 : i64
    %offset_tensor = tt.splat %offset : i64 -> tensor<128xi64>
    %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %ptr = tt.addptr %base_tensor, %offset_tensor : tensor<128x!tt.ptr<f32>>, tensor<128xi64>
    %val = tt.load %ptr : tensor<128x!tt.ptr<f32>>
    tt.return %val : tensor<128xf32>
}
