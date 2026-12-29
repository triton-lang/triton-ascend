// RUN: triton-opt %s --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT --implicit-check-not=tt.load --implicit-check-not=memref.copy
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s

// With a zero step and start < limit, the odd read is unreachable. The
// first read alone does not require the last odd element to be accessible.
// OPT-LABEL: tt.func @loop_between_loads(
// OPT: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// OPT: scf.while
// OPT: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// OPT: tt.return
// CHECK-LABEL: tt.func @loop_between_loads(
// CHECK: memref.copy {{.*}} : memref<8xf32, strided<[2]
// CHECK: scf.while
// CHECK: memref.copy {{.*}} : memref<8xf32, strided<[2]
// CHECK: tt.return
tt.func @loop_between_loads(%src: !tt.ptr<f32>, %start: i32, %limit: i32, %step: i32) -> (tensor<8xf32>, tensor<8xf32>, i32) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %offset = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %even : tensor<8x!tt.ptr<f32>>
  %end = scf.while (%iv = %start) : (i32) -> i32 {
    %more = arith.cmpi slt, %iv, %limit : i32
    scf.condition(%more) %iv : i32
  } do {
  ^bb0(%x: i32):
    %next = arith.addi %x, %step : i32
    scf.yield %next : i32
  }
  %b = tt.load %odd : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b, %end : tensor<8xf32>, tensor<8xf32>, i32
}

// A pure addptr between the loads is safe. Its result need not dominate
// the wide copy, which uses only the first pointer's dynamic origin.
// OPT-LABEL: tt.func @late_odd_pointer(
// OPT: %[[READ:.*]] = tt.load {{.*}} : tensor<16x!tt.ptr<f32>>
// OPT: %[[FIRST:.*]] = tensor.extract_slice %[[READ]][0] [8] [2]
// OPT: %[[SECOND:.*]] = tensor.extract_slice %[[READ]][1] [8] [2]
// OPT: tt.return %[[FIRST]], %[[SECOND]]
// CHECK-LABEL: tt.func @late_odd_pointer(
// CHECK: %[[WIDE:.*]] = memref.reinterpret_cast {{.*}} to offset: [%{{.*}}], sizes: [16], strides: [1]
// CHECK: memref.copy %[[WIDE]], %[[BUF:[a-zA-Z0-9_]+]]
// CHECK: %[[BOTH:.*]] = bufferization.to_tensor %[[BUF]]
// CHECK: tensor.extract_slice %[[BOTH]][0] [8] [2]
// CHECK: tensor.extract_slice %[[BOTH]][1] [8] [2]
// CHECK-NOT: memref.copy
// CHECK: tt.return
tt.func @late_odd_pointer(%src: !tt.ptr<f32>, %start: i32) -> (tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %offset = arith.muli %i, %two : tensor<8xi32>
  %origin = tt.addptr %src, %start : !tt.ptr<f32>, i32
  %base = tt.splat %origin : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %even : tensor<8x!tt.ptr<f32>>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %b = tt.load %odd : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<8xf32>, tensor<8xf32>
}
