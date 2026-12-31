// RUN: triton-opt %s --triton-decompose-pointers --verify-each -o %t.decomp
// RUN: FileCheck %s --input-file=%t.decomp
// RUN: triton-opt %t.decomp --triton-decompose-pointers --verify-each -o %t.replay
// RUN: diff %t.decomp %t.replay

// Both sides of the asm boundary need the same physical address. The
// pointer-valued load feeds the assembly and its result is printed and stored.
// CHECK-LABEL: tt.func @asm_pointer_slots(
// CHECK: %[[READ:.*]] = tt.load {{.*}} : tensor<4x!tt.ptr<i64>>
// CHECK: %[[ADDR:.*]] = tt.elementwise_inline_asm "identity" {{.*}} %[[READ]] : tensor<4xi64> -> tensor<4xi64>
// CHECK: scf.for
// CHECK: %[[LANE:.*]] = tensor.extract %[[ADDR]][{{.*}}] : tensor<4xi64>
// CHECK: tt.print "addr" {{.*}} : %[[LANE]] : i64
// CHECK: tt.store {{.*}}, %[[ADDR]] : tensor<4x!tt.ptr<i64>>
tt.func @asm_pointer_slots(%table: tensor<4x!tt.ptr<!tt.ptr<f32>>>, %out: tensor<4x!tt.ptr<!tt.ptr<f32>>>) {
  %p = tt.load %table : tensor<4x!tt.ptr<!tt.ptr<f32>>>
  %next = tt.elementwise_inline_asm "identity" {constraints = "=l,l", pure = true, packed_element = 1 : i32} %p : tensor<4x!tt.ptr<f32>> -> tensor<4x!tt.ptr<f32>>
  tt.print "addr" {hex = true, isSigned = array<i32: 0>} : %next : tensor<4x!tt.ptr<f32>>
  tt.store %out, %next : tensor<4x!tt.ptr<!tt.ptr<f32>>>
  tt.return
}
