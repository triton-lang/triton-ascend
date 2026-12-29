// RUN: triton-opt %s --triton-to-structured="compile-on-910-95=true" --discrete-mask-access-conversion="compile-on-910-95=true compile-mode=simd_simt" --triton-to-unstructure="compile-on-910-95=true compile-mode=simd_simt" --triton-to-structured="compile-on-910-95=true" --triton-to-linalg="compile-on-910-95=true compile-mode=simd_simt" --verify-each | FileCheck %s
// RUN: sed 's/vector_mode = "simt"/vector_mode = "simd"/g' %s | triton-opt --triton-to-structured="compile-on-910-95=true" | FileCheck %s --check-prefix=SIMD

// The index is loaded outside the scope. Preserve both the load direction
// and the broadcast of the small pointer tensor in the SIMT region.
// CHECK-LABEL: func.func @masked_gather(
// CHECK-NOT: to !tt.ptr
// CHECK: scope.scope
// CHECK: builtin.unrealized_conversion_cast {{.*}} to !tt.ptr<f32>
// CHECK: %[[ROW:.*]] = tt.addptr {{.*}} : tensor<1x16x!tt.ptr<f32>>, tensor<1x16xi32>
// CHECK: %[[ROWS:.*]] = tt.broadcast %[[ROW]] : tensor<1x16x!tt.ptr<f32>> -> tensor<32x16x!tt.ptr<f32>>
// CHECK: %[[PTR:.*]] = tt.addptr %[[ROWS]],
// CHECK: %[[VAL:.*]] = tt.load %[[PTR]], %{{[^,]+}}, %{{[a-zA-Z0-9_]+}} : tensor<32x16x!tt.ptr<f32>>
// CHECK-NOT: tt.trans
// CHECK: scope.return %[[VAL]]
// SIMD-LABEL: tt.func public @masked_gather(
// SIMD: tt.load {{.*}}ImplicitPermuteHandled{{.*}}tensor<16x32x!tt.ptr<f32>>
// SIMD: tt.trans
tt.func public @masked_gather(%base: !tt.ptr<f32>, %idx: !tt.ptr<i32>, %out: !tt.ptr<f32>) {
  %n = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %d = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %indices = tt.splat %idx : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
  %ip = tt.addptr %indices, %n : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
  %token = tt.load %ip : tensor<16x!tt.ptr<i32>>
  %zero = arith.constant dense<0> : tensor<16xi32>
  %valid = arith.cmpi sge, %token, %zero : tensor<16xi32>
  %result = scope.scope : () -> (tensor<32x16xf32>) {
    %t = tt.expand_dims %token {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %stride = arith.constant dense<32> : tensor<1x16xi32>
    %offset = arith.muli %t, %stride : tensor<1x16xi32>
    %basevec = tt.splat %base : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>>
    %row = tt.addptr %basevec, %offset : tensor<1x16x!tt.ptr<f32>>, tensor<1x16xi32>
    %rows = tt.broadcast %row : tensor<1x16x!tt.ptr<f32>> -> tensor<32x16x!tt.ptr<f32>>
    %dcol = tt.expand_dims %d {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %ds = tt.broadcast %dcol : tensor<32x1xi32> -> tensor<32x16xi32>
    %p = tt.addptr %rows, %ds : tensor<32x16x!tt.ptr<f32>>, tensor<32x16xi32>
    %m = tt.expand_dims %valid {axis = 0 : i32} : tensor<16xi1> -> tensor<1x16xi1>
    %mask = tt.broadcast %m : tensor<1x16xi1> -> tensor<32x16xi1>
    %other = arith.constant dense<0.0> : tensor<32x16xf32>
    %v = tt.load %p, %mask, %other : tensor<32x16x!tt.ptr<f32>>
    scope.return %v : tensor<32x16xf32>
  } {vector_mode = "simt"}
  %flat = tt.reshape %result : tensor<32x16xf32> -> tensor<512xf32>
  %off = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
  %dst = tt.splat %out : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
  %pout = tt.addptr %dst, %off : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
  tt.store %pout, %flat : tensor<512x!tt.ptr<f32>>
  tt.return
}

// Two sibling scopes capture the same base. The memref-to-pointer cast
// belongs in each scope, even when CSE shares the initial materialization.
// CHECK-LABEL: func.func @shared_base(
// CHECK-NOT: to !tt.ptr
// CHECK: scope.scope
// CHECK: builtin.unrealized_conversion_cast {{.*}} to !tt.ptr<f32>
// CHECK: tt.load
// CHECK: scope.return
// CHECK: scope.scope
// CHECK: builtin.unrealized_conversion_cast {{.*}} to !tt.ptr<f32>
// CHECK: tt.load
// CHECK: scope.return
tt.func public @shared_base(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
  %n = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %i = arith.constant dense<16> : tensor<16xi32>
  %m = arith.addi %n, %i : tensor<16xi32>
  %a = scope.scope : () -> (tensor<16xf32>) {
    %v = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %p = tt.addptr %v, %n : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %x = tt.load %p : tensor<16x!tt.ptr<f32>>
    scope.return %x : tensor<16xf32>
  } {vector_mode = "simt"}
  %b = scope.scope : () -> (tensor<16xf32>) {
    %v = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %p = tt.addptr %v, %m : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %x = tt.load %p : tensor<16x!tt.ptr<f32>>
    scope.return %x : tensor<16xf32>
  } {vector_mode = "simt"}
  %sum = arith.addf %a, %b : tensor<16xf32>
  %vout = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %pout = tt.addptr %vout, %n : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  tt.store %pout, %sum : tensor<16x!tt.ptr<f32>>
  tt.return
}
