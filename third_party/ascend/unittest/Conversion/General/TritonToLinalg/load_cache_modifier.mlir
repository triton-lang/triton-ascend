// RUN: triton-opt %s --triton-to-linalg --canonicalize --cse --verify-each --split-input-file | FileCheck %s --implicit-check-not=cache_modifier

// Hints belong to individual reads, even when they share a source pointer.
// CHECK-LABEL: func.func @per_load_cache_modifier(
// CHECK: memref.copy {{.*}} {cache_modifier = "ca"}
// CHECK: memref.copy {{.*}} {cache_modifier = "cg"}
// CHECK: memref.copy {{.*}} {cache_modifier = "cv"}
// CHECK: memref.copy %{{[^,]+}}, %{{[^ ]+}} :
// CHECK: bufferization.materialize_in_destination
module {
  tt.func public @per_load_cache_modifier(%src: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptr = tt.addptr %s, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %limit = tt.splat %n : i32 -> tensor<16xi32>
    %mask = arith.cmpi slt, %r, %limit : tensor<16xi32>
    %zero = arith.constant dense<0.0> : tensor<16xf32>
    %a = tt.load %ptr cacheModifier = ca : tensor<16x!tt.ptr<f32>>
    %b = tt.load %ptr cacheModifier = cg : tensor<16x!tt.ptr<f32>>
    %c = tt.load %ptr, %mask, %zero cacheModifier = cv : tensor<16x!tt.ptr<f32>>
    %d = tt.load %ptr : tensor<16x!tt.ptr<f32>>
    %ab = arith.addf %a, %b : tensor<16xf32>
    %cd = arith.addf %c, %d : tensor<16xf32>
    %sum = arith.addf %ab, %cd : tensor<16xf32>
    %dst = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %q = tt.addptr %dst, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %q, %sum : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @checked_load_cache_modifier(
// CHECK: memref.copy {{.*}} {cache_modifier = "cv"}
// CHECK: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @checked_load_cache_modifier(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %n: i64, %offset: i32) {
    %one = arith.constant 1 : i64
    %p = tt.make_tensor_ptr %src, [%n], [%one], [%offset] {order = array<i32: 0>} : <tensor<8xf32>>
    %q = tt.make_tensor_ptr %dst, [%n], [%one], [%offset] {order = array<i32: 0>} : <tensor<8xf32>>
    %v = tt.load %p cacheModifier = cv {boundaryCheck = array<i32: 0>, padding = 1 : i32} : !tt.ptr<tensor<8xf32>>
    tt.store %q, %v {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @scalar_policy(
// CHECK: memref.load {{.*}}cache_modifier = "ca"
// CHECK: memref.load {{.*}}ascend.read_id = distinct{{.*}}cache_modifier = "cv"
// CHECK: memref.load {{.*}}ascend.read_id = distinct{{.*}}cache_modifier = "cv"
// CHECK: memref.load {{.*}}ascend.read_id = distinct{{.*}}isVolatile = true
// CHECK-NOT: memref.load
// CHECK: scf.if
// CHECK: memref.load {{.*}}cache_modifier = "cg"
// CHECK: } else {
// CHECK-NOT: memref.load
// CHECK: scf.yield
// CHECK: scf.if
// CHECK: bufferization.materialize_in_destination {{.*}}cache_modifier = "wt"
module {
  tt.func public @scalar_policy(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %mask: i1, %other: f32, %write_mask: i1) {
    %a = tt.load %src cacheModifier = ca : !tt.ptr<f32>
    %b = tt.load %src cacheModifier = cv : !tt.ptr<f32>
    %c = tt.load %src cacheModifier = cv : !tt.ptr<f32>
    %d = tt.load %src {isVolatile = true} : !tt.ptr<f32>
    %e = tt.load %src, %mask, %other cacheModifier = cg : !tt.ptr<f32>
    %ab = arith.addf %a, %b : f32
    %cd = arith.addf %c, %d : f32
    %sum = arith.addf %ab, %cd : f32
    %result = arith.addf %sum, %e : f32
    tt.store %dst, %result, %write_mask cacheModifier = wt : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @tensor_refresh(
// CHECK-COUNT-2: memref.copy {{.*}}cache_modifier = "cv"
// CHECK: memref.copy {{.*}}isVolatile = true
// CHECK: bufferization.materialize_in_destination
module {
  tt.func public @tensor_refresh(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptr = tt.addptr %s, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %a = tt.load %ptr cacheModifier = cv : tensor<16x!tt.ptr<f32>>
    %b = tt.load %ptr cacheModifier = cv : tensor<16x!tt.ptr<f32>>
    %c = tt.load %ptr {isVolatile = true} : tensor<16x!tt.ptr<f32>>
    %ab = arith.addf %a, %b : tensor<16xf32>
    %abc = arith.addf %ab, %c : tensor<16xf32>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %q = tt.addptr %d, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %q, %abc : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
