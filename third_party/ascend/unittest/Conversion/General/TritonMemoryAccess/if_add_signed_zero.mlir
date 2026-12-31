// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,OPT
// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --triton-canonicalize-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,OPT,EARLY
// RUN: triton-opt %s --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each | FileCheck %s
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,OPT

// With bypass=true and base=-0.0 the mask must remain true. Replacing the
// untouched branch with a positive zero delta would clear the sign bit.
// CHECK-LABEL: tt.func public @float_sign_mask(
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: tensor<4xf32>
// CHECK: %[[V:.*]] = scf.if
// CHECK: scf.yield %[[BASE]] : tensor<4xf32>
// CHECK: } else {
// CHECK: %[[SUM:.*]] = arith.addf
// CHECK: scf.yield %[[SUM]] : tensor<4xf32>
// CHECK: arith.bitcast %[[V]]
// CHECK: arith.cmpi slt
// CHECK: tt.return
tt.func public @float_sign_mask(%src: !tt.ptr<f32>, %base: tensor<4xf32>, %bypass: i1) -> tensor<4xi1> {
  %v = scf.if %bypass -> (tensor<4xf32>) {
    scf.yield %base : tensor<4xf32>
  } else {
    %x = tt.load %src : !tt.ptr<f32>
    %d = tt.splat %x : f32 -> tensor<4xf32>
    %s = arith.addf %base, %d : tensor<4xf32>
    scf.yield %s : tensor<4xf32>
  }
  %bits = arith.bitcast %v : tensor<4xf32> to tensor<4xi32>
  %zero = arith.constant dense<0> : tensor<4xi32>
  %mask = arith.cmpi slt, %bits, %zero : tensor<4xi32>
  tt.return %mask : tensor<4xi1>
}

// Integer addition still has an exact zero identity.
// OPT-LABEL: tt.func public @integer_offset(
// OPT: %[[DELTA:.*]] = scf.if
// OPT: } else {
// OPT-NOT: arith.addi
// OPT: scf.yield
// OPT: arith.addi {{.*}}, %[[DELTA]] overflow<nsw>
// OPT: tt.return
tt.func public @integer_offset(%src: !tt.ptr<i32>, %base: tensor<4xi32>, %bypass: i1) -> tensor<4xi32> {
  %v = scf.if %bypass -> (tensor<4xi32>) {
    scf.yield %base : tensor<4xi32>
  } else {
    %x = tt.load %src : !tt.ptr<i32>
    %d = tt.splat %x : i32 -> tensor<4xi32>
    %s = arith.addi %base, %d overflow<nsw> : tensor<4xi32>
    scf.yield %s : tensor<4xi32>
  }
  tt.return %v : tensor<4xi32>
}

// Hoist just the integer result. Preserve the float bypass, the original
// addi used by another operation and the property on the enclosing if.
// EARLY-LABEL: tt.func public @reverse_update(
// EARLY: %[[PAIR:[a-zA-Z0-9_]+]]:2 = scf.if
// EARLY: %[[STEP:[^ ]+]] = tt.splat
// EARLY: arith.addi %[[STEP]], {{.*}} overflow<nuw>
// EARLY: tt.store
// EARLY: %[[F:[^ ]+]] = arith.addf
// EARLY: scf.yield %[[STEP]], %[[F]]
// EARLY: } else {
// EARLY: scf.yield
// EARLY: } {test.keep}
// EARLY: %[[I:[^ ]+]] = arith.addi {{.*}}, %[[PAIR]]#0 overflow<nuw>
// EARLY: tt.return %[[I]], %[[PAIR]]#1
tt.func public @reverse_update(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %base: tensor<4xi32>, %x: tensor<4xf32>, %y: tensor<4xf32>, %flag: i1) -> (tensor<4xi32>, tensor<4xf32>) {
  %i, %f = scf.if %flag -> (tensor<4xi32>, tensor<4xf32>) {
    %v = tt.load %src : !tt.ptr<i32>
    %d = tt.splat %v : i32 -> tensor<4xi32>
    %s = arith.addi %d, %base overflow<nuw> : tensor<4xi32>
    %ptrs = tt.splat %dst : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    tt.store %ptrs, %s : tensor<4x!tt.ptr<i32>>
    %z = arith.addf %x, %y : tensor<4xf32>
    scf.yield %s, %z : tensor<4xi32>, tensor<4xf32>
  } else {
    scf.yield %base, %x : tensor<4xi32>, tensor<4xf32>
  } {test.keep}
  tt.return %i, %f : tensor<4xi32>, tensor<4xf32>
}
