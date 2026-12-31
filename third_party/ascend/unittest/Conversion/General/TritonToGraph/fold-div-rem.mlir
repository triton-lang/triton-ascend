// RUN: triton-opt %s --graph-optimize --verify-each | FileCheck %s
// RUN: triton-opt %s --graph-optimize='compile-on-910-95=true' --verify-each | FileCheck %s

// The quotient is still needed. The dividend can be negative.
// CHECK-LABEL: tt.func @shared_quotient(
// CHECK-SAME: %[[X:[^:]+]]:
// CHECK: %[[Q:.*]] = arith.divsi %[[X]],
// CHECK-NEXT: tt.return %[[X]], %[[Q]]
tt.func @shared_quotient(%x: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %d = arith.constant dense<7> : tensor<8xi32>
  %q = arith.divsi %x, %d : tensor<8xi32>
  %p = arith.muli %d, %q : tensor<8xi32>
  %r = arith.remsi %x, %d : tensor<8xi32>
  %sum = arith.addi %p, %r : tensor<8xi32>
  tt.return %sum, %q : tensor<8xi32>, tensor<8xi32>
}

// A padded stride, a different dividend or divisor, or a different division
// convention invalidates the identity. Preserve flagged arithmetic.
// CHECK-LABEL: tt.func @keep_mismatches(
// CHECK: %[[PAD:.*]] = arith.addi
// CHECK: %[[OTHER_X:.*]] = arith.addi
// CHECK: %[[OTHER_D:.*]] = arith.addi
// CHECK: %[[UNSIGNED:.*]] = arith.addi
// CHECK: %[[MUL_FLAG:.*]] = arith.addi
// CHECK: %[[ADD_FLAG:.*]] = arith.addi {{.*}} overflow<nuw>
// CHECK: tt.return %[[PAD]], %[[OTHER_X]], %[[OTHER_D]], %[[UNSIGNED]], %[[MUL_FLAG]], %[[ADD_FLAG]]
tt.func @keep_mismatches(%x: tensor<8xi32>, %y: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) {
  %d = arith.constant dense<3000> : tensor<8xi32>
  %stride = arith.constant dense<3008> : tensor<8xi32>
  %q = arith.divsi %x, %d : tensor<8xi32>
  %p = arith.muli %q, %d : tensor<8xi32>
  %r = arith.remsi %x, %d : tensor<8xi32>
  %padded = arith.muli %q, %stride : tensor<8xi32>
  %a = arith.addi %r, %padded : tensor<8xi32>
  %ry = arith.remsi %y, %d : tensor<8xi32>
  %b = arith.addi %ry, %p : tensor<8xi32>
  %other_q = arith.divsi %x, %stride : tensor<8xi32>
  %other_p = arith.muli %other_q, %d : tensor<8xi32>
  %c = arith.addi %r, %other_p : tensor<8xi32>
  %ru = arith.remui %x, %d : tensor<8xi32>
  %e = arith.addi %p, %ru : tensor<8xi32>
  %flagged = arith.muli %q, %d overflow<nuw> : tensor<8xi32>
  %f = arith.addi %flagged, %r : tensor<8xi32>
  %g = arith.addi %p, %r overflow<nuw> : tensor<8xi32>
  tt.return %a, %b, %c, %e, %f, %g : tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>
}

// CHECK-LABEL: tt.func @unsupported_divisors(
// CHECK: %[[DYNAMIC:.*]] = arith.addi
// CHECK: %[[ZERO:.*]] = arith.addi
// CHECK: %[[NEGATIVE:.*]] = arith.addi
// CHECK: tt.return %[[DYNAMIC]], %[[ZERO]], %[[NEGATIVE]]
tt.func @unsupported_divisors(%x: tensor<8xi32>, %d: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) {
  %zero = arith.constant dense<0> : tensor<8xi32>
  %neg = arith.constant dense<-1> : tensor<8xi32>
  %q = arith.divsi %x, %d : tensor<8xi32>
  %p = arith.muli %q, %d : tensor<8xi32>
  %r = arith.remsi %x, %d : tensor<8xi32>
  %a = arith.addi %r, %p : tensor<8xi32>
  %q0 = arith.divsi %x, %zero : tensor<8xi32>
  %p0 = arith.muli %q0, %zero : tensor<8xi32>
  %r0 = arith.remsi %x, %zero : tensor<8xi32>
  %b = arith.addi %r0, %p0 : tensor<8xi32>
  %qn = arith.divsi %x, %neg : tensor<8xi32>
  %pn = arith.muli %qn, %neg : tensor<8xi32>
  %rn = arith.remsi %x, %neg : tensor<8xi32>
  %c = arith.addi %rn, %pn : tensor<8xi32>
  tt.return %a, %b, %c : tensor<8xi32>, tensor<8xi32>, tensor<8xi32>
}

// A lookup wraps around n. Only one output discards the wrapped lanes.
// Folding before ConvertModuloToMask could zero-fill the full output.
// CHECK-LABEL: tt.func public @wrapped_load(
// CHECK: %[[WRAP:.*]] = arith.remsi
// CHECK-NOT: arith.divsi
// CHECK: %[[INDEX:.*]] = tt.expand_dims %[[WRAP]]
// CHECK: %[[ADDR:.*]] = tt.addptr %{{.*}}, %[[INDEX]]
// CHECK: %[[VALUE:.*]] = tt.load %[[ADDR]] :
// CHECK: tt.store %{{[^,]+}}, %[[VALUE]],
// CHECK: tt.store %{{[^,]+}}, %[[VALUE]] :
tt.func public @wrapped_load(%input: !tt.ptr<f16>, %short: !tt.ptr<f16>, %full: !tt.ptr<f16>, %n: i32) {
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %end = tt.splat %n : i32 -> tensor<4xi32>
  %x = arith.remsi %i, %end : tensor<4xi32>
  %d = arith.constant dense<3000> : tensor<4xi32>
  %q = arith.divsi %x, %d : tensor<4xi32>
  %p = arith.muli %q, %d : tensor<4xi32>
  %r = arith.remsi %x, %d : tensor<4xi32>
  %sum = arith.addi %r, %p : tensor<4xi32>
  %index = tt.expand_dims %sum {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %base = tt.splat %input : !tt.ptr<f16> -> tensor<4x1x!tt.ptr<f16>>
  %addr = tt.addptr %base, %index : tensor<4x1x!tt.ptr<f16>>, tensor<4x1xi32>
  %value = tt.load %addr : tensor<4x1x!tt.ptr<f16>>
  %guard = arith.cmpi slt, %i, %end : tensor<4xi32>
  %mask = tt.expand_dims %guard {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %out = tt.expand_dims %i {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %a = tt.splat %short : !tt.ptr<f16> -> tensor<4x1x!tt.ptr<f16>>
  %b = tt.splat %full : !tt.ptr<f16> -> tensor<4x1x!tt.ptr<f16>>
  %pa = tt.addptr %a, %out : tensor<4x1x!tt.ptr<f16>>, tensor<4x1xi32>
  %pb = tt.addptr %b, %out : tensor<4x1x!tt.ptr<f16>>, tensor<4x1xi32>
  tt.store %pa, %value, %mask : tensor<4x1x!tt.ptr<f16>>
  tt.store %pb, %value : tensor<4x1x!tt.ptr<f16>>
  tt.return
}
