// RUN: split-file %s %t
// RUN: triton-opt %t/dynamic.mlir --triton-decompose-pointers --verify-each --mlir-print-debuginfo -o %t/decomp
// RUN: FileCheck %s --check-prefix=DECOMP --implicit-check-not=arith.divsi < %t/decomp
// RUN: triton-opt %t/decomp --triton-optimize-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=OPT --implicit-check-not=warning: --implicit-check-not=arith.divsi
// RUN: triton-opt %t/dynamic.mlir --triton-memory-access --verify-each -o %t/out 2>%t/diag
// RUN: FileCheck %s --check-prefix=WARN --implicit-check-not=warning: < %t/diag
// RUN: triton-opt %t/decomp --triton-optimize-memory-access --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each -o %t/decomposed 2>%t/decomposed.diag
// RUN: FileCheck %s --check-prefix=WARN --implicit-check-not=warning: < %t/decomposed.diag
// RUN: diff %t/out %t/decomposed
// RUN: FileCheck %s --implicit-check-not='!tt.ptr' --implicit-check-not=tt.load < %t/out
// RUN: not triton-opt %t/invalid.mlir --triton-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=ERROR --implicit-check-not=warning: --implicit-check-not=error:

//--- dynamic.mlir

// The initial displacement is in bytes. Only conversion can divide it by
// four under the caller's runtime guarantee. Each loop step is eight words.
// WARN: scalar-init:1:1: warning: cannot prove that all offsets of this widening pointer bitcast are divisible by 4
// DECOMP-LABEL: tt.func public @widen_loop(
// DECOMP: %[[P:.*]] = tt.addptr %arg0, %arg1 : !tt.ptr<i8>, i32
// DECOMP: %[[W:.*]] = tt.bitcast %[[P]] : !tt.ptr<i8> -> !tt.ptr<i32>
// DECOMP: %[[END:.*]]:2 = scf.for {{.*}} iter_args(%[[OFF:[^ ]+]] = {{.*}}, %[[PITCH:[^ ]+]] = {{.*}}) -> (index, index)
// DECOMP: %[[STEP:.*]] = arith.constant 8 : index
// DECOMP: %[[NEXT:.*]] = arith.addi %[[OFF]], %[[STEP]] : index
// DECOMP: %[[ONE:.*]] = arith.constant 1 : index
// DECOMP: scf.yield %[[NEXT]], %[[ONE]] : index, index
// DECOMP: %[[I64:.*]] = arith.index_cast %[[END]]#0 : index to i64
// DECOMP: tt.splat %[[I64]] : i64 -> tensor<8xi64>
// DECOMP: tt.splat %[[W]] : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
// OPT-LABEL: tt.func public @widen_loop(
// OPT: %[[STEP:.*]] = arith.constant 8 : index
// OPT: %[[P:.*]] = tt.addptr %arg0, %arg1 : !tt.ptr<i8>, i32
// OPT: %[[W:.*]] = tt.bitcast %[[P]] : !tt.ptr<i8> -> !tt.ptr<i32>
// OPT: %[[END:.*]] = scf.for {{.*}} iter_args(%[[OFF:[^ ]+]] = {{.*}}) -> (index)
// OPT: %[[NEXT:.*]] = arith.addi %[[OFF]], %[[STEP]] : index
// OPT: scf.yield %[[NEXT]] : index
// OPT: arith.index_cast %[[END]] : index to i64
// OPT: tt.splat %[[W]] : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
// CHECK-LABEL: tt.func public @widen_loop(
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[BYTES:.*]] = arith.index_cast %arg1 : i32 to index
// CHECK: arith.divsi %[[BYTES]], %[[FOUR]] : index
// CHECK: memref.copy
// CHECK: tt.return
tt.func public @widen_loop(%src: !tt.ptr<i8>, %shift: i32, %n: index) -> tensor<8xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %inc = arith.constant dense<8> : tensor<8xi32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %p = tt.addptr %src, %shift : !tt.ptr<i8>, i32
  %w = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32> loc("scalar-init":1:1)
  %s = tt.splat %w : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %init = tt.addptr %s, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<8x!tt.ptr<i32>>) {
    %next = tt.addptr %arg, %inc : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    scf.yield %next : tensor<8x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<8x!tt.ptr<i32>>
  tt.return %v : tensor<8xi32>
}

// A shared cast must survive both scalar and tensor rewrites. The condition
// forwards a different scalar offset even when the after region never runs.
// WARN: shared-init:1:1: warning: cannot prove that all offsets of this widening pointer bitcast are divisible by 4
// OPT-LABEL: tt.func public @widen_while(
// OPT: scf.while {{.*}} : (i32, i64, tensor<8xi64>) -> (i32, i64, tensor<8xi64>)
// OPT: scf.condition({{.*}}) {{.*}} : i32, i64, tensor<8xi64>
// OPT: arith.select {{.*}} : tensor<8xi1>, tensor<8xi64>
// OPT: scf.yield {{.*}} : i32, i64, tensor<8xi64>
// CHECK-LABEL: tt.func public @widen_while(
// CHECK: scf.while
// CHECK: scf.condition
// CHECK: arith.select {{.*}} : tensor<8xi1>, tensor<8xi64>
// CHECK: tt.return
tt.func public @widen_while(%src: !tt.ptr<i8>, %shift: i32, %n: i32, %take: tensor<8xi1>) -> (i32, tensor<8xi32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %inc = arith.constant dense<8> : tensor<8xi32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %p = tt.addptr %src, %shift : !tt.ptr<i8>, i32
  %w = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32> loc("shared-init":1:1)
  %s = tt.splat %w : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %init = tt.addptr %s, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %end:3 = scf.while (%iv = %c0, %scalar = %w, %arg = %init)
      : (i32, !tt.ptr<i32>, tensor<8x!tt.ptr<i32>>) -> (i32, !tt.ptr<i32>, tensor<8x!tt.ptr<i32>>) {
    %again = arith.cmpi slt, %iv, %n : i32
    %forward = tt.addptr %scalar, %c1 : !tt.ptr<i32>, i32
    scf.condition(%again) %iv, %forward, %arg : i32, !tt.ptr<i32>, tensor<8x!tt.ptr<i32>>
  } do {
  ^bb0(%iv: i32, %scalar: !tt.ptr<i32>, %arg: tensor<8x!tt.ptr<i32>>):
    %next = arith.addi %iv, %c1 : i32
    %q = tt.addptr %arg, %inc : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %selected = arith.select %take, %q, %arg : tensor<8xi1>, tensor<8x!tt.ptr<i32>>
    scf.yield %next, %scalar, %selected : i32, !tt.ptr<i32>, tensor<8x!tt.ptr<i32>>
  }
  %v = tt.load %end#1 : !tt.ptr<i32>
  %tile = tt.load %end#2 : tensor<8x!tt.ptr<i32>>
  tt.return %v, %tile : i32, tensor<8xi32>
}

// Each lane already has a base. The select chooses a displacement in words.
// WARN: tensor-init:1:1: warning: cannot prove that all offsets of this widening pointer bitcast are divisible by 4
// OPT-LABEL: tt.func public @widen_tensor_select_loop(
// OPT: %[[BASE:.*]] = tt.bitcast {{.*}} : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>>
// OPT: scf.for {{.*}} iter_args({{.*}}) -> (tensor<8xi64>)
// OPT: arith.select {{.*}} : tensor<8xi1>, tensor<8xi64>
// OPT: tt.addptr %[[BASE]], {{.*}} : tensor<8x!tt.ptr<i32>>, tensor<8xi64>
// CHECK-LABEL: tt.func public @widen_tensor_select_loop(
// CHECK: arith.divsi {{.*}} : tensor<8xi64>
// CHECK: arith.select {{.*}} : tensor<8xi1>, tensor<8xi64>
// CHECK: tt.return
tt.func public @widen_tensor_select_loop(%src: !tt.ptr<i8>, %shift: i32, %n: index, %take: tensor<8xi1>) -> tensor<8xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %inc = arith.constant dense<8> : tensor<8xi32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %four = arith.constant dense<4> : tensor<8xi32>
  %bytes = arith.muli %i, %four : tensor<8xi32>
  %p = tt.addptr %src, %shift : !tt.ptr<i8>, i32
  %s = tt.splat %p : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
  %q0 = tt.addptr %s, %bytes : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
  %init = tt.bitcast %q0 : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>> loc("tensor-init":1:1)
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<8x!tt.ptr<i32>>) {
    %q = tt.addptr %arg, %inc : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %next = arith.select %take, %q, %arg : tensor<8xi1>, tensor<8x!tt.ptr<i32>>
    scf.yield %next : tensor<8x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<8x!tt.ptr<i32>>
  tt.return %v : tensor<8xi32>
}

//--- invalid.mlir

// ERROR: invalid-init:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func public @invalid_init(%src: !tt.ptr<i8>, %n: index) -> tensor<8xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i32
  %inc = arith.constant dense<8> : tensor<8xi32>
  %p = tt.addptr %src, %one : !tt.ptr<i8>, i32
  %w = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32> loc("invalid-init":1:1)
  %init = tt.splat %w : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<8x!tt.ptr<i32>>) {
    %next = tt.addptr %arg, %inc : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    scf.yield %next : tensor<8x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<8x!tt.ptr<i32>>
  tt.return %v : tensor<8xi32>
}
