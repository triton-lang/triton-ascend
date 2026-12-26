// RUN: triton-opt --triton-memory-access '--triton-to-linalg=global-kernel=false named-ops=True' --split-input-file %s | FileCheck %s
// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --split-input-file --verify-each | FileCheck %s --check-prefix=DYNAMIC
// DYNAMIC-LABEL: func.func @load_other_mask(
// DYNAMIC: tensor.extract_slice {{.*}} [1] : tensor<128xf32> to tensor<?xf32>
// DYNAMIC: bufferization.materialize_in_destination

// Case 1: other = uitofp(mask) -> select(mask, loaded, zeros)
// CHECK-LABEL: func.func @load_other_mask
// Both accesses use the same active prefix; inactive padding is never stored.
// CHECK: %[[COUNT:.*]] = arith.subi %{{.*}}, %{{.*}} : index
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<128xf32>
// CHECK: %[[SRC:.*]] = memref.subview %{{.*}}[0] [%[[COUNT]]] [1]
// CHECK: %[[DST:.*]] = memref.subview %[[ALLOC]][0] [%[[COUNT]]] [1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
// CHECK: %[[LOADED:.*]] = bufferization.to_tensor %[[ALLOC]]
// CHECK: %[[VALID:.*]] = tensor.extract_slice %[[LOADED]][0] [%[[COUNT]]] [1]
// CHECK: %[[OUT:.*]] = memref.subview %{{.*}}[0] [%[[COUNT]]] [1]
// CHECK: bufferization.materialize_in_destination %[[VALID]] in writable %[[OUT]]
// CHECK: return

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @load_other_mask(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %3 = tt.splat %1 : i32 -> tensor<128xi32>
    %4 = arith.addi %3, %2 : tensor<128xi32>
    %5 = tt.splat %arg2 : i32 -> tensor<128xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<128xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %8 = tt.addptr %7, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %9 = arith.uitofp %6 : tensor<128xi1> to tensor<128xf32>
    %10 = tt.load %8, %6, %9 : tensor<128x!tt.ptr<f32>>
    %11 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %12 = tt.addptr %11, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %12, %10, %6 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Case 1b: other = extui(mask) for int8 — same select with zeros.
// CHECK-LABEL: func.func @load_other_mask_i8
// Both accesses use the same active prefix; inactive padding is never stored.
// CHECK: %[[COUNT:.*]] = arith.subi %{{.*}}, %{{.*}} : index
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<128xi8>
// CHECK: %[[SRC:.*]] = memref.subview %{{.*}}[0] [%[[COUNT]]] [1]
// CHECK: %[[DST:.*]] = memref.subview %[[ALLOC]][0] [%[[COUNT]]] [1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
// CHECK: %[[LOADED:.*]] = bufferization.to_tensor %[[ALLOC]]
// CHECK: %[[VALID:.*]] = tensor.extract_slice %[[LOADED]][0] [%[[COUNT]]] [1]
// CHECK: %[[OUT:.*]] = memref.subview %{{.*}}[0] [%[[COUNT]]] [1]
// CHECK: bufferization.materialize_in_destination %[[VALID]] in writable %[[OUT]]
// CHECK: return

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @load_other_mask_i8(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: i32) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %3 = tt.splat %1 : i32 -> tensor<128xi32>
    %4 = arith.addi %3, %2 : tensor<128xi32>
    %5 = tt.splat %arg2 : i32 -> tensor<128xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<128xi32>
    %7 = tt.splat %arg0 : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>>
    %8 = tt.addptr %7, %4 : tensor<128x!tt.ptr<i8>>, tensor<128xi32>
    %9 = arith.extui %6 : tensor<128xi1> to tensor<128xi8>
    %10 = tt.load %8, %6, %9 : tensor<128x!tt.ptr<i8>>
    %11 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>>
    %12 = tt.addptr %11, %4 : tensor<128x!tt.ptr<i8>>, tensor<128xi32>
    tt.store %12, %10, %6 : tensor<128x!tt.ptr<i8>>
    tt.return
  }
}

// -----

// Case 2: other = prior full load tensor -> select(mask, loaded, other)
// CHECK-LABEL: func.func @load_other_tensor
// The full output retains the other tensor outside the loaded prefix.
// CHECK: %[[COUNT:.*]] = arith.subi %{{.*}}, %{{.*}} : index
// CHECK: memref.copy
// CHECK: %[[OTHER:.*]] = bufferization.to_tensor
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<128xf32>
// CHECK: memref.copy
// CHECK: %[[LOADED:.*]] = bufferization.to_tensor %[[ALLOC]]
// CHECK: %[[VALID:.*]] = tensor.extract_slice %[[LOADED]][0] [%[[COUNT]]] [1]
// CHECK: %[[RESULT:.*]] = tensor.insert_slice %[[VALID]] into %[[OTHER]][0] [%[[COUNT]]] [1]
// CHECK: bufferization.materialize_in_destination %[[RESULT]]
// CHECK: return

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @load_other_tensor(%in_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %fill_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %N: i32) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %3 = tt.splat %1 : i32 -> tensor<128xi32>
    %4 = arith.addi %3, %2 : tensor<128xi32>
    %5 = tt.splat %N : i32 -> tensor<128xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<128xi32>
    %7 = tt.splat %fill_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %8 = tt.addptr %7, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %9 = tt.load %8 : tensor<128x!tt.ptr<f32>>
    %10 = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %12 = tt.load %11, %6, %9 : tensor<128x!tt.ptr<f32>>
    %13 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %14 = tt.addptr %13, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %14, %12 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// A partial int8 load must not zero-pad the inactive tail of the other load.
// CHECK-LABEL: func.func @load_other_tensor_i8(
// CHECK: %[[OTHER:.*]] = bufferization.to_tensor
// CHECK: memref.copy
// CHECK: %[[LOADED:.*]] = bufferization.to_tensor
// CHECK-NOT: tensor.insert_slice
// CHECK: arith.select {{.*}}, %[[LOADED]], %[[OTHER]]
// CHECK: return
tt.func public @load_other_tensor_i8(%src: !tt.ptr<i8>, %fill: !tt.ptr<i8>, %n: i32) -> tensor<128xi8> {
  %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
  %limit = tt.splat %n : i32 -> tensor<128xi32>
  %mask = arith.cmpi slt, %i, %limit : tensor<128xi32>
  %fb = tt.splat %fill : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>>
  %fp = tt.addptr %fb, %i : tensor<128x!tt.ptr<i8>>, tensor<128xi32>
  %other = tt.load %fp : tensor<128x!tt.ptr<i8>>
  %base = tt.splat %src : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>>
  %ptr = tt.addptr %base, %i : tensor<128x!tt.ptr<i8>>, tensor<128xi32>
  %v = tt.load %ptr, %mask, %other : tensor<128x!tt.ptr<i8>>
  tt.return %v : tensor<128xi8>
}

// -----

// Case 3: Scalar other=0.0 (unchanged fill path)
// CHECK-LABEL: func.func @load_other_scalar_zero
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<128xf32>
// CHECK: linalg.fill ins(%[[CST]] : f32) outs(%[[ALLOC]] : memref<128xf32>)
// CHECK: memref.copy
// CHECK: bufferization.to_tensor %[[ALLOC]]

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @load_other_scalar_zero(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128xf32>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %3 = tt.splat %1 : i32 -> tensor<128xi32>
    %4 = arith.addi %3, %2 : tensor<128xi32>
    %5 = tt.splat %arg2 : i32 -> tensor<128xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<128xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %8 = tt.addptr %7, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %9 = tt.load %8, %6, %cst : tensor<128x!tt.ptr<f32>>
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %11, %9, %6 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Case 4: discrete mask (offs % 2 == 0) + other = prior tensor.
// The residual predicate guards each actual load; inactive lanes keep other.
// CHECK-LABEL: func.func @load_other_tensor_discrete_mask
// CHECK: %[[MASK:.*]] = arith.cmpi eq, {{.*}} : tensor<128xi32>
// CHECK: %[[MASK8:.*]] = arith.extui %[[MASK]] : tensor<128xi1> to tensor<128xi8>
// CHECK: %[[OTHER_VIEW:.*]] = memref.reinterpret_cast %arg4 {{.*}}sizes: [128], strides: [1]
// CHECK: memref.copy %[[OTHER_VIEW]], %[[OTHER_BUF:[a-zA-Z0-9_]+]]
// CHECK: %[[OTHER:.*]] = bufferization.to_tensor %[[OTHER_BUF]]
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<128xf32>
// CHECK: scf.for %[[I:.*]] = %c0 to %c128 step %c1
// CHECK: %[[BYTE:.*]] = tensor.extract %[[MASK8]][%[[I]]] : tensor<128xi8>
// CHECK: %[[ACTIVE:.*]] = arith.trunci %[[BYTE]] : i8 to i1
// CHECK: %[[VALUE:.*]] = scf.if %[[ACTIVE]] -> (f32)
// CHECK: %[[INPUT:.*]] = memref.reinterpret_cast %arg2 {{.*}}sizes: [1], strides: [1]
// CHECK: %[[READ:.*]] = memref.load %[[INPUT]][%c0]
// CHECK: scf.yield %[[READ]] : f32
// CHECK: } else {
// CHECK-NEXT: %[[FALLBACK:.*]] = tensor.extract %[[OTHER]][%[[I]]] : tensor<128xf32>
// CHECK-NEXT: scf.yield %[[FALLBACK]] : f32
// CHECK: memref.store %[[VALUE]], %[[BUF]][%[[I]]]
// CHECK: %[[RESULT:.*]] = bufferization.to_tensor %[[BUF]]
// CHECK: bufferization.materialize_in_destination %[[RESULT]] in writable

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @load_other_tensor_discrete_mask(%in_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %other_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %N: i32) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %3 = tt.splat %1 : i32 -> tensor<128xi32>
    %4 = arith.addi %3, %2 : tensor<128xi32>
    %5 = tt.splat %c2_i32 : i32 -> tensor<128xi32>
    %6 = arith.remsi %4, %5 : tensor<128xi32>
    %7 = tt.splat %c0_i32 : i32 -> tensor<128xi32>
    %8 = arith.cmpi eq, %6, %7 : tensor<128xi32>
    %9 = tt.splat %other_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %10 = tt.addptr %9, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %11 = tt.load %10 : tensor<128x!tt.ptr<f32>>
    %12 = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %13 = tt.addptr %12, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %14 = tt.load %13, %8, %11 : tensor<128x!tt.ptr<f32>>
    %15 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %16 = tt.addptr %15, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %16, %14 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
