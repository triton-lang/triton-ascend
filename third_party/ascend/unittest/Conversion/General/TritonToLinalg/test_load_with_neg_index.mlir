// RUN: triton-opt --triton-to-linalg="global-kernel=false named-ops=true" --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @neg_index_from_arg(
// CHECK-SAME: %[[BASE:[^ ,]+]]: memref<?xf32>
// CHECK: %[[NEG:.*]] = arith.constant -6 : index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[NEG]]], sizes: [12], strides: [1]
// CHECK-SAME: to memref<12xf32, strided<[1], offset: ?>>
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<12xf32>
// CHECK: linalg.fill {{.*}} outs(%[[ALLOC]] : memref<12xf32>)
// CHECK: %[[SRC:.*]] = memref.subview %[[VIEW]][6] [6] [1]
// CHECK: %[[DST:.*]] = memref.subview %[[ALLOC]][6] [6] [1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
module {
  tt.func public @neg_index_from_arg(
      %in_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %cst_other = arith.constant dense<0.000000e+00> : tensor<12xf32>
    %cst_neg = arith.constant dense<-6> : tensor<12xi32>
    %cst_six = arith.constant dense<6> : tensor<12xi32>
    %range = tt.make_range {end = 12 : i32, start = 0 : i32} : tensor<12xi32>
    %mask = arith.cmpi sge, %range, %cst_six : tensor<12xi32>
    %offs = arith.addi %range, %cst_neg : tensor<12xi32>
    %in_splat = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<12x!tt.ptr<f32>>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<12x!tt.ptr<f32>>, tensor<12xi32>
    %loaded = tt.load %in_ptrs, %mask, %cst_other : tensor<12x!tt.ptr<f32>>
    %out_splat = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<12x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_splat, %range : tensor<12x!tt.ptr<f32>>, tensor<12xi32>
    tt.store %out_ptrs, %loaded : tensor<12x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @neg_index_from_int_to_ptr(
// CHECK-SAME: %[[BASE:[^ ,]+]]: i64
// CHECK: %[[NEG:.*]] = arith.constant -6 : index
// CHECK-NOT: memref.extract_aligned_pointer_as_index
// CHECK: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[BASE]]) {{.*}} : memref<?xf32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [%[[NEG]]], sizes: [12], strides: [1]
// CHECK-SAME: to memref<12xf32, strided<[1], offset: ?>>
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<12xf32>
// CHECK: linalg.fill {{.*}} outs(%[[ALLOC]] : memref<12xf32>)
// CHECK: %[[SRC:.*]] = memref.subview %[[VIEW]][6] [6] [1]
// CHECK: %[[DST:.*]] = memref.subview %[[ALLOC]][6] [6] [1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
module {
  tt.func public @neg_index_from_int_to_ptr(
      %addr: i64,
      %out_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %cst_other = arith.constant dense<0.000000e+00> : tensor<12xf32>
    %cst_neg = arith.constant dense<-6> : tensor<12xi32>
    %cst_six = arith.constant dense<6> : tensor<12xi32>
    %range = tt.make_range {end = 12 : i32, start = 0 : i32} : tensor<12xi32>
    %mask = arith.cmpi sge, %range, %cst_six : tensor<12xi32>
    %offs = arith.addi %range, %cst_neg : tensor<12xi32>
    %in_ptr = tt.int_to_ptr %addr : i64 -> !tt.ptr<f32>
    %in_splat = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<12x!tt.ptr<f32>>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<12x!tt.ptr<f32>>, tensor<12xi32>
    %loaded = tt.load %in_ptrs, %mask, %cst_other : tensor<12x!tt.ptr<f32>>
    %out_splat = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<12x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_splat, %range : tensor<12x!tt.ptr<f32>>, tensor<12xi32>
    tt.store %out_ptrs, %loaded : tensor<12x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @neg_index_zero_offset(
// CHECK-SAME: %[[BASE:[^ ,]+]]: memref<?xf32>
// CHECK-NOT: memref.extract_aligned_pointer_as_index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [0], sizes: [12], strides: [1]
// CHECK: memref.copy %[[VIEW]],
// CHECK-NOT: memref.extract_aligned_pointer_as_index
module {
  tt.func public @neg_index_zero_offset(
      %in_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %cst_other = arith.constant dense<0.000000e+00> : tensor<12xf32>
    %range = tt.make_range {end = 12 : i32, start = 0 : i32} : tensor<12xi32>
    %true = arith.constant dense<true> : tensor<12xi1>
    %in_splat = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<12x!tt.ptr<f32>>
    %in_ptrs = tt.addptr %in_splat, %range : tensor<12x!tt.ptr<f32>>, tensor<12xi32>
    %loaded = tt.load %in_ptrs, %true, %cst_other : tensor<12x!tt.ptr<f32>>
    %out_splat = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<12x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_splat, %range : tensor<12x!tt.ptr<f32>>, tensor<12xi32>
    tt.store %out_ptrs, %loaded : tensor<12x!tt.ptr<f32>>
    tt.return
  }
}
