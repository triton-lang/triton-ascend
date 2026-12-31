// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --split-input-file | FileCheck %s

// The stored value is computed after the indirect address, as in the community
// test_conditional_store_pipeline test.
// A masked index load without other keeps the unstructured memory access path.
// CHECK-LABEL: func.func @conditional_store_value_after_pointer
// CHECK: scf.for
// CHECK: scf.if
// CHECK: %[[VALUE:.*]] = arith.addi
// CHECK: memref.store %[[VALUE]],
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @conditional_store_value_after_pointer(%indices: !tt.ptr<i32>, %output: !tt.ptr<i32>, %condition: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c17 = arith.constant 17 : i32
    scf.for %i = %c0 to %c17 step %c1 : i32 {
      %index_ptr = tt.addptr %indices, %i : !tt.ptr<i32>, i32
      %index_ptrs = tt.splat %index_ptr : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
      %index_mask = tt.splat %condition : i1 -> tensor<1xi1>
      %index = tt.load %index_ptrs, %index_mask : tensor<1x!tt.ptr<i32>>
      scf.if %condition {
        %base = tt.splat %output : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
        %ptr = tt.addptr %base, %index : tensor<1x!tt.ptr<i32>>, tensor<1xi32>
        %value = arith.addi %i, %c1 : i32
        %values = tt.splat %value : i32 -> tensor<1xi32>
        tt.store %ptr, %values : tensor<1x!tt.ptr<i32>>
      }
    }
    tt.return
  }
}

// -----

// Both the value and mask are defined after the address. The store must remain
// inside the conditional region where these operands are available.
// CHECK-LABEL: func.func @masked_store_value_after_pointer
// CHECK: scf.if
// CHECK: %[[VALUE:.*]] = arith.addi
// CHECK: %[[VALUES:.*]] = tensor.insert %[[VALUE]]
// CHECK: %[[MASK:.*]] = arith.cmpi
// CHECK: %[[ACTIVE_COUNT:.*]] = arith.index_castui %[[MASK]] : i1 to index
// CHECK: scf.for %[[LANE:[^ ]+]] = %{{.*}} to %[[ACTIVE_COUNT]] step
// CHECK: %[[ELEMENT:.*]] = tensor.extract %[[VALUES]][%[[LANE]]]
// CHECK: memref.store %[[ELEMENT]],
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @masked_store_value_after_pointer(%indices: !tt.ptr<i32>, %output: !tt.ptr<i32>, %value: i32, %limit: i32, %condition: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %index_ptrs = tt.splat %indices : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %index_mask = tt.splat %condition : i1 -> tensor<1xi1>
    %index = tt.load %index_ptrs, %index_mask : tensor<1x!tt.ptr<i32>>
    %base = tt.splat %output : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %index : tensor<1x!tt.ptr<i32>>, tensor<1xi32>
    scf.if %condition {
      %next = arith.addi %value, %c1 : i32
      %values = tt.splat %next : i32 -> tensor<1xi32>
      %enabled = arith.cmpi slt, %c0, %limit : i32
      %mask = tt.splat %enabled : i1 -> tensor<1xi1>
      tt.store %ptr, %values, %mask : tensor<1x!tt.ptr<i32>>
    }
    tt.return
  }
}

// -----

// An indirect load must observe the store between the address calculation and
// the load. Moving the load next to its address would reverse these accesses.
// Use multiple indices so the load takes the unstructured scalar-loop path.
// CHECK-LABEL: func.func @indirect_load_after_store
// CHECK: bufferization.materialize_in_destination
// CHECK: %[[BUFFER:.*]] = memref.alloc() : memref<2xi32>
// CHECK: scf.for %[[LANE:[^ ]+]] =
// CHECK: %[[LOADED:.*]] = memref.load
// CHECK: memref.store %[[LOADED]], %[[BUFFER]][%[[LANE]]]
// CHECK: %[[VALUES:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: bufferization.materialize_in_destination %[[VALUES]]
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @indirect_load_after_store(%indices: !tt.ptr<i32>, %data: !tt.ptr<i32>, %output: !tt.ptr<i32>, %value: i32) {
    %offsets = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %index_base = tt.splat %indices : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %index_ptrs = tt.addptr %index_base, %offsets : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %index = tt.load %index_ptrs : tensor<2x!tt.ptr<i32>>
    %base = tt.splat %data : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %index : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    tt.store %data, %value : !tt.ptr<i32>
    %loaded = tt.load %ptr : tensor<2x!tt.ptr<i32>>
    %output_base = tt.splat %output : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %dest = tt.addptr %output_base, %offsets : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    tt.store %dest, %loaded : tensor<2x!tt.ptr<i32>>
    tt.return
  }
}
