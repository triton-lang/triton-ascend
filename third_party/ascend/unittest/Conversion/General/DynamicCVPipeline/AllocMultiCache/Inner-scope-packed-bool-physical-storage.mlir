// RUN: triton-opt --add_multi_buffer_inner_scope --split-input-file %s -verify-each | FileCheck %s

// Logical rows contain 128 bits, but every PLDS row owns 256 bits. Ring
// slots and consumer snapshots must allocate all 128 physical bytes.
// CHECK-LABEL: func.func @packed_outer_two_slots
// CHECK: memref.alloc() {alignment = 32 : i64, packed_bool_storage} : memref<128xi8, #hivm.address_space<ub>>
// CHECK: memref.view {{.*}} to memref<4x256xi1, #hivm.address_space<ub>>
// CHECK: memref.subview {{.*}} [4, 128] [1, 1]
// CHECK: memref.alloc() {alignment = 32 : i64, packed_bool_storage, ssbuffer.block_id = 2 : i32} : memref<128xi8, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy
// CHECK: bufferization.to_tensor {{.*}} {packed_bool_storage{{[,}]}}
// CHECK-NOT: memref.alloc() {{.*}} : memref<4x128xi1
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.intra_buf_count = 2 : i32} {
  func.func @packed_outer_two_slots(%input: tensor<4x128xi1>, %condition: i1) {
    %bit_zero = arith.constant 0 : index
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %end = arith.constant 8 : i32
    scope.scope : () -> () {
      scf.for %i = %zero to %end step %one : i32 {
        %storage = memref.alloc() {alignment = 32 : i64, packed_bool_storage, ssbuffer.block_id = 1 : i32} : memref<128xi8, #hivm.address_space<ub>>
        %bits = memref.view %storage[%bit_zero][] : memref<128xi8, #hivm.address_space<ub>> to memref<4x256xi1, #hivm.address_space<ub>>
        %logical = memref.subview %bits[0, 0] [4, 128] [1, 1] : memref<4x256xi1, #hivm.address_space<ub>> to memref<4x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
        %m = bufferization.to_tensor %logical restrict writable {packed_bool_storage, ssbuffer.block_id = 1 : i32} : memref<4x128xi1, strided<[256, 1]>, #hivm.address_space<ub>> to tensor<4x128xi1>
        %carry = scf.if %condition -> tensor<4x128xi1> {
          scf.yield %input : tensor<4x128xi1>
        } else {
          scf.yield %m : tensor<4x128xi1>
        } {ssbuffer.block_id = 2 : i32}
      } {ssbuffer.main_loop = 1 : i64, ssbuffer.explicit_main_loop, ssbuffer.outer_event_control_count = 0 : i32}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    return
  }
}


// -----

// One-slot snapshots must own the padded physical storage too.
// CHECK-LABEL: func.func @packed_outer_one_slot
// CHECK: memref.alloc() {alignment = 32 : i64, packed_bool_storage, ssbuffer.block_id = 2 : i32} : memref<128xi8, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy
// CHECK: bufferization.to_tensor {{.*}} {packed_bool_storage{{[,}]}}
// CHECK-NOT: memref.alloc() {{.*}} : memref<4x128xi1
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.intra_buf_count = 1 : i32} {
  func.func @packed_outer_one_slot(%input: tensor<4x128xi1>, %condition: i1) {
    %bit_zero = arith.constant 0 : index
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %end = arith.constant 8 : i32
    scope.scope : () -> () {
      scf.for %i = %zero to %end step %one : i32 {
        %storage = memref.alloc() {alignment = 32 : i64, packed_bool_storage, ssbuffer.block_id = 1 : i32} : memref<128xi8, #hivm.address_space<ub>>
        %bits = memref.view %storage[%bit_zero][] : memref<128xi8, #hivm.address_space<ub>> to memref<4x256xi1, #hivm.address_space<ub>>
        %logical = memref.subview %bits[0, 0] [4, 128] [1, 1] : memref<4x256xi1, #hivm.address_space<ub>> to memref<4x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
        %m = bufferization.to_tensor %logical restrict writable {packed_bool_storage, ssbuffer.block_id = 1 : i32} : memref<4x128xi1, strided<[256, 1]>, #hivm.address_space<ub>> to tensor<4x128xi1>
        %carry = scf.if %condition -> tensor<4x128xi1> {
          scf.yield %input : tensor<4x128xi1>
        } else {
          scf.yield %m : tensor<4x128xi1>
        } {ssbuffer.block_id = 2 : i32}
      } {ssbuffer.main_loop = 1 : i64, ssbuffer.explicit_main_loop, ssbuffer.outer_event_control_count = 0 : i32}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    return
  }
}
