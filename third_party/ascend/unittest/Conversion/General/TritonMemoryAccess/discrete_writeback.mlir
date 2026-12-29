// RUN: triton-opt %s --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each --split-input-file | FileCheck %s --implicit-check-not=tt.load --implicit-check-not=hivm.parallel_loop

// A zero-trip loop returns the input unchanged. One iteration keeps row 1.
// CHECK-LABEL: tt.func public @preserve_initial(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @preserve_initial(%src: !tt.ptr<f32>, %initial: tensor<2x8xf32>, %run: i1) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = arith.select %run, %c1, %c0 : index
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result = scf.for %iv = %c0 to %rows step %c1 iter_args(%tile = %initial) -> tensor<2x8xf32> {
    %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
    %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
    scf.yield %next : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// Using the destination at the load site would use %row before its definition.
// CHECK-LABEL: tt.func public @late_slice_index(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @late_slice_index(%src: !tt.ptr<f32>, %rows: index) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %initial = tensor.empty() : tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result = scf.for %iv = %c0 to %rows step %c1 iter_args(%tile = %initial) -> tensor<2x8xf32> {
    %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
    %row = arith.subi %c1, %iv : index
    %next = tensor.insert_slice %value into %tile[%row, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
    scf.yield %next : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// The second iteration must see the row inserted in the first.
// CHECK-LABEL: tt.func public @read_previous_tile(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @read_previous_tile(%src: !tt.ptr<f32>, %audit: !tt.ptr<f32>) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result = scf.for %iv = %c0 to %c2 step %c1 iter_args(%tile = %initial) -> tensor<2x8xf32> {
    %previous = tensor.extract %tile[%c0, %c0] : tensor<2x8xf32>
    tt.store %audit, %previous : !tt.ptr<f32>
    %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
    %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
    scf.yield %next : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// With %accept false, the result must equal %rejected. All relevant SSA values have one use.
// CHECK-LABEL: tt.func public @conditional_commit(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @conditional_commit(%src: !tt.ptr<f32>, %accept: i1, %rejected: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result = scf.for %iv = %c0 to %c2 step %c1 iter_args(%tile = %initial) -> tensor<2x8xf32> {
    %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
    %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
    %chosen = arith.select %accept, %next, %rejected : tensor<2x8xf32>
    scf.yield %chosen : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// Only the inner loop yields directly. For %innerRows = 1 and %accept false return %rejected.
// CHECK-LABEL: tt.func public @nested_commit(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @nested_commit(%src: !tt.ptr<f32>, %innerRows: index, %accept: i1, %rejected: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result = scf.for %iv = %c0 to %c2 step %c1 iter_args(%carry = %initial) -> tensor<2x8xf32> {
    %inner = scf.for %j = %c0 to %innerRows step %c1 iter_args(%tile = %carry) -> tensor<2x8xf32> {
      %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
      %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
      scf.yield %next : tensor<2x8xf32>
    } {ExtractedLoadOrStore}
    %chosen = arith.select %accept, %inner, %rejected : tensor<2x8xf32>
    scf.yield %chosen : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// The copy must precede the store. Initial src[0] = 9, %replacement = 4 gives first column [9,4]. No parallel hint.
// CHECK-LABEL: tt.func public @read_then_mutate(
// CHECK: %[[FULL:.*]] = memref.alloc() : memref<2x8xf32>
// CHECK: linalg.fill {{.*}} outs(%[[FULL]]
// CHECK: scf.for
// CHECK: memref.subview %[[FULL]]
// CHECK: memref.copy
// CHECK-NOT: tensor.insert_slice
// CHECK: bufferization.to_tensor %[[FULL]]
// CHECK: tt.return
tt.func public @read_then_mutate(%src: !tt.ptr<f32>, %replacement: f32) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result = scf.for %iv = %c0 to %c2 step %c1 iter_args(%tile = %initial) -> tensor<2x8xf32> {
    %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
    tt.store %src, %replacement : !tt.ptr<f32>
    %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
    scf.yield %next : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// At %cols = 3 both rows must use %fallback[0,3:8] in the tail.
// CHECK-LABEL: tt.func public @masked_tensor_other(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @masked_tensor_other(%src: !tt.ptr<f32>, %cols: i32, %fallback: tensor<1x8xf32>) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result = scf.for %iv = %c0 to %c2 step %c1 iter_args(%tile = %initial) -> tensor<2x8xf32> {
    %limit = tt.splat %cols : i32 -> tensor<1x8xi32>
    %mask = arith.cmpi slt, %col, %limit : tensor<1x8xi32>
    %value = tt.load %ptr, %mask, %fallback {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
    %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
    scf.yield %next : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// A legal rank-reducing insertion uses a rank-one load. A rank-two memref.copy target would be invalid.
// CHECK-LABEL: tt.func public @rank_reducing_insert(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @rank_reducing_insert(%src: !tt.ptr<f32>) -> tensor<2x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %result = scf.for %iv = %c0 to %c2 step %c1 iter_args(%tile = %initial) -> tensor<2x8xf32> {
    %value = tt.load %ptr {DiscreteMemAccess} : tensor<8x!tt.ptr<f32>>
    %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<8xf32> into tensor<2x8xf32>
    scf.yield %next : tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<2x8xf32>
}

// -----

// Positive control. The step skips rows 1 and 3. Both retain +0. The value in rows 0 and 2 is src[0:8].
// CHECK-LABEL: tt.func public @step_two(
// CHECK: %[[FULL:.*]] = memref.alloc() : memref<4x8xf32>
// CHECK: linalg.fill {{.*}} outs(%[[FULL]]
// CHECK: scf.for
// CHECK: memref.subview %[[FULL]]
// CHECK: memref.copy
// CHECK-NOT: tensor.insert_slice
// CHECK: bufferization.to_tensor %[[FULL]]
// CHECK: tt.return
tt.func public @step_two(%src: !tt.ptr<f32>) -> tensor<4x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x8xf32>) -> tensor<4x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %c4 = arith.constant 4 : index
  %result = scf.for %iv = %c0 to %c4 step %c2 iter_args(%tile = %initial) -> tensor<4x8xf32> {
    %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
    %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<4x8xf32>
    scf.yield %next : tensor<4x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result : tensor<4x8xf32>
}

// -----

// The outer result 0 is an integer. It must not be cast to a tensor. Return %start + 2 and the accumulated tile.
// CHECK-LABEL: tt.func public @nested_extra_slot(
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: tensor.insert_slice
// CHECK: tt.return
tt.func public @nested_extra_slot(%src: !tt.ptr<f32>, %innerRows: index, %start: i32) -> (i32, tensor<2x8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %initial = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %col : tensor<1x8x!tt.ptr<f32>>, tensor<1x8xi32>
  %result:2 = scf.for %iv = %c0 to %c2 step %c1 iter_args(%counter = %start, %carry = %initial) -> (i32, tensor<2x8xf32>) {
    %inner = scf.for %j = %c0 to %innerRows step %c1 iter_args(%tile = %carry) -> tensor<2x8xf32> {
      %value = tt.load %ptr {DiscreteMemAccess} : tensor<1x8x!tt.ptr<f32>>
      %next = tensor.insert_slice %value into %tile[%iv, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<2x8xf32>
      scf.yield %next : tensor<2x8xf32>
    } {ExtractedLoadOrStore}
    %one = arith.constant 1 : i32
    %updated = arith.addi %counter, %one : i32
    scf.yield %updated, %inner : i32, tensor<2x8xf32>
  } {ExtractedLoadOrStore}
  tt.return %result#0, %result#1 : i32, tensor<2x8xf32>
}

// -----

// A later pointer query must sample the final writeback, including the fill
// for zero trips. Reading the old iter_arg would always load base[0].
// CHECK-LABEL: tt.func public @writeback_as_offset(
// CHECK: linalg.fill
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: %[[T:.*]] = bufferization.to_tensor
// CHECK: tensor.extract %[[T]][
// CHECK: memref.reinterpret_cast
// CHECK: tt.return
tt.func public @writeback_as_offset(%src: !tt.ptr<i32>, %base: !tt.ptr<f32>, %n: index) -> tensor<1xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<1xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<1xi32>) -> tensor<1xi32>
  %p = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %offset = scf.for %iv = %c0 to %n step %c1 iter_args(%tile = %init) -> tensor<1xi32> {
    %v = tt.load %p {DiscreteMemAccess} : tensor<1x!tt.ptr<i32>>
    %next = tensor.insert_slice %v into %tile[0] [1] [1] : tensor<1xi32> into tensor<1xi32>
    scf.yield %next : tensor<1xi32>
  } {ExtractedLoadOrStore}
  %s = tt.splat %base : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
  %ptr = tt.addptr %s, %offset : tensor<1x!tt.ptr<f32>>, tensor<1xi32>
  %result = tt.load %ptr : tensor<1x!tt.ptr<f32>>
  tt.return %result : tensor<1xf32>
}
