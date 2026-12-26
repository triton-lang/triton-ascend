// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --triton-memory-access --triton-to-linalg --split-input-file %s -verify-each | FileCheck %s --check-prefix=E2E --implicit-check-not='!tt.ptr' --implicit-check-not=unrealized_conversion_cast --implicit-check-not=PointerDescriptorBoundary --implicit-check-not=PointerDescriptorRebuild --implicit-check-not=PointerDescriptorOffsetForm --implicit-check-not=PointerDescriptorStructuredAxes

module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @scope_block_ptr_load_store(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %c0_i32 = arith.constant 0 : i32
    %c3_i32 = arith.constant 3 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %pointer = scope.scope : () -> (!tt.ptr<tensor<16xf32>>) {
      %initial = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
      %next = tt.advance %initial, [%c3_i32] : !tt.ptr<tensor<16xf32>>
      scope.return %next : !tt.ptr<tensor<16xf32>>
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    %value = tt.load %pointer : !tt.ptr<tensor<16xf32>>
    %output_pointer = tt.make_tensor_ptr %output, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
    tt.store %output_pointer, %value : !tt.ptr<tensor<16xf32>>
    tt.return
  }
}

// E2E-LABEL: func.func @scope_block_ptr_load_store(
// E2E-DAG: %[[ONE:.*]] = arith.constant 1 : i64
// E2E-DAG: %[[START:.*]] = arith.constant 3 : index
// E2E: %[[RAW:.*]] = memref.extract_aligned_pointer_as_index %arg2
// E2E: %[[BASE:.*]] = arith.index_cast %[[RAW]] : index to i64
// E2E: %[[DESC:.*]]:3 = scope.scope : () -> (i64, i64, index)
// E2E: scope.return %[[BASE]], %[[ONE]], %[[START]] : i64, i64, index
// E2E: %[[CLAMP:.*]] = arith.maxsi %[[DESC]]#2,
// E2E: %[[LOCAL:.*]] = arith.minsi %[[CLAMP]],
// E2E: %[[SHIFT:.*]] = arith.subi %[[DESC]]#2, %[[LOCAL]] : index
// E2E: %[[I64:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// E2E: %[[MOVE:.*]] = arith.muli %[[I64]], %[[DESC]]#1 : i64
// E2E: %[[DISP:.*]] = arith.index_cast %[[MOVE]] : i64 to index
// E2E: %[[STRIDE:.*]] = arith.index_cast %[[DESC]]#1 : i64 to index
// E2E: %[[TILE:.*]] = arith.muli %[[LOCAL]], %[[STRIDE]] : index
// E2E: %[[OFF:.*]] = arith.addi %[[DISP]], %[[TILE]] : index
// E2E: %[[TMP:.*]] = memref.alloc() : memref<16xf32>
// E2E: scf.for %[[LANE:[^ ]+]] =
// E2E: %[[DELTA:.*]] = arith.muli %[[LANE]], %[[STRIDE]] : index
// E2E: %[[ELEMENT:.*]] = arith.addi %[[OFF]], %[[DELTA]] : index
// E2E: %[[WIDE:.*]] = arith.index_cast %[[ELEMENT]] : index to i64
// E2E: %[[FOUR:.*]] = arith.constant 4 : i64
// E2E: %[[BYTES:.*]] = arith.muli %[[WIDE]], %[[FOUR]] : i64
// E2E: %[[ADDRESS:.*]] = arith.addi %[[DESC]]#0, %[[BYTES]] : i64
// E2E: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]])
// E2E: %[[SRC:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [0], sizes: [1], strides: [1]
// E2E: %[[LOADED:.*]] = memref.load %[[SRC]]
// E2E: memref.store %[[LOADED]], %[[TMP]][%[[LANE]]]
// E2E: %[[DATA:.*]] = bufferization.to_tensor %[[TMP]]
// E2E: %[[DST:.*]] = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16], strides: [1]
// E2E: bufferization.materialize_in_destination %[[DATA]] in writable %[[DST]]
// E2E: return

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @scope_tensor_ptr_masked_load_store(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %pointer = scope.scope : () -> (tensor<4x!tt.ptr<f32>>) {
      %next = tt.addptr %base_tensor, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scope.return %next : tensor<4x!tt.ptr<f32>>
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    %mask = arith.constant dense<true> : tensor<4xi1>
    %other = arith.constant dense<0.000000e+00> : tensor<4xf32>
    %value = tt.load %pointer, %mask, %other : tensor<4x!tt.ptr<f32>>
    %output_tensor = tt.splat %output : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %output_pointer = tt.addptr %output_tensor, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %output_pointer, %value, %mask : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}

// E2E-LABEL: func.func @scope_tensor_ptr_masked_load_store(
// E2E: %[[ZERO:.*]] = arith.constant 0 : index
// E2E: %[[RAW:.*]] = memref.extract_aligned_pointer_as_index %arg2
// E2E: %[[BASE:.*]] = arith.index_cast %[[RAW]] : index to i64
// E2E: %[[RANGE:.*]] = linalg.generic
// E2E-SAME: tt.from_make_range, tt.make_range_offset = 0 : index, tt.make_range_size = 4 : index
// E2E: %[[LANE:.*]] = linalg.index 0 : index
// E2E: %[[ELEMENT:.*]] = arith.index_cast %[[LANE]] : index to i32
// E2E: linalg.yield %[[ELEMENT]] : i32
// E2E: %[[DESC:.*]]:3 = scope.scope : () -> (i64, tensor<4xi64>, index)
// E2E: %[[WIDE:.*]] = arith.extsi %[[RANGE]] : tensor<4xi32> to tensor<4xi64>
// E2E: scope.return %[[BASE]], %[[WIDE]], %[[ZERO]] : i64, tensor<4xi64>, index
// E2E: %[[DELTA:.*]] = arith.index_cast %[[DESC]]#2 : index to i64
// E2E: %[[SPLAT:.*]] = linalg.fill ins(%[[DELTA]] : i64)
// E2E: %[[OFFSETS:.*]] = arith.addi %[[DESC]]#1, %[[SPLAT]] : tensor<4xi64>
// E2E: %[[TMP:.*]] = memref.alloc() : memref<4xf32>
// E2E: scf.for %[[IV:.*]] = %[[ZERO]] to
// E2E: %[[ELEM:.*]] = tensor.extract %[[OFFSETS]][%[[IV]]] : tensor<4xi64>
// E2E: %[[INDEX:.*]] = arith.index_cast %[[ELEM]] : i64 to index
// E2E: %[[WIDE_INDEX:.*]] = arith.index_cast %[[INDEX]] : index to i64
// E2E: %[[BYTES:.*]] = arith.constant 4 : i64
// E2E: %[[DISP:.*]] = arith.muli %[[WIDE_INDEX]], %[[BYTES]] : i64
// E2E: %[[ADDR:.*]] = arith.addi %[[DESC]]#0, %[[DISP]] : i64
// E2E: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[ADDR]])
// E2E: %[[SRC:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [0], sizes: [1], strides: [1]
// E2E: %[[LOADED:.*]] = memref.load %[[SRC]][%[[ZERO]]]
// E2E: memref.store %[[LOADED]], %[[TMP]][%[[IV]]]
// E2E: } {ExtractedLoadOrStore}
// E2E: %[[DATA:.*]] = bufferization.to_tensor %[[TMP]]
// E2E: %[[DST:.*]] = memref.reinterpret_cast %arg3 to offset: [0], sizes: [4], strides: [1]
// E2E: bufferization.materialize_in_destination %[[DATA]] in writable %[[DST]]
// E2E: return
