// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers %s -verify-each | FileCheck %s --check-prefix=CFO
// RUN: triton-opt --triton-control-flow-opt --triton-memory-access %s -verify-each | FileCheck %s --check-prefix=MEMORY --implicit-check-not=tt.load --implicit-check-not=PointerDescriptorRebuild --implicit-check-not=PointerDescriptorBoundary
// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers %s -verify-each | triton-opt --triton-optimize-memory-access --triton-canonicalize-memory-access -verify-each | triton-opt --triton-convert-memory-access -verify-each | FileCheck %s --check-prefix=MEMORY --implicit-check-not=tt.load --implicit-check-not=PointerDescriptorRebuild --implicit-check-not=PointerDescriptorBoundary
// RUN: triton-opt --triton-control-flow-opt --triton-memory-access --bubble-up-operation --triton-to-linalg %s -verify-each | FileCheck %s --check-prefix=LINALG

module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @tensor_pointer_descriptor_loop(
      %base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %upper: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %delta = arith.constant dense<1> : tensor<4xi32>
    %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %initial = tt.addptr %base_tensor, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %final = scf.for %iv = %c0 to %upper step %c1 iter_args(%ptr = %initial) -> (tensor<4x!tt.ptr<f32>>) {
      %next = tt.addptr %ptr, %delta : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %next : tensor<4x!tt.ptr<f32>>
    }
    %value = tt.load %final : tensor<4x!tt.ptr<f32>>
    %output_tensor = tt.splat %output : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %output_ptr = tt.addptr %output_tensor, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %output_ptr, %value : tensor<4x!tt.ptr<f32>>
    tt.return
  }

  // A decomposed pointer loop may also carry an ordinary integer offset tensor.
  // Recover its affine row/column layout from the carrier provenance instead
  // of lowering the corresponding load as an indirect gather.
  tt.func public @marked_affine_index_carrier(
      %input: !tt.ptr<f32>, %output: !tt.ptr<f32>, %row_stride: i32,
      %upper: index) {
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %rows = tt.expand_dims %range {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %stride = tt.splat %row_stride : i32 -> tensor<4x1xi32>
    %scaled_rows = arith.muli %rows, %stride : tensor<4x1xi32>
    %row_offsets = tt.broadcast %scaled_rows : tensor<4x1xi32> -> tensor<4x4xi32>
    %columns = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %column_offsets = tt.broadcast %columns : tensor<1x4xi32> -> tensor<4x4xi32>
    %initial_offsets = arith.addi %row_offsets, %column_offsets : tensor<4x4xi32>
    %input_base = tt.splat %input : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %output_base = tt.splat %output : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %initial_output = tt.addptr %output_base, %initial_offsets : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
    %advance = arith.constant dense<16> : tensor<4x4xi32>
    %result:2 = scf.for %iv = %c2 to %upper step %c3
        iter_args(%offsets = %initial_offsets, %output_ptrs = %initial_output)
        -> (tensor<4x4xi32>, tensor<4x4x!tt.ptr<f32>>) {
      %input_ptrs = tt.addptr %input_base, %offsets : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
      %value = tt.load %input_ptrs : tensor<4x4x!tt.ptr<f32>>
      tt.store %output_ptrs, %value : tensor<4x4x!tt.ptr<f32>>
      %next_offsets = arith.addi %offsets, %advance : tensor<4x4xi32>
      %next_output = tt.addptr %output_ptrs, %advance : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
      scf.yield %next_offsets, %next_output : tensor<4x4xi32>, tensor<4x4x!tt.ptr<f32>>
    }
    tt.return
  }
  // A pointer broadcast after opaque i64 row indexing must retain contiguous
  // i32 columns. Keep the invariant rows outside the loop and load each row
  // with a contiguous copy after advancing only a scalar uniform offset.
  tt.func public @mixed_pointer_broadcast_load(
      %base: !tt.ptr<f32>, %output: !tt.ptr<f32>,
      %row_source: !tt.ptr<i64>, %upper: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %delta = arith.constant dense<32> : tensor<2x32xi32>
    %row_lanes = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %row_base = tt.splat %row_source : !tt.ptr<i64> -> tensor<2x!tt.ptr<i64>>
    %row_ptr = tt.addptr %row_base, %row_lanes : tensor<2x!tt.ptr<i64>>, tensor<2xi32>
    %rows = tt.load %row_ptr : tensor<2x!tt.ptr<i64>>
    %row_offsets = tt.expand_dims %rows {axis = 1 : i32} : tensor<2xi64> -> tensor<2x1xi64>
    %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<2x1x!tt.ptr<f32>>
    %row_ptrs = tt.addptr %base_tensor, %row_offsets : tensor<2x1x!tt.ptr<f32>>, tensor<2x1xi64>
    %broadcast = tt.broadcast %row_ptrs : tensor<2x1x!tt.ptr<f32>> -> tensor<2x32x!tt.ptr<f32>>
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %columns = tt.expand_dims %range {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %column_offsets = tt.broadcast %columns : tensor<1x32xi32> -> tensor<2x32xi32>
    %initial = tt.addptr %broadcast, %column_offsets : tensor<2x32x!tt.ptr<f32>>, tensor<2x32xi32>
    %final = scf.for %iv = %c0 to %upper step %c1
        iter_args(%pointer = %initial) -> (tensor<2x32x!tt.ptr<f32>>) {
      %next = tt.addptr %pointer, %delta : tensor<2x32x!tt.ptr<f32>>, tensor<2x32xi32>
      scf.yield %next : tensor<2x32x!tt.ptr<f32>>
    }
    %loaded = tt.load %final : tensor<2x32x!tt.ptr<f32>>
    %out_row_range = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %out_rows = tt.expand_dims %out_row_range {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %out_stride = arith.constant dense<32> : tensor<2x1xi32>
    %out_scaled_rows = arith.muli %out_rows, %out_stride : tensor<2x1xi32>
    %out_row_offsets = tt.broadcast %out_scaled_rows : tensor<2x1xi32> -> tensor<2x32xi32>
    %out_offsets = arith.addi %out_row_offsets, %column_offsets : tensor<2x32xi32>
    %out_base = tt.splat %output : !tt.ptr<f32> -> tensor<2x32x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_base, %out_offsets : tensor<2x32x!tt.ptr<f32>>, tensor<2x32xi32>
    tt.store %out_ptrs, %loaded : tensor<2x32x!tt.ptr<f32>>
    tt.return
  }
}

// CFO-LABEL: tt.func public @tensor_pointer_descriptor_loop
// CFO:       scf.for
// CFO-SAME:  -> (index)
// CFO:       scf.yield {{.*}} : index
// CFO:       %[[ALL:.*]] = arith.addi {{.*}} : tensor<4xi64>
// CFO:       tt.addptr %{{.*}}, %[[ALL]]

// MEMORY-LABEL: tt.func public @tensor_pointer_descriptor_loop(
// MEMORY: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[OFF:[^ ]+]] = {{[^)]+}}) -> (index)
// MEMORY: %[[NEXT:.*]] = arith.addi %[[OFF]], %{{[^ ]+}} : index
// MEMORY: scf.yield %[[NEXT]] : index
// MEMORY: memref.reinterpret_cast %arg0 to offset: [%[[LOOP]]], sizes: [4], strides: [1]
// MEMORY: bufferization.materialize_in_destination
// MEMORY: tt.return

// LINALG-LABEL: func.func @tensor_pointer_descriptor_loop
// LINALG:       scf.for
// LINALG-SAME:  -> (index)
// LINALG-NOT:   tensor<4x!tt.ptr
// LINALG-NOT:   unrealized_conversion_cast

// CFO-LABEL: tt.func public @marked_affine_index_carrier
// CFO:       scf.for
// CFO-SAME:  -> (index, index, index, index)
// CFO:       arith.index_cast {{.*}} : index to i32
// CFO:       tt.splat {{.*}} : i32 -> tensor<4x4xi32>
// CFO:       scf.yield {{.*}} : index, index, index, index

// MEMORY-LABEL: tt.func public @marked_affine_index_carrier(
// MEMORY-DAG: %[[START:.*]] = arith.constant 2 : index
// MEMORY-DAG: %[[STEP:.*]] = arith.constant 3 : index
// MEMORY-DAG: %[[ADVI:.*]] = arith.constant 16 : index
// MEMORY: scf.for {{.*}} = %[[START]] to %arg3 step %[[STEP]] iter_args(%[[OUTPUT:[^ ]+]] = {{[^,]+}}, %[[INPUT:[^ ]+]] = {{[^)]+}}) -> (index, index)
// MEMORY: %[[NARROW:.*]] = arith.index_cast %[[INPUT]] : index to i32
// MEMORY: %[[S:.*]] = tt.splat %[[NARROW]] : i32 -> tensor<4x4xi32>
// MEMORY: %[[ROWS:.*]] = arith.addi %[[S]], {{.*}} : tensor<4x4xi32>
// MEMORY: %[[INDEX:.*]] = arith.addi %[[ROWS]], {{.*}} : tensor<4x4xi32>
// MEMORY: %[[W:.*]] = arith.extsi %[[INDEX]] : tensor<4x4xi32> to tensor<4x4xi64>
// MEMORY: scf.for %[[R:[^ ]+]] =
// MEMORY: tensor.extract %[[W]][%[[R]], %c0]
// MEMORY: %[[SRC:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [4], strides: [1]
// MEMORY: %[[IN:.*]] = memref.subview %[[TILE:.*]][%[[R]], 0] [1, 4]
// MEMORY: memref.copy %[[SRC]], %[[IN]]
// MEMORY: scf.for %[[SROW:[^ ]+]] =
// MEMORY: %[[DST:.*]] = memref.reinterpret_cast %arg1 {{.*}} sizes: [4], strides: [1]
// MEMORY: %[[OUT:.*]] = memref.subview %[[TILE]][%[[SROW]], 0] [1, 4]
// MEMORY: memref.copy %[[OUT]], %[[DST]]
// MEMORY-DAG: %[[NEXT_OUT:.*]] = arith.addi %[[OUTPUT]], %[[ADVI]] : index
// MEMORY-DAG: %[[NEXT_IN:.*]] = arith.addi %[[INPUT]], %[[ADVI]] : index
// MEMORY: scf.yield %[[NEXT_OUT]], %[[NEXT_IN]] : index, index
// MEMORY: tt.return

// LINALG-LABEL: func.func @marked_affine_index_carrier
// LINALG:       scf.for
// LINALG-NOT:   triton_indirect_load
// LINALG:       return

// CFO-LABEL: tt.func public @mixed_pointer_broadcast_load
// CFO:       tt.broadcast {{.*}} : tensor<2x1xi64> -> tensor<2x32xi64>
// CFO-NOT:   arith.subi
// CFO:       scf.for {{.*}} iter_args(%{{.*}} = %{{.*}}) -> (index)
// CFO:       scf.yield {{.*}} : index
// CFO:       arith.addi {{.*}} : tensor<2x32xi64>

// MEMORY-LABEL: tt.func public @mixed_pointer_broadcast_load(
// MEMORY-DAG: %[[STEP:.*]] = arith.constant 32 : index
// MEMORY: %[[RBUF:.*]] = memref.reinterpret_cast %arg2 to offset: [0], sizes: [2], strides: [1]
// MEMORY: memref.copy %[[RBUF]], %[[TMP:[^ ]+]]
// MEMORY: %[[ROWS:.*]] = bufferization.to_tensor %[[TMP]]
// MEMORY: %[[EXP:.*]] = tt.expand_dims %[[ROWS]]
// MEMORY: %[[BASES:.*]] = tt.broadcast %[[EXP]]
// MEMORY: %[[INITIAL:.*]] = arith.addi %[[BASES]], %{{.*}} : tensor<2x32xi64>
// MEMORY: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[OFF:[^ ]+]] = {{[^)]+}}) -> (index)
// MEMORY: %[[NEXT:.*]] = arith.addi %[[OFF]], %[[STEP]] : index
// MEMORY: scf.yield %[[NEXT]] : index
// MEMORY: %[[WIDE:.*]] = arith.index_cast %[[LOOP]] : index to i64
// MEMORY: %[[UNIFORM:.*]] = tt.splat %[[WIDE]]
// MEMORY: %[[ALL:.*]] = arith.addi %[[INITIAL]], %[[UNIFORM]] : tensor<2x32xi64>
// MEMORY: scf.for %[[ROW:[^ ]+]] =
// MEMORY: tensor.extract %[[ALL]][%[[ROW]], %{{[^]]+}}]
// MEMORY: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [{{.*}}], sizes: [32], strides: [1]
// MEMORY: memref.copy %[[SRC]],
// MEMORY: bufferization.materialize_in_destination
// MEMORY: tt.return

// LINALG-LABEL: func.func @mixed_pointer_broadcast_load
// LINALG:       scf.for {{.*}} iter_args(%{{.*}} = %{{.*}}) -> (index)
// LINALG-NOT:   triton_indirect_load
// LINALG-NOT:   memref.load
// LINALG:       memref.copy
// LINALG-NOT:   triton_indirect_load
// LINALG-NOT:   memref.load
// LINALG:       return
