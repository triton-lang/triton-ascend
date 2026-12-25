// RUN: triton-opt --triton-to-structured --verify-each --split-input-file %s | FileCheck %s --check-prefix=STRUCT
// RUN: triton-opt '--triton-to-structured=optimize-dynamic-offset=true' --verify-each --split-input-file %s | FileCheck %s --check-prefix=STRUCT
// RUN: triton-opt '--triton-to-structured=enable-mask-fallback-conversion=true' --verify-each --split-input-file %s | FileCheck %s --check-prefix=STRUCT
// RUN: triton-opt --triton-to-structured --triton-to-unstructure --triton-to-linalg --verify-each --split-input-file %s | FileCheck %s --check-prefix=LINALG-A3 --implicit-check-not="strided<[0"
// RUN: triton-opt '--triton-to-structured=compile-on-910-95=true' '--triton-to-unstructure=compile-on-910-95=true compile-mode=simd_simt_template' '--triton-to-linalg=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each --split-input-file %s | FileCheck %s --check-prefix=LINALG-950 --implicit-check-not="strided<[0"

// Zero-stride pointer reconstruction in TritonToStructured strips broadcast
// axes from the pointer type, whereas tt.store requires the value and pointer
// types to match. Zero-stride stores must therefore be left intact for
// downstream lowering rather than rewritten with a reduced-rank pointer.

// Case 1: Minimal #4046 repro — 1D splat pointer with broadcasted non-constant
// value (cannot be folded to a scalar constant).
module {
  tt.func public @copy_to_zero_stride(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) {
    %src_ptr = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %one = tt.load %src_ptr : tensor<1x!tt.ptr<i32>>
    %value = tt.broadcast %one : tensor<1xi32> -> tensor<8xi32>
    %dst_ptr = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    tt.store %dst_ptr, %value : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}

// STRUCT-LABEL: tt.func public @copy_to_zero_stride
// STRUCT: tt.store %{{.*}}, %{{.*}} : tensor<8x!tt.ptr<i32>>
// STRUCT: tt.return

// LINALG-A3-LABEL: func.func @copy_to_zero_stride
// LINALG-A3: scf.for
// LINALG-A3: bufferization.materialize_in_destination
// LINALG-A3: return

// LINALG-950-LABEL: func.func @copy_to_zero_stride
// LINALG-950: return

// -----

// Case 2: Masked 1D zero-stride store with a dynamic scalar base offset and
// non-uniform loaded values. Under enable-mask-fallback-conversion=true,
// deferring must also skip sync_block_lock emission and keep tt.store intact.
module {
  tt.func public @masked_zero_stride_addptr_store(
      %src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %off: i32, %n: i32) {
    %r = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %src_base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_base, %r : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %val = tt.load %src_ptr : tensor<8x!tt.ptr<i32>>
    %n_splat = tt.splat %n : i32 -> tensor<8xi32>
    %mask = arith.cmpi slt, %r, %n_splat : tensor<8xi32>
    %dst_base = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %off_splat = tt.splat %off : i32 -> tensor<8xi32>
    %dst_ptr = tt.addptr %dst_base, %off_splat : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %dst_ptr, %val, %mask : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}

// STRUCT-LABEL: tt.func public @masked_zero_stride_addptr_store
// STRUCT-NOT: hivm.hir.sync_block_lock
// STRUCT: tt.store %{{.*}}, %{{.*}}, %{{.*}} : tensor<8x!tt.ptr<i32>>
// STRUCT: tt.return

// LINALG-A3-LABEL: func.func @masked_zero_stride_addptr_store
// LINALG-A3: scf.for
// LINALG-A3: return

// LINALG-950-LABEL: func.func @masked_zero_stride_addptr_store
// LINALG-950: return

// -----

// Case 3: 3D store combining a zero-stride axis with two transposed non-zero
// axes. ImplicitPermute::StoreConverter (createNewAddPtr) must also refuse to
// drop the zero-stride axis so tt.store stays well-typed.
module {
  tt.func public @permuted_store_with_zero_stride(
      %src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %c4 = arith.constant dense<4> : tensor<2x4x8xi32>
    %r0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %r1 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %r0_2d = tt.expand_dims %r0 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %r0_3d = tt.expand_dims %r0_2d {axis = 2 : i32} : tensor<1x4xi32> -> tensor<1x4x1xi32>
    %r0_b = tt.broadcast %r0_3d : tensor<1x4x1xi32> -> tensor<2x4x8xi32>
    %r1_2d = tt.expand_dims %r1 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %r1_3d = tt.expand_dims %r1_2d {axis = 1 : i32} : tensor<1x8xi32> -> tensor<1x1x8xi32>
    %r1_b = tt.broadcast %r1_3d : tensor<1x1x8xi32> -> tensor<2x4x8xi32>
    %r1_scaled = arith.muli %r1_b, %c4 : tensor<2x4x8xi32>
    %offs = arith.addi %r0_b, %r1_scaled : tensor<2x4x8xi32>
    %src_base = tt.splat %src : !tt.ptr<f32> -> tensor<2x4x8x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src_base, %offs : tensor<2x4x8x!tt.ptr<f32>>, tensor<2x4x8xi32>
    %val = tt.load %src_ptr : tensor<2x4x8x!tt.ptr<f32>>
    %dst_base = tt.splat %dst : !tt.ptr<f32> -> tensor<2x4x8x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %offs : tensor<2x4x8x!tt.ptr<f32>>, tensor<2x4x8xi32>
    tt.store %dst_ptr, %val : tensor<2x4x8x!tt.ptr<f32>>
    tt.return
  }
}

// STRUCT-LABEL: tt.func public @permuted_store_with_zero_stride
// STRUCT: tt.store %{{.*}}, %{{.*}} : tensor<2x4x8x!tt.ptr<f32>>
// STRUCT: tt.return

// LINALG-A3-LABEL: func.func @permuted_store_with_zero_stride
// LINALG-A3: return

// LINALG-950-LABEL: func.func @permuted_store_with_zero_stride
// LINALG-950: return

// -----

// Case 4: Paired zero-stride load and store with a dynamic scalar offset.
// LoadConverter still collapses the zero-stride load to a scalar load + splat,
// while StoreConverter defers the zero-stride store to downstream lowering.
module {
  tt.func public @zero_stride_load_and_store_dynamic_offset(
      %src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %off: i32) {
    %off_splat = tt.splat %off : i32 -> tensor<8xi32>
    %src_base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_base, %off_splat : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %val = tt.load %src_ptr : tensor<8x!tt.ptr<i32>>
    %dst_base = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_base, %off_splat : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %dst_ptr, %val : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}

// STRUCT-LABEL: tt.func public @zero_stride_load_and_store_dynamic_offset
// STRUCT: tt.load %{{.*}} : !tt.ptr<i32>
// STRUCT: tt.splat %{{.*}} : i32 -> tensor<8xi32>
// STRUCT: tt.store %{{.*}}, %{{.*}} : tensor<8x!tt.ptr<i32>>
// STRUCT: tt.return

// LINALG-A3-LABEL: func.func @zero_stride_load_and_store_dynamic_offset
// LINALG-A3: scf.for
// LINALG-A3: return

// LINALG-950-LABEL: func.func @zero_stride_load_and_store_dynamic_offset
// LINALG-950: return
