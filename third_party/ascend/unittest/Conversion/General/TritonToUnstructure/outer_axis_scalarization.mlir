// RUN: triton-opt --triton-to-unstructure --split-input-file %s | FileCheck %s

// x6-like: axis0 is unstructured (table lookup), axes 1..3 are structured.
// continuousSize is 5*6*2 = 60 bytes, not a multiple of 32. Only the outer
// axis should be scalarized; the trailing structured segment stays a block.
module {
  tt.func public @x6_inner_structured(%tab: !tt.ptr<i32>, %src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) attributes {noinline = false} {
    %r4 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %tab_ptrs = tt.splat %tab : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %tab_p = tt.addptr %tab_ptrs, %r4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %idx = tt.load %tab_p : tensor<4x!tt.ptr<i32>>
    %idx4 = tt.expand_dims %idx {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %idx41 = tt.expand_dims %idx4 {axis = 2 : i32} : tensor<4x1xi32> -> tensor<4x1x1xi32>
    %idx411 = tt.expand_dims %idx41 {axis = 3 : i32} : tensor<4x1x1xi32> -> tensor<4x1x1x1xi32>
    %r1 = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32>
    %r1e = tt.expand_dims %r1 {axis = 0 : i32} : tensor<1xi32> -> tensor<1x1xi32>
    %r1e2 = tt.expand_dims %r1e {axis = 0 : i32} : tensor<1x1xi32> -> tensor<1x1x1xi32>
    %r1e3 = tt.expand_dims %r1e2 {axis = 0 : i32} : tensor<1x1x1xi32> -> tensor<1x1x1x1xi32>
    %r5 = tt.make_range {end = 5 : i32, start = 0 : i32} : tensor<5xi32>
    %r5e = tt.expand_dims %r5 {axis = 0 : i32} : tensor<5xi32> -> tensor<1x5xi32>
    %r5e2 = tt.expand_dims %r5e {axis = 0 : i32} : tensor<1x5xi32> -> tensor<1x1x5xi32>
    %r5e3 = tt.expand_dims %r5e2 {axis = 3 : i32} : tensor<1x1x5xi32> -> tensor<1x1x5x1xi32>
    %r6 = tt.make_range {end = 6 : i32, start = 0 : i32} : tensor<6xi32>
    %r6e = tt.expand_dims %r6 {axis = 0 : i32} : tensor<6xi32> -> tensor<1x6xi32>
    %r6e2 = tt.expand_dims %r6e {axis = 0 : i32} : tensor<1x6xi32> -> tensor<1x1x6xi32>
    %r6e3 = tt.expand_dims %r6e2 {axis = 0 : i32} : tensor<1x1x6xi32> -> tensor<1x1x1x6xi32>
    %c6_i32 = arith.constant 6 : i32
    %c6 = tt.splat %c6_i32 : i32 -> tensor<4x1x5x6xi32>
    %idx_b = tt.broadcast %idx411 : tensor<4x1x1x1xi32> -> tensor<4x1x5x6xi32>
    %r5_b = tt.broadcast %r5e3 : tensor<1x1x5x1xi32> -> tensor<4x1x5x6xi32>
    %r6_b = tt.broadcast %r6e3 : tensor<1x1x1x6xi32> -> tensor<4x1x5x6xi32>
    %off0 = arith.muli %idx_b, %c6 : tensor<4x1x5x6xi32>
    %off1 = arith.muli %r5_b, %c6 : tensor<4x1x5x6xi32>
    %off = arith.addi %off0, %off1 : tensor<4x1x5x6xi32>
    %off2 = arith.addi %off, %r6_b : tensor<4x1x5x6xi32>
    %src_ptrs = tt.splat %src : !tt.ptr<f16> -> tensor<4x1x5x6x!tt.ptr<f16>>
    %src_p = tt.addptr %src_ptrs, %off2 : tensor<4x1x5x6x!tt.ptr<f16>>, tensor<4x1x5x6xi32>
    %val = tt.load %src_p : tensor<4x1x5x6x!tt.ptr<f16>>
    %dst_ptrs = tt.splat %dst : !tt.ptr<f16> -> tensor<4x1x5x6x!tt.ptr<f16>>
    %dst_p = tt.addptr %dst_ptrs, %off2 : tensor<4x1x5x6x!tt.ptr<f16>>, tensor<4x1x5x6xi32>
    tt.store %dst_p, %val : tensor<4x1x5x6x!tt.ptr<f16>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @x6_inner_structured
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: tensor.extract_slice {{.*}} : tensor<4x1x5x6xi64> to tensor<1x1x5x6xi64>
// CHECK: tt.load {{.*}} : tensor<1x1x5x6x!tt.ptr<f16>>
// CHECK: scf.yield
// CHECK: scf.for
// CHECK: tt.store {{.*}} : tensor<1x1x5x6x!tt.ptr<f16>>

// -----

// krope/resize-like: innermost axis is unstructured, so the trailing
// structured segment is empty and all axes remain scalarized.
module {
  tt.func public @krope_inner_unstructured(%tab: !tt.ptr<i32>, %src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) attributes {noinline = false} {
    %r4 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %tab_ptrs = tt.splat %tab : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %tab_p = tt.addptr %tab_ptrs, %r4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %idx = tt.load %tab_p : tensor<4x!tt.ptr<i32>>
    %idx_e = tt.expand_dims %idx {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %r0 = tt.make_range {end = 32 : i32, start = 24 : i32} : tensor<8xi32>
    %r0_e = tt.expand_dims %r0 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %r0_b = tt.broadcast %r0_e : tensor<8x1xi32> -> tensor<8x4xi32>
    %idx_b = tt.broadcast %idx_e : tensor<1x4xi32> -> tensor<8x4xi32>
    %off = arith.addi %r0_b, %idx_b : tensor<8x4xi32>
    %src_ptrs = tt.splat %src : !tt.ptr<f32> -> tensor<8x4x!tt.ptr<f32>>
    %src_p = tt.addptr %src_ptrs, %off : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
    %val = tt.load %src_p : tensor<8x4x!tt.ptr<f32>>
    %dst_ptrs = tt.splat %dst : !tt.ptr<f32> -> tensor<8x4x!tt.ptr<f32>>
    %dst_p = tt.addptr %dst_ptrs, %off : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
    tt.store %dst_p, %val : tensor<8x4x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @krope_inner_unstructured
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract {{.*}} : tensor<8x4xi64>
// CHECK: tt.load {{.*}} {DiscreteMemAccess} : !tt.ptr<f32>

// -----

// [S,U,S]-like: only the inner trailing structured axis is kept.
module {
  tt.func public @sus_inner_structured(%tab: !tt.ptr<i32>, %src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) attributes {noinline = false} {
    %r5 = tt.make_range {end = 5 : i32, start = 0 : i32} : tensor<5xi32>
    %tab_ptrs = tt.splat %tab : !tt.ptr<i32> -> tensor<5x!tt.ptr<i32>>
    %tab_p = tt.addptr %tab_ptrs, %r5 : tensor<5x!tt.ptr<i32>>, tensor<5xi32>
    %idx = tt.load %tab_p : tensor<5x!tt.ptr<i32>>
    %idx_e = tt.expand_dims %idx {axis = 0 : i32} : tensor<5xi32> -> tensor<1x5xi32>
    %idx_e2 = tt.expand_dims %idx_e {axis = 2 : i32} : tensor<1x5xi32> -> tensor<1x5x1xi32>
    %r4 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %r4_e = tt.expand_dims %r4 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %r4_e2 = tt.expand_dims %r4_e {axis = 2 : i32} : tensor<4x1xi32> -> tensor<4x1x1xi32>
    %r6 = tt.make_range {end = 6 : i32, start = 0 : i32} : tensor<6xi32>
    %r6_e = tt.expand_dims %r6 {axis = 0 : i32} : tensor<6xi32> -> tensor<1x6xi32>
    %r6_e2 = tt.expand_dims %r6_e {axis = 0 : i32} : tensor<1x6xi32> -> tensor<1x1x6xi32>
    %c6_i32 = arith.constant 6 : i32
    %c6 = tt.splat %c6_i32 : i32 -> tensor<4x5x6xi32>
    %r4_b = tt.broadcast %r4_e2 : tensor<4x1x1xi32> -> tensor<4x5x6xi32>
    %idx_b = tt.broadcast %idx_e2 : tensor<1x5x1xi32> -> tensor<4x5x6xi32>
    %r6_b = tt.broadcast %r6_e2 : tensor<1x1x6xi32> -> tensor<4x5x6xi32>
    %off0 = arith.muli %r4_b, %c6 : tensor<4x5x6xi32>
    %off = arith.addi %off0, %idx_b : tensor<4x5x6xi32>
    %off2 = arith.addi %off, %r6_b : tensor<4x5x6xi32>
    %src_ptrs = tt.splat %src : !tt.ptr<f16> -> tensor<4x5x6x!tt.ptr<f16>>
    %src_p = tt.addptr %src_ptrs, %off2 : tensor<4x5x6x!tt.ptr<f16>>, tensor<4x5x6xi32>
    %val = tt.load %src_p : tensor<4x5x6x!tt.ptr<f16>>
    %dst_ptrs = tt.splat %dst : !tt.ptr<f16> -> tensor<4x5x6x!tt.ptr<f16>>
    %dst_p = tt.addptr %dst_ptrs, %off2 : tensor<4x5x6x!tt.ptr<f16>>, tensor<4x5x6xi32>
    tt.store %dst_p, %val : tensor<4x5x6x!tt.ptr<f16>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @sus_inner_structured
// CHECK: scf.for
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: tensor.extract_slice {{.*}} : tensor<4x5x6xi64> to tensor<1x1x6xi64>
// CHECK: tt.load {{.*}} : tensor<1x1x6x!tt.ptr<f16>>

// -----

// [U,1]-like: the only trailing structured axis has extent 1, so the access
// falls back to full scalarization instead of a one-element tensor access.
module {
  tt.func public @outer_unstructured_unit_inner(%tab: !tt.ptr<i32>, %src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) attributes {noinline = false} {
    %r4 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %tab_ptrs = tt.splat %tab : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %tab_p = tt.addptr %tab_ptrs, %r4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %idx = tt.load %tab_p : tensor<4x!tt.ptr<i32>>
    %idx_e = tt.expand_dims %idx {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %src_ptrs = tt.splat %src : !tt.ptr<i32> -> tensor<4x1x!tt.ptr<i32>>
    %src_p = tt.addptr %src_ptrs, %idx_e : tensor<4x1x!tt.ptr<i32>>, tensor<4x1xi32>
    %val = tt.load %src_p : tensor<4x1x!tt.ptr<i32>>
    %dst_ptrs = tt.splat %dst : !tt.ptr<i32> -> tensor<4x1x!tt.ptr<i32>>
    %dst_p = tt.addptr %dst_ptrs, %idx_e : tensor<4x1x!tt.ptr<i32>>, tensor<4x1xi32>
    tt.store %dst_p, %val : tensor<4x1x!tt.ptr<i32>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @outer_unstructured_unit_inner
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: tensor.extract {{.*}} : tensor<4x1xi64>
// CHECK: tt.load {{.*}} {DiscreteMemAccess} : !tt.ptr<i32>
// CHECK: scf.for
// CHECK: tt.store {{.*}} {DiscreteMemAccess} : !tt.ptr<i32>

// -----

// All axes structured: continuousSize is 24 bytes, but there is no outer
// unstructured boundary, so no axis is cleared.
module {
  tt.func public @all_structured(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) attributes {noinline = false} {
    %offs = tt.make_range {end = 12 : i32, start = 0 : i32} : tensor<12xi32>
    %src_ptrs = tt.splat %src : !tt.ptr<f16> -> tensor<12x!tt.ptr<f16>>
    %src_p = tt.addptr %src_ptrs, %offs : tensor<12x!tt.ptr<f16>>, tensor<12xi32>
    %val = tt.load %src_p : tensor<12x!tt.ptr<f16>>
    %dst_ptrs = tt.splat %dst : !tt.ptr<f16> -> tensor<12x!tt.ptr<f16>>
    %dst_p = tt.addptr %dst_ptrs, %offs : tensor<12x!tt.ptr<f16>>, tensor<12xi32>
    tt.store %dst_p, %val : tensor<12x!tt.ptr<f16>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @all_structured
// CHECK-NOT: scf.for
// CHECK: tt.load {{.*}} : tensor<12x!tt.ptr<f16>>
// CHECK-NOT: scf.for
// CHECK: tt.store {{.*}} : tensor<12x!tt.ptr<f16>>
