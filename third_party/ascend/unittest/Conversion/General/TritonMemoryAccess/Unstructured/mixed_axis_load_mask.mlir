// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=ACCESS
// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s --check-prefix=LOWER
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --bubble-up-operation --triton-to-linalg=compile-on-910-95=true --verify-each | FileCheck %s --check-prefix=TEMPLATE
// RUN: sed 's/dense<16>/dense<1>/' %s | triton-opt --triton-memory-access --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s --check-prefix=LOWER
// RUN: sed 's/dense<16>/dense<1>/' %s | triton-opt '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --bubble-up-operation --triton-to-linalg=compile-on-910-95=true --verify-each | FileCheck %s --check-prefix=TEMPLATE
// RUN: sed 's/%mask, %other/%mask/' %s | triton-opt --triton-memory-access --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s --check-prefix=LOWER
// RUN: sed 's/cmpi slt, %x/cmpi eq, %x/' %s | triton-opt --triton-memory-access --verify-each | FileCheck %s --check-prefix=EQ
// RUN: sed 's/cmpi slt, %x/cmpi sge, %x/' %s | triton-opt --triton-memory-access --verify-each | FileCheck %s --check-prefix=SGE
// RUN: sed 's/\(%value = tt.load [^,]*, \)%mask, %other/\1%xmb, %other/' %s | triton-opt --triton-memory-access --verify-each | FileCheck %s --check-prefix=ROWONLY
// RUN: sed 's/%mask, %other/%mask/' %s | triton-opt --triton-memory-access --verify-each | FileCheck %s --check-prefix=NOOTHER
// RUN: sed 's/%rowsb = tt.splat %rows : i32 -> tensor<3xi32>/%rowsb = arith.constant dense<0> : tensor<3xi32>/' %s | triton-opt --triton-memory-access --verify-each | FileCheck %s --check-prefix=EMPTY

// The row addresses are nonstructured, but columns have a fixed stride. Both
// mask bounds must guard memory access, even when the result is selected later.
// Runtime lower/upper bounds also cover nonzero starts and empty intersections.
// Initialize inactive lanes with the supplied padding before writing active lanes.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // ACCESS-LABEL: tt.func public @mixed_axis_load_mask(
  // ACCESS: %[[CONST:.*]] = arith.constant -7.000000e+00 : f32
  // ACCESS: arith.index_cast %arg2 : i32 to index
  // ACCESS: arith.index_cast %arg3 : i32 to index
  // ACCESS: arith.index_cast %arg4 : i32 to index
  // ACCESS: linalg.fill ins(%[[CONST]] : f32) outs(%[[BUF:[^ ]+]] : memref<3x32xf32>)
  // ACCESS: scf.for %[[I:[^ ]+]] = {{.*}} to %[[ROWS:[^ ]+]] step
  // ACCESS: %[[END:.*]] = arith.addi %[[START:[^, ]+]], %[[COUNT:[^ ]+]] : index
  // ACCESS: scf.for %[[J:[^ ]+]] = %[[START]] to %[[END]] step
  // ACCESS-NOT: scf.if
  // ACCESS: %[[L:.*]] = memref.load
  // ACCESS: memref.store %[[L]], %[[BUF]][%[[I]], %[[J]]]
  // ACCESS: %[[RESULT:.*]] = bufferization.to_tensor %[[BUF]]
  // ACCESS: bufferization.materialize_in_destination %[[RESULT]]
  // EQ-LABEL: tt.func public @mixed_axis_load_mask(
  // EQ: %[[EQ:.*]] = arith.cmpi eq, {{.*}} : tensor<3xi32>
  // EQ-NOT: tt.expand_dims %[[EQ]]
  // EQ: scf.for %[[I:[^ ]+]] =
  // EQ: scf.for %[[J:[^ ]+]] =
  // EQ: %[[P:.*]] = tensor.extract %[[EQ]][%[[I]]] : tensor<3xi1>
  // EQ: scf.if %[[P]] -> (f32)
  // EQ: %[[L:.*]] = memref.load
  // EQ: scf.yield %[[L]] : f32
  // EQ: } else {
  // EQ: scf.yield
  // EQ: tt.return
  // SGE-LABEL: tt.func public @mixed_axis_load_mask(
  // SGE: %[[ROWCLAMP:.*]] = arith.minsi {{.*}} : index
  // SGE: %[[ROWSTART:.*]] = arith.maxsi %[[ROWCLAMP]], {{.*}} : index
  // SGE: scf.for {{.*}} = %[[ROWSTART]] to {{.*}} step
  // SGE: scf.for
  // SGE-NOT: scf.if
  // SGE: memref.load
  // SGE: tt.return
  // ROWONLY-LABEL: tt.func public @mixed_axis_load_mask(
  // ROWONLY: %[[END:.*]] = arith.minsi {{.*}} : index
  // ROWONLY: scf.for %[[I:[^ ]+]] = {{.*}} to %[[END]] step
  // ROWONLY: scf.for %[[J:[^ ]+]] =
  // ROWONLY-NOT: scf.if
  // ROWONLY: memref.load
  // ROWONLY: tt.return
  // LOWER-LABEL: func.func @mixed_axis_load_mask(
  // LOWER: scf.for
  // LOWER-NOT: linalg.fill
  // LOWER: {{(memref.load|memref.copy)}}
  // LOWER: return
  // TEMPLATE-LABEL: func.func @mixed_axis_load_mask(
  // TEMPLATE: call @triton_indirect_load{{[^(]*}}({{.*}}) {{.*}}tensor<3x32xi64>, tensor<3x32xi1>, tensor<3x32xf32>) -> tensor<3x32xf32>
  // TEMPLATE: return
  tt.func public @mixed_axis_load_mask(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>, %rows: i32, %lower: i32, %upper: i32) {
    %x = tt.make_range {start = 0 : i32, end = 3 : i32} : tensor<3xi32>
    %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %two = arith.constant dense<2> : tensor<3xi32>
    %stride = arith.constant dense<16> : tensor<32xi32>
    %row = arith.remsi %x, %two : tensor<3xi32>
    %col = arith.muli %r, %stride : tensor<32xi32>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<3xi32> -> tensor<3x1xi32>
    %col2d = tt.expand_dims %col {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %rowb = tt.broadcast %row2d : tensor<3x1xi32> -> tensor<3x32xi32>
    %colb = tt.broadcast %col2d : tensor<1x32xi32> -> tensor<3x32xi32>
    %offset = arith.addi %rowb, %colb : tensor<3x32xi32>
    %base = tt.splat %input : !tt.ptr<f32> -> tensor<3x32x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %offset : tensor<3x32x!tt.ptr<f32>>, tensor<3x32xi32>
    %rowsb = tt.splat %rows : i32 -> tensor<3xi32>
    %xm = arith.cmpi slt, %x, %rowsb : tensor<3xi32>
    %lo = tt.splat %lower : i32 -> tensor<32xi32>
    %hi = tt.splat %upper : i32 -> tensor<32xi32>
    %rmlo = arith.cmpi sge, %r, %lo : tensor<32xi32>
    %rmhi = arith.cmpi slt, %r, %hi : tensor<32xi32>
    %rm = arith.andi %rmlo, %rmhi : tensor<32xi1>
    %xm2d = tt.expand_dims %xm {axis = 1 : i32} : tensor<3xi1> -> tensor<3x1xi1>
    %rm2d = tt.expand_dims %rm {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
    %xmb = tt.broadcast %xm2d : tensor<3x1xi1> -> tensor<3x32xi1>
    %rmb = tt.broadcast %rm2d : tensor<1x32xi1> -> tensor<3x32xi1>
    %mask = arith.andi %xmb, %rmb : tensor<3x32xi1>
    %other = arith.constant dense<-7.0> : tensor<3x32xf32>
    %value = tt.load %ptr, %mask, %other : tensor<3x32x!tt.ptr<f32>>
    %outstride = arith.constant dense<32> : tensor<3xi32>
    %outrow = arith.muli %x, %outstride : tensor<3xi32>
    %outrow2d = tt.expand_dims %outrow {axis = 1 : i32} : tensor<3xi32> -> tensor<3x1xi32>
    %r2d = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %outrowb = tt.broadcast %outrow2d : tensor<3x1xi32> -> tensor<3x32xi32>
    %rb = tt.broadcast %r2d : tensor<1x32xi32> -> tensor<3x32xi32>
    %outoffset = arith.addi %outrowb, %rb : tensor<3x32xi32>
    %outbase = tt.splat %output : !tt.ptr<f32> -> tensor<3x32x!tt.ptr<f32>>
    %outptr = tt.addptr %outbase, %outoffset : tensor<3x32x!tt.ptr<f32>>, tensor<3x32xi32>
    tt.store %outptr, %value : tensor<3x32x!tt.ptr<f32>>
    tt.return
  }

  // The row bound limits reads, including when a whole row is inactive. Arbitrary
  // tensor padding preserves the original other values outside that loop.
  // ACCESS-LABEL: tt.func public @bounded_row_load_mask(
  // ACCESS: %[[END:.*]] = arith.minsi {{.*}} : index
  // ACCESS: bufferization.materialize_in_destination %arg2 in writable %[[BUF:[^ ]+]]
  // ACCESS: scf.for %[[I:[^ ]+]] = {{.*}} to %[[END]] step
  // ACCESS-NOT: scf.for
  // ACCESS-NOT: scf.if
  // ACCESS: tensor.extract {{.*}}[%[[I]], %c0]
  // ACCESS: %[[SRC:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [32], strides: [1]
  // ACCESS: %[[ROW:.*]] = memref.subview %[[BUF]][%[[I]], 0] [1, 32]
  // ACCESS: memref.copy %[[SRC]], %[[ROW]]
  // ACCESS: tt.return
  // EQ-LABEL: tt.func public @bounded_row_load_mask(
  // EQ: %[[EQ:.*]] = arith.cmpi eq, {{.*}} : tensor<3xi32>
  // EQ: bufferization.materialize_in_destination %arg2 in writable %[[BUF:[^ ]+]]
  // EQ: scf.for %[[I:[^ ]+]] =
  // EQ: %[[P:.*]] = tensor.extract %[[EQ]][%[[I]]] : tensor<3xi1>
  // EQ: scf.if %[[P]] {
  // EQ: %[[SRC:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [32], strides: [1]
  // EQ: %[[ROW:.*]] = memref.subview %[[BUF]][%[[I]], 0] [1, 32]
  // EQ: memref.copy %[[SRC]], %[[ROW]]
  // EQ: tt.return
  // SGE-LABEL: tt.func public @bounded_row_load_mask(
  // SGE: %[[ROWSTART:.*]] = arith.minsi {{.*}} : index
  // SGE: scf.for {{.*}} = %[[ROWSTART]] to {{.*}} step
  // SGE-NOT: scf.if
  // SGE: memref.copy {{.*}} : memref<32xf32
  // SGE: tt.return
  // NOOTHER-LABEL: tt.func public @bounded_row_load_mask(
  // NOOTHER: %[[END:.*]] = arith.minsi {{.*}} : index
  // NOOTHER-NOT: bufferization.materialize_in_destination %arg2
  // NOOTHER: scf.for {{.*}} to %[[END]] step
  // NOOTHER-NOT: scf.if
  // NOOTHER: memref.copy {{.*}} : memref<32xf32
  // NOOTHER-NOT: tensor.extract %arg2
  // NOOTHER: tt.return
  // EMPTY-LABEL: tt.func public @bounded_row_load_mask(
  // EMPTY-SAME: %[[OTHER:[^ :]+]]: tensor<3x32xf32>
  // EMPTY-NOT: memref.load
  // EMPTY-NOT: memref.copy
  // EMPTY-NOT: call @triton_indirect_load
  // EMPTY: {{(tt.return|bufferization.materialize_in_destination)}} %[[OTHER]]
  // EMPTY-NOT: memref.load
  // EMPTY-NOT: memref.copy
  // EMPTY-NOT: call @triton_indirect_load
  // LOWER-LABEL: func.func @bounded_row_load_mask(
  // LOWER: scf.for
  // LOWER-NOT: linalg.fill
  // LOWER: {{(memref.load|memref.copy)}}
  // LOWER: return
  // TEMPLATE-LABEL: func.func @bounded_row_load_mask(
  // TEMPLATE: call @triton_indirect_load{{[^(]*}}({{.*}}) {{.*}}tensor<3x32xi64>, tensor<3x32xi1>, tensor<3x32xf32>) -> tensor<3x32xf32>
  // TEMPLATE: return
  tt.func public @bounded_row_load_mask(%input: !tt.ptr<f32>, %rows: i32, %other: tensor<3x32xf32>) -> tensor<3x32xf32> {
    %x = tt.make_range {start = 0 : i32, end = 3 : i32} : tensor<3xi32>
    %c = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %two = arith.constant dense<2> : tensor<3xi32>
    %row = arith.remsi %x, %two : tensor<3xi32>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<3xi32> -> tensor<3x1xi32>
    %col2d = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %rowb = tt.broadcast %row2d : tensor<3x1xi32> -> tensor<3x32xi32>
    %colb = tt.broadcast %col2d : tensor<1x32xi32> -> tensor<3x32xi32>
    %offset = arith.addi %rowb, %colb : tensor<3x32xi32>
    %base = tt.splat %input : !tt.ptr<f32> -> tensor<3x32x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %offset : tensor<3x32x!tt.ptr<f32>>, tensor<3x32xi32>
    %rowsb = tt.splat %rows : i32 -> tensor<3xi32>
    %xm = arith.cmpi slt, %x, %rowsb : tensor<3xi32>
    %xm2d = tt.expand_dims %xm {axis = 1 : i32} : tensor<3xi1> -> tensor<3x1xi1>
    %mask = tt.broadcast %xm2d : tensor<3x1xi1> -> tensor<3x32xi1>
    %result = tt.load %ptr, %mask, %other : tensor<3x32x!tt.ptr<f32>>
    tt.return %result : tensor<3x32xf32>
  }

  // A uniform enable predicate participates in the rectangular extents.
  // When false it makes the intersection empty. Preserve tensor padding
  // after the copy, including lanes in the final transfer unit.
  // ACCESS-LABEL: tt.func public @bounded_row_load_with_gate(
  // ACCESS: %[[MASK:.*]] = arith.andi {{.*}} : tensor<3x32xi1>
  // ACCESS: %[[ON:.*]] = arith.index_castui %arg2 : i1 to index
  // ACCESS: %[[GATED_ROWS:.*]] = arith.muli %[[ON]], {{.*}} : index
  // ACCESS: %[[GATED_COLS:.*]] = arith.muli %[[ON]], {{.*}} : index
  // ACCESS: arith.minsi {{.*}}%[[GATED_ROWS]]{{.*}} : index
  // ACCESS: arith.minsi {{.*}}%[[GATED_COLS]]{{.*}} : index
  // ACCESS: %[[BUF:.*]] = memref.alloc() : memref<3x32xf32>
  // ACCESS-NOT: bufferization.materialize_in_destination %arg3
  // ACCESS: scf.for %[[I:[^ ]+]] =
  // ACCESS: %[[ACTIVE:.*]] = arith.cmpi sgt, %[[SIZE:.*]], %c0 : index
  // ACCESS: scf.if %[[ACTIVE]]
  // ACCESS: %[[SRC:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [%[[SIZE]]], strides: [1]
  // ACCESS: %[[ROW:.*]] = memref.subview %[[BUF]][%[[I]], 0] [1, %[[SIZE]]]
  // ACCESS: memref.copy %[[SRC]], %[[ROW]]
  // ACCESS: %[[LOADED:.*]] = bufferization.to_tensor %[[BUF]]
  // ACCESS: %[[RESULT:.*]] = arith.select %[[MASK]], %[[LOADED]], %arg3
  // ACCESS: tt.return %[[RESULT]]
  // EMPTY-LABEL: tt.func public @bounded_row_load_with_gate(
  tt.func public @bounded_row_load_with_gate(%input: !tt.ptr<f32>, %rows: i32, %enabled: i1, %other: tensor<3x32xf32>) -> tensor<3x32xf32> {
    %x = tt.make_range {start = 0 : i32, end = 3 : i32} : tensor<3xi32>
    %c = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %two = arith.constant dense<2> : tensor<3xi32>
    %row = arith.remsi %x, %two : tensor<3xi32>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<3xi32> -> tensor<3x1xi32>
    %col2d = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %rowb = tt.broadcast %row2d : tensor<3x1xi32> -> tensor<3x32xi32>
    %colb = tt.broadcast %col2d : tensor<1x32xi32> -> tensor<3x32xi32>
    %offset = arith.addi %rowb, %colb : tensor<3x32xi32>
    %base = tt.splat %input : !tt.ptr<f32> -> tensor<3x32x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %offset : tensor<3x32x!tt.ptr<f32>>, tensor<3x32xi32>
    %rowsb = tt.splat %rows : i32 -> tensor<3xi32>
    %xm = arith.cmpi slt, %x, %rowsb : tensor<3xi32>
    %xm2d = tt.expand_dims %xm {axis = 1 : i32} : tensor<3xi1> -> tensor<3x1xi1>
    %rowmask = tt.broadcast %xm2d : tensor<3x1xi1> -> tensor<3x32xi1>
    %gate = tt.splat %enabled : i1 -> tensor<3x32xi1>
    %mask = arith.andi %rowmask, %gate : tensor<3x32xi1>
    %result = tt.load %ptr, %mask, %other : tensor<3x32x!tt.ptr<f32>>
    tt.return %result : tensor<3x32xf32>
  }

  // A dynamic lower bound becomes the loop start; it must not be discarded.
  // The interval length is clamped so disjoint bounds execute no loads.
  // ACCESS-LABEL: tt.func public @row_interval_load_mask(
  // ACCESS: arith.index_cast %arg2 : i32 to index
  // ACCESS: bufferization.materialize_in_destination %arg3 in writable %[[BUF:[^ ]+]]
  // ACCESS: %[[END:.*]] = arith.addi %[[START:[^, ]+]], %[[COUNT:[^ ]+]] : index
  // ACCESS: scf.for %[[I:[^ ]+]] = %[[START]] to %[[END]] step
  // ACCESS-NOT: scf.for
  // ACCESS-NOT: scf.if
  // ACCESS: tensor.extract {{.*}}[%[[I]], %c0]
  // ACCESS: %[[SRC:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [32], strides: [1]
  // ACCESS: %[[ROW:.*]] = memref.subview %[[BUF]][%[[I]], 0] [1, 32]
  // ACCESS: memref.copy %[[SRC]], %[[ROW]]
  // ACCESS: tt.return
  tt.func public @row_interval_load_mask(%input: !tt.ptr<f32>, %rows: i32, %lower: i32, %other: tensor<3x32xf32>) -> tensor<3x32xf32> {
    %x = tt.make_range {start = 0 : i32, end = 3 : i32} : tensor<3xi32>
    %c = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %two = arith.constant dense<2> : tensor<3xi32>
    %row = arith.remsi %x, %two : tensor<3xi32>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<3xi32> -> tensor<3x1xi32>
    %col2d = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %rowb = tt.broadcast %row2d : tensor<3x1xi32> -> tensor<3x32xi32>
    %colb = tt.broadcast %col2d : tensor<1x32xi32> -> tensor<3x32xi32>
    %offset = arith.addi %rowb, %colb : tensor<3x32xi32>
    %base = tt.splat %input : !tt.ptr<f32> -> tensor<3x32x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %offset : tensor<3x32x!tt.ptr<f32>>, tensor<3x32xi32>
    %rowsb = tt.splat %rows : i32 -> tensor<3xi32>
    %xm = arith.cmpi slt, %x, %rowsb : tensor<3xi32>
    %xm2d = tt.expand_dims %xm {axis = 1 : i32} : tensor<3xi1> -> tensor<3x1xi1>
    %lo = tt.splat %lower : i32 -> tensor<3xi32>
    %lower_mask = arith.cmpi sge, %x, %lo : tensor<3xi32>
    %lower2d = tt.expand_dims %lower_mask {axis = 1 : i32} : tensor<3xi1> -> tensor<3x1xi1>
    %rowmask = tt.broadcast %xm2d : tensor<3x1xi1> -> tensor<3x32xi1>
    %lowerb = tt.broadcast %lower2d : tensor<3x1xi1> -> tensor<3x32xi1>
    %mask = arith.andi %rowmask, %lowerb : tensor<3x32xi1>
    %result = tt.load %ptr, %mask, %other : tensor<3x32x!tt.ptr<f32>>
    tt.return %result : tensor<3x32xf32>
  }
}
