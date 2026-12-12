// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=A2
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd' --verify-each | FileCheck %s --check-prefix=REGBASE
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefix=REGBASE

// Column predicates permit strided slices semantically, but A2 cannot safely
// lower these f16 column copies. Keep its accesses guarded and lane-wise.
// RegBase retains column copies in both compilation modes.
module {
  // A2-LABEL: tt.func public @column_load(
  // A2: scf.for %[[ROW:[^ ]+]] =
  // A2: scf.for %[[COL:[^ ]+]] =
  // A2: scf.if {{.*}} -> (f16) {
  // A2: %[[LOADED:.*]] = memref.load {{.*}} : memref<1xf16
  // A2: scf.yield %[[LOADED]] : f16
  // A2: } else {
  // A2: scf.yield {{.*}} : f16
  // A2: memref.store {{.*}}[%[[ROW]], %[[COL]]]
  // A2-NOT: memref.copy
  // A2: tt.return
  // REGBASE-LABEL: tt.func public @column_load(
  // REGBASE: scf.for
  // REGBASE-NOT: scf.for
  // REGBASE: scf.if
  // REGBASE: %[[GM:.*]] = memref.reinterpret_cast {{.*}} strides: [8]
  // REGBASE: %[[LOCAL:.*]] = memref.subview {{.*}} to memref<?xf16, strided<[8], offset: ?>>
  // REGBASE: memref.copy %[[GM]], %[[LOCAL]]
  // REGBASE: tt.return
  tt.func public @column_load(%input: !tt.ptr<f16>, %predicate: tensor<8xi1>, %rows: i32) -> tensor<8x8xf16> {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %stride = arith.constant dense<8> : tensor<8xi32>
    %row = arith.muli %r, %stride : tensor<8xi32>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %col2d = tt.expand_dims %r {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rowb = tt.broadcast %row2d : tensor<8x1xi32> -> tensor<8x8xi32>
    %colb = tt.broadcast %col2d : tensor<1x8xi32> -> tensor<8x8xi32>
    %offset = arith.addi %rowb, %colb : tensor<8x8xi32>
    %base = tt.splat %input : !tt.ptr<f16> -> tensor<8x8x!tt.ptr<f16>>
    %ptr = tt.addptr %base, %offset : tensor<8x8x!tt.ptr<f16>>, tensor<8x8xi32>
    %limit = tt.splat %rows : i32 -> tensor<8xi32>
    %inBounds = arith.cmpi slt, %r, %limit : tensor<8xi32>
    %bound2d = tt.expand_dims %inBounds {axis = 1 : i32} : tensor<8xi1> -> tensor<8x1xi1>
    %bounds = tt.broadcast %bound2d : tensor<8x1xi1> -> tensor<8x8xi1>
    %pred2d = tt.expand_dims %predicate {axis = 0 : i32} : tensor<8xi1> -> tensor<1x8xi1>
    %residual = tt.broadcast %pred2d : tensor<1x8xi1> -> tensor<8x8xi1>
    %mask = arith.andi %bounds, %residual : tensor<8x8xi1>
    %other = arith.constant dense<0.0> : tensor<8x8xf16>
    %value = tt.load %ptr, %mask, %other : tensor<8x8x!tt.ptr<f16>>
    tt.return %value : tensor<8x8xf16>
  }

  // A2-LABEL: tt.func public @column_store(
  // A2: %[[STAGING:.*]] = memref.alloc() {alignment = 32 : i64} : memref<1xf16>
  // A2: scf.for
  // A2: scf.for
  // A2: scf.if {{.*}} {
  // A2: %[[GM:.*]] = memref.reinterpret_cast {{.*}} sizes: [1], strides: [1]
  // A2: memref.store {{.*}}, %[[STAGING]]{{.*}} : memref<1xf16>
  // A2: memref.copy %[[STAGING]], %[[GM]] : memref<1xf16> to memref<1xf16, strided<[1], offset: ?>>
  // A2: tt.return
  // REGBASE-LABEL: tt.func public @column_store(
  // REGBASE: scf.for
  // REGBASE-NOT: scf.for
  // REGBASE: scf.if
  // REGBASE: %[[GM:.*]] = memref.reinterpret_cast {{.*}} strides: [8]
  // REGBASE: %[[LOCAL:.*]] = memref.subview {{.*}} to memref<8xf16, strided<[8], offset: ?>>
  // REGBASE: memref.copy %[[LOCAL]], %[[GM]]
  // REGBASE: tt.return
  tt.func public @column_store(%output: !tt.ptr<f16>, %value: tensor<8x8xf16>, %predicate: tensor<8xi1>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %stride = arith.constant dense<8> : tensor<8xi32>
    %row = arith.muli %r, %stride : tensor<8xi32>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %col2d = tt.expand_dims %r {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rowb = tt.broadcast %row2d : tensor<8x1xi32> -> tensor<8x8xi32>
    %colb = tt.broadcast %col2d : tensor<1x8xi32> -> tensor<8x8xi32>
    %offset = arith.addi %rowb, %colb : tensor<8x8xi32>
    %base = tt.splat %output : !tt.ptr<f16> -> tensor<8x8x!tt.ptr<f16>>
    %ptr = tt.addptr %base, %offset : tensor<8x8x!tt.ptr<f16>>, tensor<8x8xi32>
    %pred2d = tt.expand_dims %predicate {axis = 0 : i32} : tensor<8xi1> -> tensor<1x8xi1>
    %mask = tt.broadcast %pred2d : tensor<1x8xi1> -> tensor<8x8xi1>
    tt.store %ptr, %value, %mask : tensor<8x8x!tt.ptr<f16>>
    tt.return
  }

  // A2-LABEL: tt.func public @row_load(
  // A2: scf.for
  // A2-NOT: scf.for
  // A2: scf.if
  // A2: memref.copy {{.*}} : memref<8xf16, strided<[1], offset: ?>> to memref<8xf16, strided<[1], offset: ?>>
  // A2: tt.return
  tt.func public @row_load(%input: !tt.ptr<f16>, %predicate: tensor<8xi1>) -> tensor<8x8xf16> {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %stride = arith.constant dense<8> : tensor<8xi32>
    %row = arith.muli %r, %stride : tensor<8xi32>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %col2d = tt.expand_dims %r {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rowb = tt.broadcast %row2d : tensor<8x1xi32> -> tensor<8x8xi32>
    %colb = tt.broadcast %col2d : tensor<1x8xi32> -> tensor<8x8xi32>
    %offset = arith.addi %rowb, %colb : tensor<8x8xi32>
    %base = tt.splat %input : !tt.ptr<f16> -> tensor<8x8x!tt.ptr<f16>>
    %ptr = tt.addptr %base, %offset : tensor<8x8x!tt.ptr<f16>>, tensor<8x8xi32>
    %pred2d = tt.expand_dims %predicate {axis = 1 : i32} : tensor<8xi1> -> tensor<8x1xi1>
    %mask = tt.broadcast %pred2d : tensor<8x1xi1> -> tensor<8x8xi1>
    %other = arith.constant dense<0.0> : tensor<8x8xf16>
    %value = tt.load %ptr, %mask, %other : tensor<8x8x!tt.ptr<f16>>
    tt.return %value : tensor<8x8xf16>
  }
}
