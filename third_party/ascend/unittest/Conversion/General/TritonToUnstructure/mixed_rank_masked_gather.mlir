// RUN: triton-opt %s --discrete-mask-access-conversion --triton-to-unstructure --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s --implicit-check-not='memref.{{copy|load}} {{.*}} : memref<{{[^,>]*}}xf32'
// RUN: sed 's/, %active, %other : tensor<2x4x8x!tt.ptr/, %rowmask, %other : tensor<2x4x8x!tt.ptr/' %s | triton-opt --discrete-mask-access-conversion --triton-to-unstructure --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s --check-prefix=BATCH

// One loaded row index per column. The contiguous coordinate runs along axis 0.
// CHECK-LABEL: func.func @gather_along_axis_zero(
// CHECK: %[[ROW:.*]] = arith.cmpi ne, %{{.*}}, %{{.*}} : i32
// CHECK: %[[COL:.*]] = arith.cmpi slt, %{{.*}}, %{{.*}} : i32
// CHECK: %[[ACTIVE:.*]] = arith.andi %[[ROW]], %[[COL]] : i1
// CHECK: scf.if %[[ACTIVE]] -> (f32)
// CHECK-NEXT: %[[VALUE:.*]] = memref.load
// CHECK-NEXT: scf.yield %[[VALUE]] : f32
tt.func public @gather_along_axis_zero(%src: !tt.ptr<f32>, %indices: !tt.ptr<i32>, %width: i32) -> tensor<8x4xf32> {
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %idsbase = tt.splat %indices : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %idsptr = tt.addptr %idsbase, %i : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
  %ids = tt.load %idsptr : tensor<4x!tt.ptr<i32>>
  %three = arith.constant dense<3> : tensor<4xi32>
  %eight = arith.constant dense<8> : tensor<4xi32>
  %rows = arith.andi %ids, %three : tensor<4xi32>
  %offset = arith.muli %rows, %eight : tensor<4xi32>
  %row = tt.expand_dims %offset {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %rb = tt.broadcast %row : tensor<1x4xi32> -> tensor<8x4xi32>
  %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %c {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %cb = tt.broadcast %col : tensor<8x1xi32> -> tensor<8x4xi32>
  %addr = arith.addi %rb, %cb : tensor<8x4xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x4x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %addr : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
  %valid = arith.cmpi ne, %rows, %three : tensor<4xi32>
  %enabled = tt.expand_dims %valid {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
  %rowmask = tt.broadcast %enabled : tensor<1x4xi1> -> tensor<8x4xi1>
  %limits = tt.splat %width : i32 -> tensor<8x1xi32>
  %prefix = arith.cmpi slt, %col, %limits : tensor<8x1xi32>
  %colmask = tt.broadcast %prefix : tensor<8x1xi1> -> tensor<8x4xi1>
  %active = arith.andi %rowmask, %colmask : tensor<8x4xi1>
  %other = arith.constant dense<-7.0> : tensor<8x4xf32>
  %result = tt.load %ptr, %active, %other : tensor<8x4x!tt.ptr<f32>>
  tt.return %result : tensor<8x4xf32>
}

// Each (batch, row) has its own index, lane predicate and padding values.
// CHECK-LABEL: func.func @batched_gather_with_holes(
// CHECK: scf.for %[[B:[a-zA-Z0-9_]+]] =
// CHECK: scf.for %[[R:[a-zA-Z0-9_]+]] =
// CHECK: scf.for %[[C:[a-zA-Z0-9_]+]] =
// CHECK: %[[FLAG:.*]] = tensor.extract %{{.*}}[%[[B]], %[[R]], %[[C]]] {{.*}}: tensor<2x4x8xi32>
// CHECK: %[[ACTIVE:.*]] = arith.cmpi ne, %[[FLAG]], %{{.*}} : i32
// CHECK: %[[PAD:.*]] = tensor.extract %{{.*}}[%[[B]], %[[R]], %[[C]]] {{.*}}: tensor<2x4x8xf32>
// CHECK: scf.if %[[ACTIVE]] -> (f32)
// CHECK-NEXT: %[[VALUE:.*]] = memref.load
// CHECK-NEXT: scf.yield %[[VALUE]] : f32
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[PAD]] : f32
// BATCH-LABEL: func.func @batched_gather_with_holes(
// BATCH: %[[SRC:.*]] = memref.reinterpret_cast {{.*}}sizes: [1, 1, 8]
// BATCH-DAG: %[[ROW:.*]] = arith.cmpi ne, %{{.*}}, %{{.*}} : i32
// BATCH-DAG: %[[PAD:.*]] = tensor.extract_slice {{.*}} to tensor<1x1x8xf32>
// BATCH: scf.if %[[ROW]]
// BATCH-NEXT: memref.copy %[[SRC]], %[[DST:[a-zA-Z0-9_]+]]
// BATCH-NEXT: } else {
// BATCH-NEXT: bufferization.materialize_in_destination %[[PAD]] in writable %[[DST]]
tt.func public @batched_gather_with_holes(%src: !tt.ptr<f32>, %indices: !tt.ptr<i32>, %flags: tensor<2x4x8xi32>, %other: tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %idsbase = tt.splat %indices : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %idsptr = tt.addptr %idsbase, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %ids = tt.load %idsptr : tensor<8x!tt.ptr<i32>>
  %index = tt.reshape %ids : tensor<8xi32> -> tensor<2x4xi32>
  %seven = arith.constant dense<7> : tensor<2x4xi32>
  %eight = arith.constant dense<8> : tensor<2x4xi32>
  %rows = arith.andi %index, %seven : tensor<2x4xi32>
  %offset = arith.muli %rows, %eight : tensor<2x4xi32>
  %row = tt.expand_dims %offset {axis = 2 : i32} : tensor<2x4xi32> -> tensor<2x4x1xi32>
  %rb = tt.broadcast %row : tensor<2x4x1xi32> -> tensor<2x4x8xi32>
  %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.expand_dims %c {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %col3 = tt.expand_dims %col {axis = 0 : i32} : tensor<1x8xi32> -> tensor<1x1x8xi32>
  %cb = tt.broadcast %col3 : tensor<1x1x8xi32> -> tensor<2x4x8xi32>
  %addr = arith.addi %rb, %cb : tensor<2x4x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<2x4x8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %addr : tensor<2x4x8x!tt.ptr<f32>>, tensor<2x4x8xi32>
  %zero = arith.constant dense<0> : tensor<2x4x8xi32>
  %active = arith.cmpi ne, %flags, %zero : tensor<2x4x8xi32>
  %enabled = arith.cmpi ne, %rows, %seven : tensor<2x4xi32>
  %row2 = tt.expand_dims %enabled {axis = 2 : i32} : tensor<2x4xi1> -> tensor<2x4x1xi1>
  %rowmask = tt.broadcast %row2 : tensor<2x4x1xi1> -> tensor<2x4x8xi1>
  %result = tt.load %ptr, %active, %other : tensor<2x4x8x!tt.ptr<f32>>
  tt.return %result : tensor<2x4x8xf32>
}
