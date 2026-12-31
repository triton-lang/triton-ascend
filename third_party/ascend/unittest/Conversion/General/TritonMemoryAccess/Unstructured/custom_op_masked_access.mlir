// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,SIMD --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefixes=CHECK,VF --implicit-check-not='!tt.ptr'

// SrcPtrIndex supplies the offsets [3, 11). Each consumer must apply those
// offsets once to the allocation returned by the distributed operation.
// CHECK-LABEL: tt.func @distributed_mask(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[MASK:[^:]+]]: tensor<8xi1>, %[[VAL:[^:]+]]: tensor<8xf32>
// CHECK: %[[RANGE:.*]] = tt.make_range {end = 11 : i32, start = 3 : i32}
// CHECK-DAG: %[[OFF:.*]] = arith.extsi %[[RANGE]] : tensor<8xi32> to tensor<8xi64>
// CHECK-DAG: %[[IN:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [3], sizes: [8], strides: [1]
// CHECK: %[[REMOTE:.*]] = hivm.hir.custom {{.*}}hivm.is_distributed{{.*}} ins(%[[IN]] :
// SIMD: scf.for %[[I:[^ ]+]] =
// SIMD: %[[READ:.*]] = tensor.extract %[[MASK]][%[[I]]]
// SIMD: %[[ROFF:.*]] = tensor.extract %[[OFF]][%[[I]]]
// SIMD: %[[RI:.*]] = arith.index_cast %[[ROFF]] : i64 to index
// SIMD: scf.if %[[READ]]
// SIMD: %[[R:.*]] = memref.reinterpret_cast %[[REMOTE]] to offset: [%[[RI]]], sizes: [1], strides: [1]
// SIMD: memref.load %[[R]][
// SIMD: scf.for %[[J:[^ ]+]] =
// SIMD: %[[WRITE:.*]] = tensor.extract %[[MASK]][%[[J]]]
// SIMD: %[[WOFF:.*]] = tensor.extract %[[OFF]][%[[J]]]
// SIMD: %[[WI:.*]] = arith.index_cast %[[WOFF]] : i64 to index
// SIMD: scf.if %[[WRITE]]
// SIMD: %[[LANE:.*]] = tensor.extract %[[VAL]][%[[J]]]
// SIMD: %[[W:.*]] = memref.reinterpret_cast %[[REMOTE]] to offset: [%[[WI]]], sizes: [1], strides: [1]
// SIMD: memref.store %[[LANE]], %[[TMP:[a-zA-Z0-9_]+]][
// SIMD: memref.copy %[[TMP]], %[[W]] :
// VF: %[[LOADED:.*]] = func.call @triton_indirect_load{{(_[0-9]+)?}}(%[[REMOTE]], %[[OFF]], %[[MASK]])
// VF: func.call @triton_indirect_store{{(_[0-9]+)?}}(%[[REMOTE]], %[[OFF]], %[[VAL]], %[[MASK]])
// VF: tt.return %[[LOADED]] : tensor<8xf32>
tt.func @distributed_mask(%src: !tt.ptr<f32>, %mask: tensor<8xi1>, %val: tensor<8xf32>) -> tensor<8xf32> {
  %range = tt.make_range {end = 11 : i32, start = 3 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %range : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %empty = tensor.empty() : tensor<8x!tt.ptr<f32>>
  %remote = hivm.hir.custom
      {hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, symbol = "test_offset_op_impl", SrcPtrIndex = array<i32: 0>}
      "test_offset_op"
      ins(%ptr : tensor<8x!tt.ptr<f32>>)
      outs(%empty : tensor<8x!tt.ptr<f32>>) -> tensor<8x!tt.ptr<f32>>
  annotation.mark %remote {ContinuousMemAccess} : tensor<8x!tt.ptr<f32>>
  %old = tt.load %remote, %mask : tensor<8x!tt.ptr<f32>>
  tt.store %remote, %val, %mask : tensor<8x!tt.ptr<f32>>
  tt.return %old : tensor<8xf32>
}

// SIMD can issue CAS over the whole view. The per-lane mask forces XCHG
// through the lane emitter. The two VF calls share the same base and offsets.
// CHECK-LABEL: tt.func @distributed_atomics(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<?xi32>{{[^,]*}}, %[[CMP:[^:]+]]: tensor<8xi32>, %[[VAL:[^:]+]]: tensor<8xi32>, %[[MASK:[^:]+]]: tensor<8xi1>
// CHECK: %[[RANGE:.*]] = tt.make_range {end = 13 : i32, start = 5 : i32}
// CHECK-DAG: %[[OFF:.*]] = arith.extsi %[[RANGE]] : tensor<8xi32> to tensor<8xi64>
// CHECK-DAG: %[[IN:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [5], sizes: [8], strides: [1]
// CHECK: %[[REMOTE:.*]] = hivm.hir.custom {{.*}}hivm.is_distributed{{.*}} ins(%[[IN]] :
// SIMD: %[[BLOCK:.*]] = memref.reinterpret_cast %[[REMOTE]] to offset: [5], sizes: [8], strides: [1]
// SIMD: %[[OLD:.*]] = hfusion.atomic_cas ins(%[[CMP]], %[[VAL]] {{.*}}) outs(%[[BLOCK]] :
// SIMD: scf.for %[[I:[^ ]+]] =
// SIMD: %[[ACTIVE:.*]] = tensor.extract %[[MASK]][%[[I]]]
// SIMD: %[[DELTA:.*]] = tensor.extract %[[OFF]][%[[I]]]
// SIMD: %[[IDX:.*]] = arith.index_cast %[[DELTA]] : i64 to index
// SIMD: scf.if %[[ACTIVE]]
// SIMD: tensor.extract %[[OLD]][%[[I]]]
// SIMD: %[[WORD:.*]] = memref.reinterpret_cast %[[REMOTE]] to offset: [%[[IDX]]], sizes: [1], strides: [1]
// SIMD: hfusion.atomic_xchg {{.*}} outs(%[[WORD]] :
// VF: %[[OLD:.*]] = hivm.hir.custom {{.*}}operate=cas{{.*}} ins(%[[REMOTE]], %[[OFF]], %[[CMP]], %[[VAL]] :
// VF: %[[BITS:.*]] = arith.extui %[[MASK]] : tensor<8xi1> to tensor<8xi8>
// VF: %[[RESULT:.*]] = hivm.hir.custom {{.*}}operate=xchg{{.*}} ins(%[[REMOTE]], %[[OFF]], %[[OLD]], %[[BITS]] :
// VF: tt.return %[[RESULT]] : tensor<8xi32>
tt.func @distributed_atomics(%src: !tt.ptr<i32>, %cmp: tensor<8xi32>, %val: tensor<8xi32>, %mask: tensor<8xi1>) -> tensor<8xi32> {
  %range = tt.make_range {end = 13 : i32, start = 5 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %range : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %empty = tensor.empty() : tensor<8x!tt.ptr<i32>>
  %remote = hivm.hir.custom
      {hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, symbol = "test_atomic_op_impl", SrcPtrIndex = array<i32: 0>}
      "test_atomic_op"
      ins(%ptr : tensor<8x!tt.ptr<i32>>)
      outs(%empty : tensor<8x!tt.ptr<i32>>) -> tensor<8x!tt.ptr<i32>>
  %old = tt.atomic_cas acq_rel, gpu, %remote, %cmp, %val : (tensor<8x!tt.ptr<i32>>, tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>
  %result = tt.atomic_rmw exch, acq_rel, gpu, %remote, %old, %mask : (tensor<8x!tt.ptr<i32>>, tensor<8xi32>, tensor<8xi1>) -> tensor<8xi32>
  tt.return %result : tensor<8xi32>
}

// A matrix result is contiguous in the custom allocation. Its flat view
// supplies the template's pointer argument, not the original input buffer.
// CHECK-LABEL: tt.func @distributed_matrix(
// CHECK: %[[MATRIX:.*]] = hivm.hir.custom {{.*}}hivm.is_distributed
// SIMD: scf.if
// SIMD: memref.reinterpret_cast %[[MATRIX]] to offset:
// VF: %[[FLAT:.*]] = memref.collapse_shape %[[MATRIX]] {{.*}} : memref<2x4xf32> into memref<8xf32>
// VF: func.call {{.*}}(%[[FLAT]]
// CHECK: tt.return
tt.func @distributed_matrix(%src: !tt.ptr<f32>, %mask: tensor<2x4xi1>) -> tensor<2x4xf32> {
  %rows = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
  %pitch = arith.constant dense<4> : tensor<2xi32>
  %row = arith.muli %rows, %pitch : tensor<2xi32>
  %col = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %x = tt.expand_dims %row {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %y = tt.expand_dims %col {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %xr = tt.broadcast %x : tensor<2x1xi32> -> tensor<2x4xi32>
  %yr = tt.broadcast %y : tensor<1x4xi32> -> tensor<2x4xi32>
  %offsets = arith.addi %xr, %yr : tensor<2x4xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offsets : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %empty = tensor.empty() : tensor<2x4x!tt.ptr<f32>>
  %remote = hivm.hir.custom
      {hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, symbol = "test_matrix_op_impl", SrcPtrIndex = array<i32: 0>}
      "test_matrix_op"
      ins(%ptr : tensor<2x4x!tt.ptr<f32>>)
      outs(%empty : tensor<2x4x!tt.ptr<f32>>) -> tensor<2x4x!tt.ptr<f32>>
  %v = tt.load %remote, %mask : tensor<2x4x!tt.ptr<f32>>
  tt.return %v : tensor<2x4xf32>
}
