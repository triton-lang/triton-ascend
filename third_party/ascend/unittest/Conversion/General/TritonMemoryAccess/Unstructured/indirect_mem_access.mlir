// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=SCALAR
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd' --verify-each | FileCheck %s --check-prefix=SCALAR
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefix=REGBASE

// SCALAR-LABEL: tt.func @triton_indirect_load(
// SCALAR: memref.copy {{.*}} to memref<4096xi64>
// SCALAR: %[[OFF:.*]] = bufferization.to_tensor
// SCALAR: scf.for %[[I:[^ ]+]] =
// SCALAR: tensor.extract %[[OFF]][%[[I]]]
// SCALAR: memref.load
// SCALAR: tt.return
// REGBASE-LABEL: tt.func @triton_indirect_load(
// REGBASE: memref.copy {{.*}} to memref<4096xi64>
// REGBASE: %[[OFF:.*]] = bufferization.to_tensor
// REGBASE: %[[V:.*]] = func.call @triton_indirect_load{{[^(]*}}(%arg0, %[[OFF]])
// REGBASE: tt.return %[[V]]
tt.func @triton_indirect_load(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<i64>) -> tensor<4096xf32> {
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %1 = tt.splat %arg2 : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %2 = tt.addptr %1, %0 : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %3 = tt.load %2 : tensor<4096x!tt.ptr<i64>>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi64>
    %6 = tt.load %5 : tensor<4096x!tt.ptr<f32>>
    annotation.mark %6 {mayDiscretememaccess} : tensor<4096xf32>
    tt.return %6 : tensor<4096xf32>
}

// SCALAR-LABEL: tt.func @triton_indirect_load_error_mark(
// SCALAR: memref.copy {{.*}} to memref<4096xi64>
// SCALAR: %[[OFF:.*]] = bufferization.to_tensor
// SCALAR: scf.for %[[I:[^ ]+]] =
// SCALAR: tensor.extract %[[OFF]][%[[I]]]
// SCALAR: memref.load
// SCALAR: tt.return
// REGBASE-LABEL: tt.func @triton_indirect_load_error_mark(
// REGBASE: memref.copy {{.*}} to memref<4096xi64>
// REGBASE: %[[OFF:.*]] = bufferization.to_tensor
// REGBASE: %[[V:.*]] = func.call @triton_indirect_load{{[^(]*}}(%arg0, %[[OFF]])
// REGBASE: tt.return %[[V]]
tt.func @triton_indirect_load_error_mark(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<i64>) -> tensor<4096xf32> {
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %1 = tt.splat %arg2 : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %2 = tt.addptr %1, %0 : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %3 = tt.load %2 : tensor<4096x!tt.ptr<i64>>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi64>
    %6 = tt.load %5 : tensor<4096x!tt.ptr<f32>>
    annotation.mark %6 {error_mark} : tensor<4096xf32>
    tt.return %6 : tensor<4096xf32>
}

// SCALAR-LABEL: tt.func @triton_indirect_store(
// SCALAR: memref.copy {{.*}} to memref<4096xi64>
// SCALAR: %[[OFF:.*]] = bufferization.to_tensor
// SCALAR: memref.copy {{.*}} to memref<4096xf32>
// SCALAR: %[[IN:.*]] = bufferization.to_tensor
// SCALAR: scf.for %[[I:[^ ]+]] =
// SCALAR: tensor.extract %[[OFF]][%[[I]]]
// SCALAR: %[[V:.*]] = tensor.extract %[[IN]][%[[I]]]
// SCALAR: memref.store %[[V]]
// REGBASE-LABEL: tt.func @triton_indirect_store(
// REGBASE: memref.copy {{.*}} to memref<4096xi64>
// REGBASE: %[[OFF:.*]] = bufferization.to_tensor
// REGBASE: memref.copy {{.*}} to memref<4096xf32>
// REGBASE: %[[V:.*]] = bufferization.to_tensor
// REGBASE: func.call @triton_indirect_store{{[^(]*}}(%arg1, %[[OFF]], %[[V]])
tt.func @triton_indirect_store(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<i64>) {
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %1 = tt.splat %arg2 : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %2 = tt.addptr %1, %0 : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %3 = tt.load %2 : tensor<4096x!tt.ptr<i64>>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %5 = tt.addptr %4, %0 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %6 = tt.load %5 : tensor<4096x!tt.ptr<f32>>
    annotation.mark %6 {mayDiscretememaccess} : tensor<4096xf32>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %8 = tt.addptr %7, %3 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi64>
    tt.store %8, %6 : tensor<4096x!tt.ptr<f32>>
    tt.return
}

// SCALAR-LABEL: tt.func @triton_indirect_store_error_mark(
// SCALAR: memref.copy {{.*}} to memref<4096xi64>
// SCALAR: %[[OFF:.*]] = bufferization.to_tensor
// SCALAR: memref.copy {{.*}} to memref<4096xf32>
// SCALAR: %[[IN:.*]] = bufferization.to_tensor
// SCALAR: scf.for %[[I:[^ ]+]] =
// SCALAR: tensor.extract %[[OFF]][%[[I]]]
// SCALAR: %[[V:.*]] = tensor.extract %[[IN]][%[[I]]]
// SCALAR: memref.store %[[V]]
// REGBASE-LABEL: tt.func @triton_indirect_store_error_mark(
// REGBASE: memref.copy {{.*}} to memref<4096xi64>
// REGBASE: %[[OFF:.*]] = bufferization.to_tensor
// REGBASE: memref.copy {{.*}} to memref<4096xf32>
// REGBASE: %[[V:.*]] = bufferization.to_tensor
// REGBASE: func.call @triton_indirect_store{{[^(]*}}(%arg1, %[[OFF]], %[[V]])
tt.func @triton_indirect_store_error_mark(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<i64>) {
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %1 = tt.splat %arg2 : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %2 = tt.addptr %1, %0 : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %3 = tt.load %2 : tensor<4096x!tt.ptr<i64>>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %5 = tt.addptr %4, %0 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %6 = tt.load %5 : tensor<4096x!tt.ptr<f32>>
    annotation.mark %6 {error_mark} : tensor<4096xf32>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %8 = tt.addptr %7, %3 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi64>
    tt.store %8, %6 : tensor<4096x!tt.ptr<f32>>
    tt.return
}

// SCALAR-LABEL: tt.func @triton_indirect_atomic_add(
// SCALAR: scf.for
// SCALAR: hivm.hir.store {{.*}} atomic = <add>
// SCALAR: tt.return
// REGBASE-LABEL: tt.func @triton_indirect_atomic_add(
// REGBASE: scf.for
// REGBASE: tensor.extract_slice {{.*}} [1024] [1] : tensor<4096xi64> to tensor<1024xi64>
// REGBASE: hivm.hir.custom {extra_attr = "operate=add"{{.*}} ins(%arg0, {{.*}} : memref<?xf32>, tensor<1024xi64>, tensor<1024xf32>, tensor<1024xi8>)
tt.func @triton_indirect_atomic_add(
    %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg2: !tt.ptr<i64> {tt.divisibility = 16 : i32}
) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<4096xf32>
    %cst_0 = arith.constant dense<true> : tensor<4096xi1>
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %1 = tt.splat %arg2 : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %2 = tt.addptr %1, %0 : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %3 = tt.load %2 : tensor<4096x!tt.ptr<i64>>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi64>
    %6 = tt.atomic_rmw fadd, acq_rel, gpu, %5, %cst, %cst_0 : (tensor<4096x!tt.ptr<f32>>, tensor<4096xf32>, tensor<4096xi1>) -> tensor<4096xf32>
    tt.return
}

// SCALAR-LABEL: tt.func @triton_indirect_atomic_add_with_discret_mask(
// SCALAR: %[[P:.*]] = arith.cmpi slt,
// SCALAR: scf.for
// SCALAR: %[[MASK:.*]] = tensor.extract %[[P]]
// SCALAR: scf.if %[[MASK]]
// SCALAR: hivm.hir.store {{.*}} atomic = <add>
// SCALAR: tt.return
// REGBASE-LABEL: tt.func @triton_indirect_atomic_add_with_discret_mask(
// REGBASE: %[[P:.*]] = arith.cmpi slt,
// REGBASE: scf.for %[[CHUNK:[^ ]+]] =
// REGBASE: %[[MASK_SLICE:.*]] = tensor.extract_slice %[[P]][%[[CHUNK]]] [1024] [1] : tensor<4096xi1> to tensor<1024xi1>
// REGBASE: %[[MASK:.*]] = arith.extui %[[MASK_SLICE]] : tensor<1024xi1> to tensor<1024xi8>
// REGBASE: hivm.hir.custom {extra_attr = "operate=add"{{.*}} ins(%arg0, {{.*}}%[[MASK]] : memref<?xf32>, tensor<1024xi64>, tensor<1024xf32>, tensor<1024xi8>)
tt.func @triton_indirect_atomic_add_with_discret_mask(
    %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg2: !tt.ptr<i64> {tt.divisibility = 16 : i32}
) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<4096xf32>
    %cst_0 = arith.constant dense<4096> : tensor<4096xi64>
    %c1 = arith.constant 1.0 : f32
    %c0 = arith.constant 0.0 : f32
    %cst_true = tt.splat %c1 : f32 -> tensor<4096xf32>
    %cst_false = tt.splat %c0 : f32 -> tensor<4096xf32>
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %1 = tt.splat %arg2 : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %2 = tt.addptr %1, %0 : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %3 = tt.load %2 : tensor<4096x!tt.ptr<i64>>
    %mask = arith.cmpi slt, %3, %cst_0 : tensor<4096xi64>
    %selected_val = arith.select %mask, %cst_true, %cst_false : tensor<4096xi1>, tensor<4096xf32>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi64>
    %6 = tt.atomic_rmw fadd, acq_rel, gpu, %5, %selected_val, %mask : (tensor<4096x!tt.ptr<f32>>, tensor<4096xf32>, tensor<4096xi1>) -> tensor<4096xf32>
    tt.return
}

// SCALAR-LABEL: tt.func @triton_indirect_atomic_cas(
// SCALAR: scf.for
// SCALAR: hfusion.atomic_cas
// SCALAR: tt.return
// REGBASE-LABEL: tt.func @triton_indirect_atomic_cas(
// REGBASE: scf.for
// REGBASE: tensor.extract_slice {{.*}} [1024] [1] : tensor<4096xi64> to tensor<1024xi64>
// Compare the bits of the original floating operands, not their IEEE values.
// REGBASE: hivm.hir.custom {extra_attr = "operate=cas"{{.*}} ins(%{{[^,]+}}, {{.*}} : memref<?xi32>, tensor<1024xi64>, tensor<1024xi32>, tensor<1024xi32>)
// REGBASE-SAME: -> tensor<1024xi32>
tt.func @triton_indirect_atomic_cas(
    %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg2: !tt.ptr<i64> {tt.divisibility = 16 : i32}
) attributes {noinline = false} {
    %cst = arith.constant dense<2.0> : tensor<4096xf32>
    %cst_0 = arith.constant dense<1.0> : tensor<4096xf32>
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %1 = tt.splat %arg2 : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %2 = tt.addptr %1, %0 : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %3 = tt.load %2 : tensor<4096x!tt.ptr<i64>>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<4096x!tt.ptr<f32>>, tensor<4096xi64>
    %6 = tt.atomic_cas acq_rel, gpu, %5, %cst_0, %cst : (tensor<4096x!tt.ptr<f32>>, tensor<4096xf32>, tensor<4096xf32>) -> tensor<4096xf32>
    tt.return
}
