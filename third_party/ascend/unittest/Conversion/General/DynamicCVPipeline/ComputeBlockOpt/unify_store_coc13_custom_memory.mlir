// RUN: triton-opt --unify-store-block %s | FileCheck %s

// A resource-level custom memory effect orders the output view before the
// custom. Together with custom -> addf SSA dependence, merging the view into
// the addf/store block would close a block dependency cycle. Only the two coc13
// symbols are exempt: their views can merge, while ordinary customs retain the
// conservative ordering. The custom -> addf SSA dependence remains in all cases.
module {
  // CHECK-LABEL: func.func @test_vec
  func.func @test_vec(%dst: memref<?xf32>, %input: tensor<4xf32>, %init: tensor<4xf32>) {
    // CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}}ssbuffer.block_id = 3 : i32
    %view = memref.reinterpret_cast %dst to offset: [0], sizes: [4], strides: [1] {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf32> to memref<4xf32, strided<[1]>>
    // CHECK: %[[CUSTOM:.*]] = hivm.hir.custom {{.*}}ssbuffer.block_id = 2 : i32{{.*}}symbol = "coc13_vec_custom"
    %custom = hivm.hir.custom {arg_attrs = [{}, {}], bitcode = "coc13.bc", hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMT>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, indexing_map = [affine_map<(d0) -> (d0)>], ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "VECTOR", symbol = "coc13_vec_custom"} "custom_op" ins(%input : tensor<4xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
    // CHECK: %[[SUM:.*]] = arith.addf %[[CUSTOM]], {{.*}}ssbuffer.block_id = 3 : i32
    %sum = arith.addf %custom, %input {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : tensor<4xf32>
    // CHECK: bufferization.materialize_in_destination %[[SUM]] in writable %[[VIEW]] {{.*}}ssbuffer.block_id = 3 : i32
    bufferization.materialize_in_destination %sum in writable %view {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<4xf32>, memref<4xf32, strided<[1]>>) -> ()
    return
  }

  // CHECK-LABEL: func.func @test_mixed
  func.func @test_mixed(%dst: memref<?xf32>, %input: tensor<4xf32>, %init: tensor<4xf32>) {
    // CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}}ssbuffer.block_id = 3 : i32
    %view = memref.reinterpret_cast %dst to offset: [0], sizes: [4], strides: [1] {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf32> to memref<4xf32, strided<[1]>>
    // CHECK: %[[CUSTOM:.*]] = hivm.hir.custom {{.*}}ssbuffer.block_id = 2 : i32{{.*}}symbol = "coc13_cube_and_vector_custom"
    %custom = hivm.hir.custom {arg_attrs = [{}, {}], bitcode = "coc13.bc", hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMT>, hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>, indexing_map = [affine_map<(d0) -> (d0)>], ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "VECTOR", symbol = "coc13_cube_and_vector_custom"} "custom_op" ins(%input : tensor<4xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
    // CHECK: %[[SUM:.*]] = arith.addf %[[CUSTOM]], {{.*}}ssbuffer.block_id = 3 : i32
    %sum = arith.addf %custom, %input {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : tensor<4xf32>
    // CHECK: bufferization.materialize_in_destination %[[SUM]] in writable %[[VIEW]] {{.*}}ssbuffer.block_id = 3 : i32
    bufferization.materialize_in_destination %sum in writable %view {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<4xf32>, memref<4xf32, strided<[1]>>) -> ()
    return
  }

  // CHECK-LABEL: func.func @test_ordinary
  func.func @test_ordinary(%dst: memref<?xf32>, %input: tensor<4xf32>, %init: tensor<4xf32>) {
    // CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}}ssbuffer.block_id = 1 : i32
    %view = memref.reinterpret_cast %dst to offset: [0], sizes: [4], strides: [1] {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf32> to memref<4xf32, strided<[1]>>
    // CHECK: %[[CUSTOM:.*]] = hivm.hir.custom {{.*}}ssbuffer.block_id = 2 : i32{{.*}}symbol = "ordinary_custom"
    %custom = hivm.hir.custom {arg_attrs = [{}, {}], bitcode = "coc13.bc", hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMT>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, indexing_map = [affine_map<(d0) -> (d0)>], ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "VECTOR", symbol = "ordinary_custom"} "custom_op" ins(%input : tensor<4xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
    // CHECK: %[[SUM:.*]] = arith.addf %[[CUSTOM]], {{.*}}ssbuffer.block_id = 3 : i32
    %sum = arith.addf %custom, %input {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : tensor<4xf32>
    // CHECK: bufferization.materialize_in_destination %[[SUM]] in writable %[[VIEW]] {{.*}}ssbuffer.block_id = 3 : i32
    bufferization.materialize_in_destination %sum in writable %view {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<4xf32>, memref<4xf32, strided<[1]>>) -> ()
    return
  }

}
