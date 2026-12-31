// RUN: triton-opt %s '--triton-optimize-memory-access=compile-on-910-95=true compile-mode=simd' --verify-each | FileCheck %s --check-prefixes=OPT,OSIMD --implicit-check-not=scf.for --implicit-check-not=tensor.insert_slice --implicit-check-not=memref.copy
// RUN: triton-opt %s '--triton-optimize-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefixes=OPT,OTEMPLATE --implicit-check-not=scf.for --implicit-check-not=tensor.insert_slice --implicit-check-not=memref.copy
// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --canonicalize --cse --verify-each | FileCheck %s --check-prefixes=CHECK,BUFFER,SIMD --implicit-check-not='!tt.ptr' --implicit-check-not=unrealized_conversion_cast
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd' --bubble-up-operation --triton-to-linalg=compile-on-910-95=true --canonicalize --cse --verify-each | FileCheck %s --check-prefixes=CHECK,REGBASE,SIMD
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --bubble-up-operation --triton-to-linalg=compile-on-910-95=true --canonicalize --cse --verify-each | FileCheck %s --check-prefixes=CHECK,REGBASE,TEMPLATE

// Both slices must come from the same transfer.
// OPT-LABEL: tt.func public @unmasked_pair(
// OPT-NOT: tt.load
// OPT: %[[WIDE:.*]] = tt.load {{.*}} : tensor<32x!tt.ptr<f32>>
// OPT: tensor.extract_slice %[[WIDE]][0] [16] [2]
// OPT: tensor.extract_slice %[[WIDE]][1] [16] [2]
// OPT-NOT: tt.load
// OPT: tt.return
// CHECK-LABEL: func.func @unmasked_pair
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [64], sizes: [32], strides: [1]
// CHECK: memref.copy %[[VIEW]], %[[TMP:[a-zA-Z0-9_]+]]
// CHECK: %[[LOADED:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: tensor.extract_slice %[[LOADED]][0] [16] [2]
// CHECK-NOT: memref.copy
// CHECK: tensor.extract_slice %[[LOADED]][1] [16] [2]
// CHECK-NOT: memref.copy
// CHECK: return
module {
  tt.func public @unmasked_pair(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %two = arith.constant dense<2> : tensor<16xi32>
    %bias = arith.constant dense<64> : tensor<16xi32>
    %one = arith.constant dense<1> : tensor<16xi32>
    %half = arith.constant dense<16> : tensor<16xi32>
    %step = arith.muli %r, %two : tensor<16xi32>
    %offset = arith.addi %step, %bias : tensor<16xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %even = tt.addptr %s, %offset : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %odd = tt.addptr %even, %one : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %x = tt.load %even : tensor<16x!tt.ptr<f32>>
    %y = tt.load %odd : tensor<16x!tt.ptr<f32>>
    %out0 = tt.addptr %d, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %out1 = tt.addptr %out0, %half : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %out0, %x : tensor<16x!tt.ptr<f32>>
    tt.store %out1, %y : tensor<16x!tt.ptr<f32>>
    tt.return
  }

  // The shifted pair still covers 32 contiguous elements. The two
  // outputs select alternating lanes of that one transfer.
  // OPT-LABEL: tt.func public @shifted_pair(
  // OPT: %[[SHIFT:.*]] = tt.load {{.*}} : tensor<32x!tt.ptr<f32>>
  // OPT: tensor.extract_slice %[[SHIFT]][0] [16] [2]
  // OPT: tensor.extract_slice %[[SHIFT]][1] [16] [2]
  // OPT-NOT: tt.load
  // OPT: tt.return
  // CHECK-LABEL: func.func @shifted_pair
  // CHECK-NOT: scf.for
  // CHECK: %[[PAIR:.*]] = memref.reinterpret_cast {{.*}} sizes: [32], strides: [1]
  // CHECK: memref.copy %[[PAIR]], %[[BUF:[a-zA-Z0-9_]+]]
  // CHECK: %[[BOTH:.*]] = bufferization.to_tensor %[[BUF]]
  // CHECK: tensor.extract_slice %[[BOTH]][0] [16] [2]
  // CHECK: tensor.extract_slice %[[BOTH]][1] [16] [2]
  // CHECK-NOT: scf.for
  // CHECK: return
  tt.func public @shifted_pair(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %origin: i32) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %two = arith.constant dense<2> : tensor<16xi32>
    %one = arith.constant dense<1> : tensor<16xi32>
    %half = arith.constant dense<16> : tensor<16xi32>
    %base = tt.splat %origin : i32 -> tensor<16xi32>
    %i = arith.addi %base, %r : tensor<16xi32>
    %step = arith.muli %i, %two : tensor<16xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %even = tt.addptr %s, %step : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %odd = tt.addptr %even, %one : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %x = tt.load %even : tensor<16x!tt.ptr<f32>>
    %y = tt.load %odd : tensor<16x!tt.ptr<f32>>
    %out0 = tt.addptr %d, %i : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %out1 = tt.addptr %out0, %half : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %out0, %x : tensor<16x!tt.ptr<f32>>
    tt.store %out1, %y : tensor<16x!tt.ptr<f32>>
    tt.return
  }

  // The mask limits rows while covering the entire interleaved last axis.
  // CHECK-LABEL: func.func @masked_odd_rows
  // CHECK: %[[ODD:.*]] = memref.reinterpret_cast {{.*}} to offset: [1], sizes: [4, 8], strides: [16, 2]
  // CHECK: %[[SRC:.*]] = memref.subview %[[ODD]][0, 0] [%{{.*}}, 8]
  // CHECK: memref.copy %[[SRC]]
  // CHECK: return
  tt.func public @masked_odd_rows(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %n: i32) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %width = arith.constant dense<16> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %one = arith.constant dense<1> : tensor<4x8xi32>
    %zero = arith.constant dense<0.0> : tensor<4x8xf32>
    %row = arith.muli %r, %width : tensor<4xi32>
    %col = arith.muli %c, %two : tensor<8xi32>
    %re = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %ce = tt.expand_dims %col {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rb = tt.broadcast %re : tensor<4x1xi32> -> tensor<4x8xi32>
    %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<4x8xi32>
    %even = arith.addi %rb, %cb : tensor<4x8xi32>
    %offset = arith.addi %even, %one : tensor<4x8xi32>
    %limit = tt.splat %n : i32 -> tensor<4xi32>
    %valid = arith.cmpi slt, %r, %limit : tensor<4xi32>
    %me = tt.expand_dims %valid {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %mask = tt.broadcast %me : tensor<4x1xi1> -> tensor<4x8xi1>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %sp = tt.addptr %s, %offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %dp = tt.addptr %d, %offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %value = tt.load %sp, %mask, %zero : tensor<4x8x!tt.ptr<f32>>
    tt.store %dp, %value, %mask : tensor<4x8x!tt.ptr<f32>>
    tt.return
  }

  // A data-dependent row base still allows one contiguous read per row
  // when both complementary loads are present.
  // OPT-LABEL: tt.func public @discrete_pair(
  // OPT: tt.load {{.*}} : tensor<4x!tt.ptr<i32>>
  // OPT-NOT: tt.load
  // OPT: %[[TILE_LOAD:.*]] = tt.load {{.*}} : tensor<4x16x!tt.ptr<f32>>
  // OPT: tensor.extract_slice %[[TILE_LOAD]][0, 0] [4, 8] [1, 2]
  // OPT: tensor.extract_slice %[[TILE_LOAD]][0, 1] [4, 8] [1, 2]
  // OPT-NOT: tt.load
  // OPT: tt.return
  // CHECK-LABEL: func.func @discrete_pair
  // CHECK: %[[IDS:.*]] = bufferization.to_tensor {{.*}} : memref<4xi32>
  // CHECK: %[[TILE:.*]] = memref.alloc() : memref<4x16xf32>
  // CHECK: scf.for %[[R:.*]] = %c0 to %c4 step %c1
  // CHECK: %[[ROW:.*]] = tensor.extract %[[IDS]][%[[R]]]
  // CHECK: %[[ROWOFF:.*]] = arith.muli %[[ROW]], %c24_i32 : i32
  // CHECK: %[[OFF:.*]] = arith.index_cast %[[ROWOFF]] : i32 to index
  // CHECK: %[[SRC:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[OFF]]], sizes: [16], strides: [1]
  // CHECK: %[[ROW_DST:.*]] = memref.subview %[[TILE]][%[[R]], 0] [1, 16]
  // CHECK: memref.copy %[[SRC]], %[[ROW_DST]]
  // BUFFER-NEXT: } {ExtractedLoadOrStore}
  // REGBASE-NEXT: } {ExtractedLoadOrStore, hivm.parallel_loop}
  // CHECK: %[[BOTH:.*]] = bufferization.to_tensor %[[TILE]]
  // CHECK: %[[EVEN_TILE:.*]] = tensor.extract_slice %[[BOTH]][0, 0] [4, 8] [1, 2]
  // CHECK: %[[ODD_TILE:.*]] = tensor.extract_slice %[[BOTH]][0, 1] [4, 8] [1, 2]
  // CHECK: %[[EVEN_DST:.*]] = memref.reinterpret_cast %arg4 to offset: [0], sizes: [4, 8], strides: [16, 1]
  // CHECK: %[[ODD_DST:.*]] = memref.reinterpret_cast %arg4 to offset: [8], sizes: [4, 8], strides: [16, 1]
  // CHECK: bufferization.materialize_in_destination %[[EVEN_TILE]] in writable %[[EVEN_DST]]
  // CHECK: bufferization.materialize_in_destination %[[ODD_TILE]] in writable %[[ODD_DST]]
  tt.func public @discrete_pair(%indices: !tt.ptr<i32>, %src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %row_width = arith.constant dense<24> : tensor<4xi32>
    %out_width = arith.constant dense<16> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %one = arith.constant dense<1> : tensor<4x8xi32>
    %half = arith.constant dense<8> : tensor<4x8xi32>
    %ib = tt.splat %indices : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %rows = tt.load %ip : tensor<4x!tt.ptr<i32>>
    %row = arith.muli %rows, %row_width : tensor<4xi32>
    %col = arith.muli %c, %two : tensor<8xi32>
    %re = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %ce = tt.expand_dims %col {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rb = tt.broadcast %re : tensor<4x1xi32> -> tensor<4x8xi32>
    %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<4x8xi32>
    %offset = arith.addi %rb, %cb : tensor<4x8xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %even = tt.addptr %s, %offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %odd = tt.addptr %even, %one : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %x = tt.load %even : tensor<4x8x!tt.ptr<f32>>
    %y = tt.load %odd : tensor<4x8x!tt.ptr<f32>>
    %out_row = arith.muli %r, %out_width : tensor<4xi32>
    %ore = tt.expand_dims %out_row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %oce = tt.expand_dims %c {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %orb = tt.broadcast %ore : tensor<4x1xi32> -> tensor<4x8xi32>
    %ocb = tt.broadcast %oce : tensor<1x8xi32> -> tensor<4x8xi32>
    %out_offset = arith.addi %orb, %ocb : tensor<4x8xi32>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %out0 = tt.addptr %d, %out_offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %out1 = tt.addptr %out0, %half : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    tt.store %out0, %x : tensor<4x8x!tt.ptr<f32>>
    tt.store %out1, %y : tensor<4x8x!tt.ptr<f32>>
    tt.return
  }

  // The two loads cover only 16 bytes per row. Keep the indirect reads
  // when the widened destination rows would share a UB block.
  // OPT-LABEL: tt.func public @short_pair(
  // OSIMD: %[[SHORT:.*]] = tt.load {{.*}} : tensor<4x4x!tt.ptr<f32>>
  // OSIMD: tensor.extract_slice %[[SHORT]][0, 0] [4, 2] [1, 2]
  // OSIMD: tensor.extract_slice %[[SHORT]][0, 1] [4, 2] [1, 2]
  // OTEMPLATE-COUNT-2: tt.load {{.*}} : tensor<4x2x!tt.ptr<f32>>
  // OTEMPLATE-NOT: tensor.extract_slice
  // OPT-NOT: tt.load
  // OPT: tt.return
  // CHECK-LABEL: func.func @short_pair
  // SIMD: } {ExtractedLoadOrStore}
  // TEMPLATE-NOT: scf.for
  // TEMPLATE-COUNT-2: call @triton_indirect_load
  // CHECK-NOT: hivm.parallel_loop
  // CHECK: return
  tt.func public @short_pair(%src: !tt.ptr<f32>, %idx: tensor<4xi32>) -> (tensor<4x2xf32>, tensor<4x2xf32>) {
    %c = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %two = arith.constant dense<2> : tensor<2xi32>
    %col = arith.muli %c, %two : tensor<2xi32>
    %cols = tt.expand_dims %col {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %one = arith.constant dense<1> : tensor<4x2xi32>
    %r = tt.expand_dims %idx {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %rows = tt.broadcast %r : tensor<4x1xi32> -> tensor<4x2xi32>
    %steps = tt.broadcast %cols : tensor<1x2xi32> -> tensor<4x2xi32>
    %offset = arith.addi %rows, %steps : tensor<4x2xi32>
    %base = tt.splat %src : !tt.ptr<f32> -> tensor<4x2x!tt.ptr<f32>>
    %even = tt.addptr %base, %offset : tensor<4x2x!tt.ptr<f32>>, tensor<4x2xi32>
    %odd = tt.addptr %even, %one : tensor<4x2x!tt.ptr<f32>>, tensor<4x2xi32>
    %x = tt.load %even : tensor<4x2x!tt.ptr<f32>>
    %y = tt.load %odd : tensor<4x2x!tt.ptr<f32>>
    tt.return %x, %y : tensor<4x2xf32>, tensor<4x2xf32>
  }
}
