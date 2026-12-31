// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --verify-each | FileCheck %s --implicit-check-not=tt.store --implicit-check-not=tensor.insert_slice
// RUN: triton-opt %s --triton-decompose-pointers '--triton-optimize-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --implicit-check-not=tt.store --implicit-check-not=tensor.insert_slice
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEM
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=MEM

// The first store has the higher address. The second pointer and value
// become available only after the first store. Keep the four-element gap
// between rows and use the lower origin for the wide view.
// CHECK-LABEL: tt.func @odd_first(
// CHECK: %[[V:.*]] = arith.negf %arg2
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2x16xf32>
// CHECK: %[[ODD:.*]] = tensor.insert_slice %arg1 into %[[EMPTY]][0, 1] [2, 8] [1, 2]
// CHECK: %[[PAIR:.*]] = tensor.insert_slice %[[V]] into %[[ODD]][0, 0] [2, 8] [1, 2]
// CHECK: tt.store {{.*}}, %[[PAIR]] cacheModifier = cg evictionPolicy = evict_first : tensor<2x16x!tt.ptr<f32>>
// CHECK: tt.return
// MEM-LABEL: tt.func @odd_first(
// MEM-NOT: scf.for
// MEM-DAG: %[[VIEW:.*]] = memref.reinterpret_cast %arg0 to offset: [0], sizes: [2, 16], strides: [20, 1]
// MEM-DAG: %[[PACK:.*]] = tensor.insert_slice {{.*}}[0, 0] [2, 8] [1, 2]
// MEM: bufferization.materialize_in_destination %[[PACK]] in writable %[[VIEW]]
// MEM-NOT: bufferization.materialize_in_destination
// MEM: tt.return
tt.func @odd_first(%dst: !tt.ptr<f32>, %a: tensor<2x8xf32>, %b: tensor<2x8xf32>) {
  %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %pitch = arith.constant dense<20> : tensor<2xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<2x8xi32>
  %rows = arith.muli %r, %pitch : tensor<2xi32>
  %cols = arith.muli %c, %two : tensor<8xi32>
  %re = tt.expand_dims %rows {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %ce = tt.expand_dims %cols {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %rb = tt.broadcast %re : tensor<2x1xi32> -> tensor<2x8xi32>
  %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<2x8xi32>
  %offset = arith.addi %rb, %cb : tensor<2x8xi32>
  %offset1 = arith.addi %offset, %one : tensor<2x8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<2x8x!tt.ptr<f32>>
  %odd = tt.addptr %base, %offset1 : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  tt.store %odd, %a cacheModifier = cg evictionPolicy = evict_first : tensor<2x8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  %v = arith.negf %b : tensor<2x8xf32>
  tt.store %even, %v cacheModifier = cg evictionPolicy = evict_first : tensor<2x8x!tt.ptr<f32>>
  tt.return
}

// Both pointers include the same trailing bias. Columns 0 and 1 are
// relative to 2*pid + 65, even though 65 itself is odd.
// CHECK-LABEL: tt.func @program_bias(
// CHECK: %[[LO:.*]] = tensor.insert_slice %arg1 into {{.*}}[0] [8] [2]
// CHECK: %[[BOTH:.*]] = tensor.insert_slice %arg2 into %[[LO]][1] [8] [2]
// CHECK: tt.store {{.*}}, %[[BOTH]] : tensor<16x!tt.ptr<f32>>
// CHECK: tt.return
// MEM-LABEL: tt.func @program_bias(
// MEM-DAG: %[[TWO:.*]] = arith.constant 2 : index
// MEM-DAG: %[[BIAS:.*]] = arith.constant 65 : index
// MEM: %[[PID:.*]] = tt.get_program_id x
// MEM: %[[ID:.*]] = arith.index_cast %[[PID]] : i32 to index
// MEM: %[[STEP:.*]] = arith.muli %[[ID]], %[[TWO]] : index
// MEM: %[[START:.*]] = arith.addi %[[STEP]], %[[BIAS]] : index
// MEM: %[[LINE:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[START]]], sizes: [16], strides: [1]
// MEM: bufferization.materialize_in_destination {{.*}} in writable %[[LINE]]
// MEM-NOT: bufferization.materialize_in_destination
// MEM: tt.return
tt.func @program_bias(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %b: tensor<8xf32>) {
  %pid = tt.get_program_id x : i32
  %p = tt.splat %pid : i32 -> tensor<8xi32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %bias = arith.constant dense<65> : tensor<8xi32>
  %index = arith.addi %p, %i : tensor<8xi32>
  %step = arith.muli %index, %two : tensor<8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %q = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %lo = tt.addptr %q, %bias : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %lo, %a : tensor<8x!tt.ptr<f32>>
  %q1 = tt.addptr %q, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %hi = tt.addptr %q1, %bias : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %hi, %b : tensor<8x!tt.ptr<f32>>
  tt.return
}

// Signed addptr increments are widened independently. The neighbor of
// +127 (i8) is +128 (i32), never -128 (i8).
// CHECK-LABEL: tt.func @narrow_increments(
// CHECK: tt.store {{.*}}, %arg2 : tensor<8x!tt.ptr<f32>>
// CHECK: %[[LEFT:.*]] = tensor.insert_slice %arg3 into {{.*}}[0] [8] [2]
// CHECK: %[[RIGHT:.*]] = tensor.insert_slice %arg4 into %[[LEFT]][1] [8] [2]
// CHECK: tt.store {{.*}}, %[[RIGHT]] : tensor<16x!tt.ptr<f32>>
// CHECK: tt.return
tt.func @narrow_increments(%dst: !tt.ptr<f32>, %origin: i32, %a: tensor<8xf32>, %b: tensor<8xf32>, %c: tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %negative = arith.constant dense<-128> : tensor<8xi8>
  %max = arith.constant dense<127> : tensor<8xi8>
  %next = arith.constant dense<128> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %root = tt.addptr %dst, %origin : !tt.ptr<f32>, i32
  %base = tt.splat %root : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %q = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %outside = tt.addptr %q, %negative : tensor<8x!tt.ptr<f32>>, tensor<8xi8>
  %lo = tt.addptr %q, %max : tensor<8x!tt.ptr<f32>>, tensor<8xi8>
  %hi = tt.addptr %q, %next : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %outside, %a : tensor<8x!tt.ptr<f32>>
  tt.store %lo, %b : tensor<8x!tt.ptr<f32>>
  tt.store %hi, %c : tensor<8x!tt.ptr<f32>>
  tt.return
}

// Each 2x8 stride-2 view is disjoint. A wide tile would write offset
// 15 twice. An unknown pitch can have the same overlap.
// CHECK-LABEL: tt.func @overlapping_rows(
// CHECK-COUNT-4: tt.store {{.*}} : tensor<2x8x!tt.ptr<f32>>
// CHECK: tt.return
// MEM-LABEL: tt.func @overlapping_rows(
// MEM-DAG: %[[E:.*]] = memref.reinterpret_cast %arg0 to offset: [0], sizes: [2, 8], strides: [15, 2]
// MEM-DAG: %[[O:.*]] = memref.reinterpret_cast %arg0 to offset: [1], sizes: [2, 8], strides: [15, 2]
// MEM: bufferization.materialize_in_destination %arg1 in writable %[[E]]
// MEM: bufferization.materialize_in_destination %arg2 in writable %[[O]]
// MEM: tt.return
tt.func @overlapping_rows(%dst: !tt.ptr<f32>, %a: tensor<2x8xf32>, %b: tensor<2x8xf32>, %n: i32) {
  %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %pitch = arith.constant dense<15> : tensor<2xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<2x8xi32>
  %rows = arith.muli %r, %pitch : tensor<2xi32>
  %cols = arith.muli %c, %two : tensor<8xi32>
  %re = tt.expand_dims %rows {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %ce = tt.expand_dims %cols {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %rb = tt.broadcast %re : tensor<2x1xi32> -> tensor<2x8xi32>
  %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<2x8xi32>
  %offset = arith.addi %rb, %cb : tensor<2x8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<2x8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  %odd = tt.addptr %even, %one : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  tt.store %even, %a : tensor<2x8x!tt.ptr<f32>>
  tt.store %odd, %b : tensor<2x8x!tt.ptr<f32>>
  %pitch2 = tt.splat %n : i32 -> tensor<2xi32>
  %rows2 = arith.muli %r, %pitch2 : tensor<2xi32>
  %re2 = tt.expand_dims %rows2 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %rb2 = tt.broadcast %re2 : tensor<2x1xi32> -> tensor<2x8xi32>
  %offset2 = arith.addi %rb2, %cb : tensor<2x8xi32>
  %even2 = tt.addptr %base, %offset2 : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  %odd2 = tt.addptr %even2, %one : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  tt.store %even2, %a : tensor<2x8x!tt.ptr<f32>>
  tt.store %odd2, %b : tensor<2x8x!tt.ptr<f32>>
  tt.return
}

// A load can observe the first write. A pure loop can run forever.
// The intervening scalar store must overwrite the first even element.
// CHECK-LABEL: tt.func @ordering(
// CHECK: tt.store {{.*}}, %arg1 : tensor<8x!tt.ptr<f32>>
// CHECK: %[[READ:.*]] = tt.load
// CHECK: tt.store {{.*}}, %[[READ]] : tensor<8x!tt.ptr<f32>>
// CHECK: scf.while
// CHECK: tt.store {{.*}}, %arg1 : tensor<8x!tt.ptr<f32>>
// CHECK: tt.store %arg0, %arg2 : !tt.ptr<f32>
// CHECK: tt.store {{.*}}, %[[READ]] : tensor<8x!tt.ptr<f32>>
// CHECK: tt.return
tt.func @ordering(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %v: f32, %start: i32, %limit: i32, %delta: i32) -> i32 {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %even, %a : tensor<8x!tt.ptr<f32>>
  %read = tt.load %even : tensor<8x!tt.ptr<f32>>
  tt.store %odd, %read : tensor<8x!tt.ptr<f32>>
  %end = scf.while (%iv = %start) : (i32) -> i32 {
    %more = arith.cmpi slt, %iv, %limit : i32
    scf.condition(%more) %iv : i32
  } do {
  ^bb0(%x: i32):
    %next = arith.addi %x, %delta : i32
    scf.yield %next : i32
  }
  tt.store %even, %a : tensor<8x!tt.ptr<f32>>
  tt.store %dst, %v : !tt.ptr<f32>
  tt.store %odd, %read : tensor<8x!tt.ptr<f32>>
  tt.return %end : i32
}

// A shared lane mask can still leave holes. Distinct policies and
// store annotations must stay attached to their own writes.
// CHECK-LABEL: tt.func @masked_and_annotated(
// CHECK-COUNT-2: tt.store {{.*}}, %arg2 : tensor<8x!tt.ptr<f32>>
// CHECK: tt.store {{.*}} cacheModifier = ca
// CHECK: tt.store {{.*}} cacheModifier = cg
// CHECK: tt.store {{.*}} cacheModifier = cg evictionPolicy = evict_last
// CHECK-COUNT-2: tt.store {{.*}}isVolatile = true
// CHECK: tt.return
tt.func @masked_and_annotated(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %mask: tensor<8xi1>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %even, %a, %mask : tensor<8x!tt.ptr<f32>>
  tt.store %odd, %a, %mask : tensor<8x!tt.ptr<f32>>
  tt.store %even, %a cacheModifier = ca : tensor<8x!tt.ptr<f32>>
  tt.store %odd, %a cacheModifier = cg : tensor<8x!tt.ptr<f32>>
  tt.store %even, %a cacheModifier = cg evictionPolicy = evict_last : tensor<8x!tt.ptr<f32>>
  tt.store %odd, %a {isVolatile = true} : tensor<8x!tt.ptr<f32>>
  tt.store %even, %a {isVolatile = true} : tensor<8x!tt.ptr<f32>>
  tt.return
}

// The first two writes can target different allocations. The last two
// address the same parity with a one-lane shift.
// CHECK-LABEL: tt.func @different_roots_and_offsets(
// CHECK-COUNT-3: tt.store {{.*}} : tensor<8x!tt.ptr<f32>>
// CHECK: tt.return
tt.func @different_roots_and_offsets(%dst: !tt.ptr<f32>, %other: !tt.ptr<f32>, %a: tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %base2 = tt.splat %other : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %q = tt.addptr %base2, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %q, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %shifted = tt.addptr %odd, %two : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %even, %a : tensor<8x!tt.ptr<f32>>
  tt.store %odd, %a : tensor<8x!tt.ptr<f32>>
  tt.store %shifted, %a : tensor<8x!tt.ptr<f32>>
  tt.return
}

// The even and odd lanes have independent bounds.
// CHECK-LABEL: tt.func @checked_views(
// CHECK-COUNT-2: tt.store {{.*}}boundaryCheck = array<i32: 0>
// CHECK: tt.return
tt.func @checked_views(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %n: i64, %m: i64) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i64
  %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
  %even = tt.make_tensor_ptr %dst, [%n], [%two], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
  %odd = tt.make_tensor_ptr %next, [%m], [%two], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
  tt.store %even, %a {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
  tt.store %odd, %a {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
  tt.return
}

// A read pair and a write pair use the same wide shape but opposite column
// orders. Keep the permutation even when both pairs are combined.
// CHECK-LABEL: tt.func @swap_interleaved_columns(
// CHECK-NOT: tt.load
// CHECK: %[[WIDE:.*]] = tt.load {{.*}} : tensor<16x!tt.ptr<f32>>
// CHECK: %[[HIGH:.*]] = tensor.extract_slice %[[WIDE]][1] [8] [2]
// CHECK: %[[LOW:.*]] = tensor.extract_slice %[[WIDE]][0] [8] [2]
// CHECK-NOT: tt.load
// CHECK: %[[FIRST:.*]] = tensor.insert_slice %[[HIGH]] into {{.*}}[0] [8] [2]
// CHECK: %[[PACKED:.*]] = tensor.insert_slice %[[LOW]] into %[[FIRST]][1] [8] [2]
// CHECK: tt.store {{.*}}, %[[PACKED]] : tensor<16x!tt.ptr<f32>>
// CHECK: tt.return
// MEM-LABEL: tt.func @swap_interleaved_columns(
// MEM: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16], strides: [1]
// MEM: memref.copy %[[SRC]],
// MEM-NOT: memref.copy
// MEM: %[[DST:.*]] = memref.reinterpret_cast %arg1 to offset: [0], sizes: [16], strides: [1]
// MEM: bufferization.materialize_in_destination {{.*}} in writable %[[DST]]
// MEM-NOT: bufferization.materialize_in_destination
// MEM: tt.return
tt.func @swap_interleaved_columns(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %offset = arith.muli %i, %two : tensor<8xi32>
  %in = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %out = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %src0 = tt.addptr %in, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %src1 = tt.addptr %src0, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %high = tt.load %src1 : tensor<8x!tt.ptr<f32>>
  %low = tt.load %src0 : tensor<8x!tt.ptr<f32>>
  %dst0 = tt.addptr %out, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %dst0, %high : tensor<8x!tt.ptr<f32>>
  %dst1 = tt.addptr %dst0, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %dst1, %low : tensor<8x!tt.ptr<f32>>
  tt.return
}
