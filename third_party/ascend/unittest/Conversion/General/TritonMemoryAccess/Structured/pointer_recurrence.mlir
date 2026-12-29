// RUN: triton-opt %s --triton-decompose-pointers --verify-each | FileCheck %s --check-prefix=DECOMP
// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --verify-each | FileCheck %s

// The stride changes on each iteration. A fully structured recurrence only
// needs the scalar origin and stride, even with a nonuniform increment.
// DECOMP-LABEL: tt.func public @varying_stride
// DECOMP: scf.for {{.*}} iter_args({{.*}}) -> (index, index)
// DECOMP: scf.yield {{.*}} : index, index
// DECOMP: tt.load
// CHECK-LABEL: tt.func public @varying_stride
// CHECK: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: %[[FINAL:.*]] = scf.for {{.*}} iter_args(%[[P:[^ ]+]] = %[[ONE]]) -> (index)
// CHECK: %[[INC:.*]] = arith.addi %[[P]], %[[ONE]] : index
// CHECK: scf.yield %[[INC]] : index
// CHECK: arith.index_cast %[[FINAL]] : index to i64
// CHECK: tt.load
tt.func public @varying_stride(%src: !tt.ptr<f32>, %n: index) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %b = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %p = tt.addptr %b, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %result = scf.for %i = %c0 to %n step %c1 iter_args(%arg = %p) -> (tensor<16x!tt.ptr<f32>>) {
    %next = tt.addptr %arg, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    scf.yield %next : tensor<16x!tt.ptr<f32>>
  }
  %v = tt.load %result : tensor<16x!tt.ptr<f32>>
  tt.return %v : tensor<16xf32>
}

// Moving the 8-element axis last would introduce a transpose and copy
// 16-byte rows for each iteration of this uniform pointer recurrence.
// CHECK-LABEL: tt.func public @short_row_recurrence
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (index)
// CHECK-NOT: tt.trans
// CHECK: tt.store {{.*}} : tensor<8x64x!tt.ptr<bf16>>
// CHECK: scf.yield {{.*}} : index
tt.func public @short_row_recurrence(%dst: !tt.ptr<bf16>, %n: index, %v: tensor<8x64xbf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %step = arith.constant dense<512> : tensor<8x64xi32>
  %s = arith.constant dense<8> : tensor<64xi32>
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %c = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %pitch = arith.muli %c, %s : tensor<64xi32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %col = tt.expand_dims %pitch {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %rows = tt.broadcast %row : tensor<8x1xi32> -> tensor<8x64xi32>
  %cols = tt.broadcast %col : tensor<1x64xi32> -> tensor<8x64xi32>
  %offset = arith.addi %cols, %rows : tensor<8x64xi32>
  %base = tt.splat %dst : !tt.ptr<bf16> -> tensor<8x64x!tt.ptr<bf16>>
  %p = tt.addptr %base, %offset : tensor<8x64x!tt.ptr<bf16>>, tensor<8x64xi32>
  %result = scf.for %i = %c0 to %n step %c1 iter_args(%arg = %p) -> (tensor<8x64x!tt.ptr<bf16>>) {
    tt.store %arg, %v : tensor<8x64x!tt.ptr<bf16>>
    %next = tt.addptr %arg, %step : tensor<8x64x!tt.ptr<bf16>>, tensor<8x64xi32>
    scf.yield %next : tensor<8x64x!tt.ptr<bf16>>
  }
  tt.return
}

// Keep irregular initial offsets outside the loop even when the update is
// the sum of two uniform tensors.
// CHECK-LABEL: tt.func public @compound_uniform_step
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (index)
// CHECK: scf.yield {{.*}} : index
// CHECK: arith.addi {{.*}} : tensor<16xi64>
// CHECK: tt.load
tt.func public @compound_uniform_step(%p: !tt.ptr<f32>, %base: tensor<16xi32>, %n: index, %k: i32, %l: i32) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %init = tt.addptr %b, %base : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %x = tt.splat %k : i32 -> tensor<16xi32>
  %y = tt.splat %l : i32 -> tensor<16xi32>
  %z = arith.addi %x, %y : tensor<16xi32>
  %end = scf.for %i = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<16x!tt.ptr<f32>>) {
    %next = tt.addptr %arg, %z : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    scf.yield %next : tensor<16x!tt.ptr<f32>>
  }
  %v = tt.load %end : tensor<16x!tt.ptr<f32>>
  tt.return %v : tensor<16xf32>
}
