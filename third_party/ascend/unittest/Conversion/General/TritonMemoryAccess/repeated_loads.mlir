// RUN: triton-opt %s --triton-canonicalize-memory-access --verify-each -o %t.canon
// RUN: FileCheck %s --check-prefix=CANON --input-file=%t.canon
// RUN: triton-opt %t.canon --triton-canonicalize-memory-access --verify-each -o %t.replay
// RUN: diff %t.canon %t.replay
// RUN: triton-opt %s --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEM --implicit-check-not='!tt.ptr'

// Each lane addresses the same element. Preserve its dynamic displacement,
// cache policy and caller-supplied load attribute when reading it once.
// OPT-LABEL: tt.func @uniform_offset(
// OPT: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// CANON-LABEL: tt.func @uniform_offset(
// CANON: %[[P:.*]] = tt.addptr %arg0, {{.*}} : !tt.ptr<f32>, i64
// CANON: %[[VALUE:.*]] = tt.load %[[P]] cacheModifier = cg evictionPolicy = evict_first {test.keep} : !tt.ptr<f32>
// CANON: %[[TILE:.*]] = tt.splat %[[VALUE]] : f32 -> tensor<8xf32>
// CANON-NOT: tt.load
// CANON: tt.return %[[TILE]]
// MEM-LABEL: tt.func @uniform_offset(
// MEM-NOT: scf.for
// MEM: %[[VALUE:.*]] = memref.load
// MEM: tt.splat %[[VALUE]] : f32 -> tensor<8xf32>
// MEM-NOT: memref.load
// MEM: tt.return
tt.func @uniform_offset(%base: !tt.ptr<f32>, %shift: i32) -> tensor<8xf32> {
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %offsets = tt.splat %shift : i32 -> tensor<8xi32>
  %p = tt.addptr %bases, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %p cacheModifier = cg evictionPolicy = evict_first {test.keep} : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// Adding the row-invariant shift after broadcasting prevents the syntactic
// broadcast pattern from seeing the repeated first axis.
// OPT-LABEL: tt.func @repeated_rows(
// OPT: tt.load {{.*}} : tensor<4x8x!tt.ptr<i32>>
// CANON-LABEL: tt.func @repeated_rows(
// CANON: %[[SMALL:.*]] = tt.load {{.*}} : tensor<1x8x!tt.ptr<i32>>
// CANON: %[[TILE:.*]] = tt.broadcast %[[SMALL]] : tensor<1x8xi32> -> tensor<4x8xi32>
// CANON: tt.return %[[TILE]]
// MEM-LABEL: tt.func @repeated_rows(
// MEM: memref.reinterpret_cast %arg0 to offset: [{{.*}}], sizes: [1, 8]
// MEM: memref.copy
// MEM: tt.broadcast {{.*}} : tensor<1x8xi32> -> tensor<4x8xi32>
tt.func @repeated_rows(%base: !tt.ptr<i32>, %shift: i32) -> tensor<4x8xi32> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %row = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %values = tt.broadcast %row : tensor<1x8xi32> -> tensor<4x8xi32>
  %s = tt.splat %shift : i32 -> tensor<4x8xi32>
  %offsets = arith.addi %s, %values : tensor<4x8xi32>
  %bases = tt.splat %base : !tt.ptr<i32> -> tensor<4x8x!tt.ptr<i32>>
  %p = tt.addptr %bases, %offsets : tensor<4x8x!tt.ptr<i32>>, tensor<4x8xi32>
  %v = tt.load %p : tensor<4x8x!tt.ptr<i32>>
  tt.return %v : tensor<4x8xi32>
}

// A prior write through this root prevents both broadcast folding during
// optimization and scalarization during canonicalization.
// OPT-LABEL: tt.func @prior_write(
// OPT: tt.store
// OPT: tt.load {{.*}} : tensor<4x8x!tt.ptr<i32>>
// CANON-LABEL: tt.func @prior_write(
// CANON: tt.store
// CANON: tt.load {{.*}} : tensor<4x8x!tt.ptr<i32>>
tt.func @prior_write(%base: !tt.ptr<i32>, %data: i32) -> tensor<4x8xi32> {
  tt.store %base, %data : !tt.ptr<i32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %row = tt.expand_dims %i {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %b = tt.splat %base : !tt.ptr<i32> -> tensor<1x8x!tt.ptr<i32>>
  %ptrs = tt.addptr %b, %row : tensor<1x8x!tt.ptr<i32>>, tensor<1x8xi32>
  %p = tt.broadcast %ptrs : tensor<1x8x!tt.ptr<i32>> -> tensor<4x8x!tt.ptr<i32>>
  %v = tt.load %p : tensor<4x8x!tt.ptr<i32>>
  tt.return %v : tensor<4x8xi32>
}

// Masked lanes can suppress the entire access. Volatile reads preserve their
// multiplicity, and the runtime multiplier need not be zero.
// CANON-LABEL: tt.func @keep_reads(
// CANON: tt.load {{.*}}, %arg1, %arg2 : tensor<8x!tt.ptr<f32>>
// CANON: tt.load {{.*}} {isVolatile = true} : tensor<8x!tt.ptr<f32>>
// CANON: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// CANON: tt.return
tt.func @keep_reads(%base: !tt.ptr<f32>, %mask: tensor<8xi1>, %other: tensor<8xf32>, %stride: i32) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) {
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %a = tt.load %bases, %mask, %other : tensor<8x!tt.ptr<f32>>
  %b = tt.load %bases {isVolatile = true} : tensor<8x!tt.ptr<f32>>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %stride : i32 -> tensor<8xi32>
  %offset = arith.muli %s, %i : tensor<8xi32>
  %p = tt.addptr %bases, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %c = tt.load %p : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b, %c : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
}

// A tensor base can name a different allocation in every lane.
// CANON-LABEL: tt.func @different_bases(
// CANON: %[[VALUE:.*]] = tt.load %arg0 : tensor<8x!tt.ptr<f32>>
// CANON: tt.return %[[VALUE]]
tt.func @different_bases(%ptrs: tensor<8x!tt.ptr<f32>>) -> tensor<8xf32> {
  %value = tt.load %ptrs : tensor<8x!tt.ptr<f32>>
  tt.return %value : tensor<8xf32>
}
