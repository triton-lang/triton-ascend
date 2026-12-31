// RUN: triton-opt %s --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=MEM

// The second fallback is defined after the first read and uses its result.
// OPT-LABEL: tt.func @complementary(
// OPT: %[[PTR:.*]] = tt.addptr
// OPT: %[[DATA:.*]] = tt.load %[[PTR]] cacheModifier = cg evictionPolicy = evict_last : tensor<8x!tt.ptr<i32>>
// OPT: %[[A:.*]] = arith.select %arg1, %[[DATA]], %arg2
// OPT: %[[NOT:.*]] = arith.xori %arg1,
// OPT: %[[OTHER:.*]] = arith.addi %[[A]], %arg3
// OPT-NOT: tt.load
// OPT: %[[B:.*]] = arith.select %[[NOT]], %[[DATA]], %[[OTHER]]
// OPT: tt.return %[[A]], %[[B]]
// MEM-LABEL: tt.func @complementary(
// MEM: %[[VIEW:.*]] = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8], strides: [1]
// MEM: memref.copy %[[VIEW]], %[[BUF:[^ ]+]]
// MEM: %[[FULL:.*]] = bufferization.to_tensor %[[BUF]]
// MEM: arith.select %arg1, %[[FULL]], %arg2
// MEM-NOT: memref.copy
// MEM: arith.select {{.*}}, %[[FULL]],
// MEM: tt.return
tt.func @complementary(%src: !tt.ptr<i32>, %gate: tensor<8xi1>, %fill: tensor<8xi32>, %bias: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %ones = arith.constant dense<true> : tensor<8xi1>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %a = tt.load %ptr, %gate, %fill cacheModifier = cg evictionPolicy = evict_last : tensor<8x!tt.ptr<i32>>
  %inverse = arith.xori %gate, %ones : tensor<8xi1>
  %other = arith.addi %a, %bias : tensor<8xi32>
  %b = tt.load %ptr, %inverse, %other cacheModifier = cg evictionPolicy = evict_last : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b : tensor<8xi32>, tensor<8xi32>
}

// The union can be empty. For limit <= 0 neither source read accesses GM.
// OPT-LABEL: tt.func @bounded_union(
// OPT: %[[PTR:.*]] = tt.addptr
// OPT: %[[BOUND:.*]] = arith.cmpi slt
// OPT: %[[LEFT:.*]] = arith.andi %arg1, %[[BOUND]]
// OPT: %[[DATA:.*]] = tt.load %[[PTR]], %[[BOUND]] : tensor<8x!tt.ptr<i32>>
// OPT: %[[A:.*]] = arith.select %[[LEFT]], %[[DATA]], %arg3
// OPT: %[[RIGHT:.*]] = arith.andi %[[BOUND]],
// OPT-NOT: tt.load
// OPT: %[[B:.*]] = arith.select %[[RIGHT]], %[[DATA]], %arg4
// OPT: tt.return %[[A]], %[[B]]
// MEM-LABEL: tt.func @bounded_union(
// MEM: %[[LIMIT:.*]] = arith.index_cast %arg2 : i32 to index
// MEM: %[[START:.*]] = arith.maxsi %[[LIMIT]],
// MEM: %[[LEN:.*]] = arith.minsi %[[START]],
// MEM: %[[SRC:.*]] = memref.subview {{.*}}[0] [%[[LEN]]] [1]
// MEM: %[[DST:.*]] = memref.subview {{.*}}[0] [%[[LEN]]] [1]
// MEM: memref.copy %[[SRC]], %[[DST]]
// MEM-NOT: memref.copy
// MEM: tt.return
tt.func @bounded_union(%src: !tt.ptr<i32>, %gate: tensor<8xi1>, %limit: i32, %first: tensor<8xi32>, %second: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %ones = arith.constant dense<true> : tensor<8xi1>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %n = tt.splat %limit : i32 -> tensor<8xi32>
  %bounds = arith.cmpi slt, %i, %n : tensor<8xi32>
  %left = arith.andi %gate, %bounds : tensor<8xi1>
  %a = tt.load %ptr, %left, %first : tensor<8x!tt.ptr<i32>>
  %inverse = arith.xori %gate, %ones : tensor<8xi1>
  %right = arith.andi %bounds, %inverse : tensor<8xi1>
  %b = tt.load %ptr, %right, %second : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b : tensor<8xi32>, tensor<8xi32>
}

// An existing full read covers the masked lanes. Without an explicit other,
// use the same zero fallback as guarded lane loads.
// OPT-LABEL: tt.func @covered(
// OPT-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<8xi32>
// OPT-DAG: %[[RAW:.*]] = tt.load %{{[^, ]+}} : tensor<8x!tt.ptr<i32>>
// OPT-NOT: tt.load
// OPT: %[[MASKED:.*]] = arith.select %arg1, %[[RAW]], %[[ZERO]]
// OPT: tt.return %[[RAW]], %[[MASKED]]
tt.func @covered(%src: !tt.ptr<i32>, %gate: tensor<8xi1>) -> (tensor<8xi32>, tensor<8xi32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %raw = tt.load %ptr : tensor<8x!tt.ptr<i32>>
  %x = tt.load %ptr, %gate : tensor<8x!tt.ptr<i32>>
  tt.return %raw, %x : tensor<8xi32>, tensor<8xi32>
}

// MEM-LABEL: tt.func @all_inactive(
// MEM-NOT: memref.copy
// MEM-NOT: memref.load
// MEM-NOT: func.call
// MEM: tt.return %arg1 : tensor<8xi32>
tt.func @all_inactive(%src: !tt.ptr<i32>, %fill: tensor<8xi32>) -> tensor<8xi32> {
  %mask = arith.constant dense<false> : tensor<8xi1>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %x = tt.load %ptr, %mask, %fill : tensor<8x!tt.ptr<i32>>
  tt.return %x : tensor<8xi32>
}

// Neither contiguity nor the existence of another masked read proves that
// the inactive addresses are valid.
// OPT-LABEL: tt.func @uncovered_lanes(
// OPT: %[[P:.*]] = tt.addptr
// OPT: tt.load %[[P]], %arg1, %arg3
// OPT: tt.load %[[P]], %arg2, %arg3
// OPT: tt.return
tt.func @uncovered_lanes(%src: !tt.ptr<i32>, %m: tensor<8xi1>, %n: tensor<8xi1>, %fill: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %a = tt.load %ptr, %m, %fill : tensor<8x!tt.ptr<i32>>
  %b = tt.load %ptr, %n, %fill : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b : tensor<8xi32>, tensor<8xi32>
}

// Neither neighbor can reuse the middle read. The left input has a
// different base, and the right input has a different cache policy.
// OPT-LABEL: tt.func @incompatible_reads(
// OPT: tt.load %{{[^, ]+}}, %arg2
// OPT: tt.load %[[P:[^, ]+]] : tensor<8x!tt.ptr<i32>>
// OPT: tt.load %[[P]], %arg2 cacheModifier = cg
tt.func @incompatible_reads(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %m: tensor<8xi1>) -> (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %x = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %y = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %p = tt.addptr %x, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %q = tt.addptr %y, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %a = tt.load %p, %m : tensor<8x!tt.ptr<i32>>
  %b = tt.load %q : tensor<8x!tt.ptr<i32>>
  %c = tt.load %q, %m cacheModifier = cg : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b, %c : tensor<8xi32>, tensor<8xi32>, tensor<8xi32>
}

// OPT-LABEL: tt.func @volatile_read(
// OPT: %[[P:.*]] = tt.addptr
// OPT: tt.load %[[P]], %arg1
// OPT: tt.load %[[P]] {isVolatile = true}
tt.func @volatile_read(%src: !tt.ptr<i32>, %m: tensor<8xi1>) -> (tensor<8xi32>, tensor<8xi32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %a = tt.load %ptr, %m : tensor<8x!tt.ptr<i32>>
  %b = tt.load %ptr {isVolatile = true} : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b : tensor<8xi32>, tensor<8xi32>
}

// The same-root store precedes both reads, so only inferred volatility
// prevents sharing them.
// OPT-LABEL: tt.func @inferred_volatile(
// OPT: %[[P:.*]] = tt.addptr
// OPT: tt.store %[[P]],
// OPT: tt.load %[[P]], %arg1
// OPT: tt.load %[[P]] :
tt.func @inferred_volatile(%src: !tt.ptr<i32>, %m: tensor<8xi1>, %v: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  tt.store %ptr, %v : tensor<8x!tt.ptr<i32>>
  %a = tt.load %ptr, %m : tensor<8x!tt.ptr<i32>>
  %b = tt.load %ptr : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b : tensor<8xi32>, tensor<8xi32>
}

// A write through a different argument could alias the second read.
// OPT-LABEL: tt.func @intervening_write(
// OPT: %[[P:.*]] = tt.addptr
// OPT: tt.load %[[P]], %arg2
// OPT: tt.store
// OPT: tt.load %[[P]] :
tt.func @intervening_write(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %m: tensor<8xi1>, %v: i32) -> (tensor<8xi32>, tensor<8xi32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %a = tt.load %ptr, %m : tensor<8x!tt.ptr<i32>>
  tt.store %dst, %v : !tt.ptr<i32>
  %b = tt.load %ptr : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b : tensor<8xi32>, tensor<8xi32>
}

// A zero step can keep the full read unreachable.
// OPT-LABEL: tt.func @intervening_loop(
// OPT: %[[P:.*]] = tt.addptr
// OPT: tt.load %[[P]], %arg1
// OPT: scf.while
// OPT: tt.load %[[P]] :
tt.func @intervening_loop(%src: !tt.ptr<i32>, %m: tensor<8xi1>, %start: i32, %end: i32, %step: i32) -> (tensor<8xi32>, tensor<8xi32>, i32) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %a = tt.load %ptr, %m : tensor<8x!tt.ptr<i32>>
  %final = scf.while (%iv = %start) : (i32) -> i32 {
    %more = arith.cmpi slt, %iv, %end : i32
    scf.condition(%more) %iv : i32
  } do {
  ^bb0(%x: i32):
    %next = arith.addi %x, %step : i32
    scf.yield %next : i32
  }
  %b = tt.load %ptr : tensor<8x!tt.ptr<i32>>
  tt.return %a, %b, %final : tensor<8xi32>, tensor<8xi32>, i32
}
