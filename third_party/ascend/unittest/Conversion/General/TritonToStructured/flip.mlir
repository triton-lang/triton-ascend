// RUN: triton-opt '--triton-to-structured' --split-input-file --verify-each %s | FileCheck %s --check-prefix=STRUCT
// RUN: triton-opt '--triton-to-structured' '--triton-to-unstructure' '--triton-to-hivm' '--triton-to-hfusion' '--triton-to-llvm' --split-input-file --verify-each %s | FileCheck %s --check-prefix=SURVIVE

// `tl.flip` arrives as a bit-reversal idiom: reshape the 2^k dim into k
// trailing 2s, then reduce-xor / expand_dims / broadcast / xori over each new
// axis, then reshape back. Rewrite the whole chain to the native ascend.flip
// before later passes see the inflated rank. hivm.vflip only flips the
// innermost dim, so leading-dim flips must keep the bit-reversal form.
// Non-integer element types are wrapped in a to(int)/to(dtype) bitcast
// round-trip; the pattern absorbs same-type round trips when the original
// element type is supported by hivm.vflip, and otherwise keeps the bitcasts
// while flipping the supported integer representation.

// STRUCT-LABEL: tt.func @flip_1d_i32(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xi32>) -> tensor<8xi32> {
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT-NOT: tt.bitcast
// STRUCT: %[[FLIP:.*]] = ascend.flip %[[ARG]], 0 : tensor<8xi32> -> tensor<8xi32>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT-NOT: tt.bitcast
// STRUCT: tt.return %[[FLIP]] : tensor<8xi32>
tt.func @flip_1d_i32(%x: tensor<8xi32>) -> tensor<8xi32> {
  %split = tt.reshape %x : tensor<8xi32> -> tensor<2x2x2xi32>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %z0 = arith.xori %a0, %b0 : i32
    tt.reduce.return %z0 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z1 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z1 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi32>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i32, %b2: i32):
    %z2 = arith.xori %a2, %b2 : i32
    tt.reduce.return %z2 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi32>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi32> -> tensor<8xi32>
  tt.return %collapse : tensor<8xi32>
}

// -----

// The flip is built on the pre-bitcast element type, so both the leading
// bitcast and the trailing bitcast disappear.
// STRUCT-LABEL: tt.func @flip_1d_f32_bitcast(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xf32>) -> tensor<8xf32> {
// STRUCT-NOT: tt.bitcast
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[FLIP:.*]] = ascend.flip %[[ARG]], 0 : tensor<8xf32> -> tensor<8xf32>
// STRUCT-NOT: tt.bitcast
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: tt.return %[[FLIP]] : tensor<8xf32>
tt.func @flip_1d_f32_bitcast(%x: tensor<8xf32>) -> tensor<8xf32> {
  %xi = tt.bitcast %x : tensor<8xf32> -> tensor<8xi32>
  %split = tt.reshape %xi : tensor<8xi32> -> tensor<2x2x2xi32>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %z0 = arith.xori %a0, %b0 : i32
    tt.reduce.return %z0 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z1 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z1 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi32>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i32, %b2: i32):
    %z2 = arith.xori %a2, %b2 : i32
    tt.reduce.return %z2 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi32>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi32> -> tensor<8xi32>
  %out = tt.bitcast %collapse : tensor<8xi32> -> tensor<8xf32>
  tt.return %out : tensor<8xf32>
}

// -----

// Leading-dim flip: hivm.vflip is last-dim only, so the idiom must stay.
// STRUCT-LABEL: tt.func @flip_2d_leading_dim
// STRUCT-NOT: ascend.flip
// STRUCT: tt.reduce
// STRUCT-NOT: ascend.flip
tt.func @flip_2d_leading_dim(%x: tensor<4x8xi32>) -> tensor<4x8xi32> {
  %split = tt.reshape %x : tensor<4x8xi32> -> tensor<2x2x8xi32>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %z0 = arith.xori %a0, %b0 : i32
    tt.reduce.return %z0 : i32
  }) : (tensor<2x2x8xi32>) -> tensor<2x8xi32>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x8xi32> -> tensor<1x2x8xi32>
  %ba0 = tt.broadcast %e0 : tensor<1x2x8xi32> -> tensor<2x2x8xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x8xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z1 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z1 : i32
  }) : (tensor<2x2x8xi32>) -> tensor<2x8xi32>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x8xi32> -> tensor<2x1x8xi32>
  %ba1 = tt.broadcast %e1 : tensor<2x1x8xi32> -> tensor<2x2x8xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x8xi32>
  %collapse = tt.reshape %xor1 : tensor<2x2x8xi32> -> tensor<4x8xi32>
  tt.return %collapse : tensor<4x8xi32>
}

// -----

// Mismatched leading/trailing bitcasts (bf16 -> i16 -> flip -> f16) must not
// be absorbed; flip stays on i16 and both bitcasts are preserved.
// STRUCT-LABEL: tt.func @flip_1d_mismatched_bitcast(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xbf16>) -> tensor<8xf16> {
// STRUCT: %[[XI:.*]] = tt.bitcast %[[ARG]] : tensor<8xbf16> -> tensor<8xi16>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[FLIP:.*]] = ascend.flip %[[XI]], 0 : tensor<8xi16> -> tensor<8xi16>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[OUT:.*]] = tt.bitcast %[[FLIP]] : tensor<8xi16> -> tensor<8xf16>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: tt.return %[[OUT]] : tensor<8xf16>
tt.func @flip_1d_mismatched_bitcast(%x: tensor<8xbf16>) -> tensor<8xf16> {
  %xi = tt.bitcast %x : tensor<8xbf16> -> tensor<8xi16>
  %split = tt.reshape %xi : tensor<8xi16> -> tensor<2x2x2xi16>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i16, %b0: i16):
    %z0 = arith.xori %a0, %b0 : i16
    tt.reduce.return %z0 : i16
  }) : (tensor<2x2x2xi16>) -> tensor<2x2xi16>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi16> -> tensor<1x2x2xi16>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi16> -> tensor<2x2x2xi16>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi16>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i16, %b1: i16):
    %z1 = arith.xori %a1, %b1 : i16
    tt.reduce.return %z1 : i16
  }) : (tensor<2x2x2xi16>) -> tensor<2x2xi16>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi16> -> tensor<2x1x2xi16>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi16> -> tensor<2x2x2xi16>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi16>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i16, %b2: i16):
    %z2 = arith.xori %a2, %b2 : i16
    tt.reduce.return %z2 : i16
  }) : (tensor<2x2x2xi16>) -> tensor<2x2xi16>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi16> -> tensor<2x2x1xi16>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi16> -> tensor<2x2x2xi16>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi16>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi16> -> tensor<8xi16>
  %out = tt.bitcast %collapse : tensor<8xi16> -> tensor<8xf16>
  tt.return %out : tensor<8xf16>
}

// -----

// Leading bitcast shared with another live user must not be erased when the
// flip absorbs the bitcast pair.
// STRUCT-LABEL: tt.func @flip_1d_shared_src_bitcast(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xi32>) {
// STRUCT: %[[XI:.*]] = tt.bitcast %[[ARG]] : tensor<8xf32> -> tensor<8xi32>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[FLIP:.*]] = ascend.flip %[[ARG]], 0 : tensor<8xf32> -> tensor<8xf32>
// STRUCT-NOT: tt.bitcast
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: tt.return %[[FLIP]], %[[XI]] : tensor<8xf32>, tensor<8xi32>
tt.func @flip_1d_shared_src_bitcast(%x: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xi32>) {
  %xi = tt.bitcast %x : tensor<8xf32> -> tensor<8xi32>
  %split = tt.reshape %xi : tensor<8xi32> -> tensor<2x2x2xi32>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %z0 = arith.xori %a0, %b0 : i32
    tt.reduce.return %z0 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z1 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z1 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi32>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i32, %b2: i32):
    %z2 = arith.xori %a2, %b2 : i32
    tt.reduce.return %z2 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi32>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi32> -> tensor<8xi32>
  %out = tt.bitcast %collapse : tensor<8xi32> -> tensor<8xf32>
  tt.return %out, %xi : tensor<8xf32>, tensor<8xi32>
}

// -----

// f64 is not supported by hivm.vflip; do not absorb the f64 <-> i64 bitcast
// pair, keeping both bitcasts and emitting ascend.flip on i64.
// STRUCT-LABEL: tt.func @flip_1d_f64_bitcast(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xf64>) -> tensor<8xf64> {
// STRUCT: %[[XI:.*]] = tt.bitcast %[[ARG]] : tensor<8xf64> -> tensor<8xi64>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[FLIP:.*]] = ascend.flip %[[XI]], 0 : tensor<8xi64> -> tensor<8xi64>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[OUT:.*]] = tt.bitcast %[[FLIP]] : tensor<8xi64> -> tensor<8xf64>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: tt.return %[[OUT]] : tensor<8xf64>
tt.func @flip_1d_f64_bitcast(%x: tensor<8xf64>) -> tensor<8xf64> {
  %xi = tt.bitcast %x : tensor<8xf64> -> tensor<8xi64>
  %split = tt.reshape %xi : tensor<8xi64> -> tensor<2x2x2xi64>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i64, %b0: i64):
    %z0 = arith.xori %a0, %b0 : i64
    tt.reduce.return %z0 : i64
  }) : (tensor<2x2x2xi64>) -> tensor<2x2xi64>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi64> -> tensor<1x2x2xi64>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi64> -> tensor<2x2x2xi64>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi64>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i64, %b1: i64):
    %z1 = arith.xori %a1, %b1 : i64
    tt.reduce.return %z1 : i64
  }) : (tensor<2x2x2xi64>) -> tensor<2x2xi64>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi64> -> tensor<2x1x2xi64>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi64> -> tensor<2x2x2xi64>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi64>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i64, %b2: i64):
    %z2 = arith.xori %a2, %b2 : i64
    tt.reduce.return %z2 : i64
  }) : (tensor<2x2x2xi64>) -> tensor<2x2xi64>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi64> -> tensor<2x2x1xi64>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi64> -> tensor<2x2x2xi64>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi64>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi64> -> tensor<8xi64>
  %out = tt.bitcast %collapse : tensor<8xi64> -> tensor<8xf64>
  tt.return %out : tensor<8xf64>
}

// -----

// fp8 is not supported by hivm.vflip; do not absorb the f8E4M3FN <-> i8 bitcast
// pair, keeping both bitcasts and emitting ascend.flip on i8.
// STRUCT-LABEL: tt.func @flip_1d_fp8_bitcast(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xf8E4M3FN>) -> tensor<8xf8E4M3FN> {
// STRUCT: %[[XI:.*]] = tt.bitcast %[[ARG]] : tensor<8xf8E4M3FN> -> tensor<8xi8>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[FLIP:.*]] = ascend.flip %[[XI]], 0 : tensor<8xi8> -> tensor<8xi8>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: %[[OUT:.*]] = tt.bitcast %[[FLIP]] : tensor<8xi8> -> tensor<8xf8E4M3FN>
// STRUCT-NOT: tt.reduce
// STRUCT-NOT: tt.reshape
// STRUCT: tt.return %[[OUT]] : tensor<8xf8E4M3FN>
tt.func @flip_1d_fp8_bitcast(%x: tensor<8xf8E4M3FN>) -> tensor<8xf8E4M3FN> {
  %xi = tt.bitcast %x : tensor<8xf8E4M3FN> -> tensor<8xi8>
  %split = tt.reshape %xi : tensor<8xi8> -> tensor<2x2x2xi8>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i8, %b0: i8):
    %z0 = arith.xori %a0, %b0 : i8
    tt.reduce.return %z0 : i8
  }) : (tensor<2x2x2xi8>) -> tensor<2x2xi8>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi8> -> tensor<1x2x2xi8>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi8> -> tensor<2x2x2xi8>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi8>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i8, %b1: i8):
    %z1 = arith.xori %a1, %b1 : i8
    tt.reduce.return %z1 : i8
  }) : (tensor<2x2x2xi8>) -> tensor<2x2xi8>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi8> -> tensor<2x1x2xi8>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi8> -> tensor<2x2x2xi8>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi8>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i8, %b2: i8):
    %z2 = arith.xori %a2, %b2 : i8
    tt.reduce.return %z2 : i8
  }) : (tensor<2x2x2xi8>) -> tensor<2x2xi8>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi8> -> tensor<2x2x1xi8>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi8> -> tensor<2x2x2xi8>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi8>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi8> -> tensor<8xi8>
  %out = tt.bitcast %collapse : tensor<8xi8> -> tensor<8xf8E4M3FN>
  tt.return %out : tensor<8xf8E4M3FN>
}

// -----

// Unsupported element types at the match gate (e.g. i4) must not be rewritten
// to ascend.flip.
// STRUCT-LABEL: tt.func @flip_1d_i4_unsupported_no_rewrite(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xi4>) -> tensor<8xi4> {
// STRUCT-NOT: ascend.flip
// STRUCT: tt.reduce
// STRUCT-NOT: ascend.flip
// STRUCT: tt.return {{.*}} : tensor<8xi4>
tt.func @flip_1d_i4_unsupported_no_rewrite(%x: tensor<8xi4>) -> tensor<8xi4> {
  %split = tt.reshape %x : tensor<8xi4> -> tensor<2x2x2xi4>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i4, %b0: i4):
    %z0 = arith.xori %a0, %b0 : i4
    tt.reduce.return %z0 : i4
  }) : (tensor<2x2x2xi4>) -> tensor<2x2xi4>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi4> -> tensor<1x2x2xi4>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi4> -> tensor<2x2x2xi4>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi4>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i4, %b1: i4):
    %z1 = arith.xori %a1, %b1 : i4
    tt.reduce.return %z1 : i4
  }) : (tensor<2x2x2xi4>) -> tensor<2x2xi4>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi4> -> tensor<2x1x2xi4>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi4> -> tensor<2x2x2xi4>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi4>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i4, %b2: i4):
    %z2 = arith.xori %a2, %b2 : i4
    tt.reduce.return %z2 : i4
  }) : (tensor<2x2x2xi4>) -> tensor<2x2xi4>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi4> -> tensor<2x2x1xi4>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi4> -> tensor<2x2x2xi4>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi4>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi4> -> tensor<8xi4>
  tt.return %collapse : tensor<8xi4>
}

// -----

// Variadic / multi-result reductions whose result zero does not exclusively
// reduce the candidate tensor must not match the bit-reversal idiom.
// STRUCT-LABEL: tt.func @flip_1d_multi_result_reduce_no_rewrite(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xi32>, %[[OTHER:.*]]: tensor<2x2x2xi32>) -> (tensor<8xi32>, tensor<2x2xi32>) {
// STRUCT-NOT: ascend.flip
// STRUCT: tt.reduce
// STRUCT-NOT: ascend.flip
// STRUCT: tt.return {{.*}} : tensor<8xi32>, tensor<2x2xi32>
tt.func @flip_1d_multi_result_reduce_no_rewrite(%x: tensor<8xi32>, %other: tensor<2x2x2xi32>) -> (tensor<8xi32>, tensor<2x2xi32>) {
  %split = tt.reshape %x : tensor<8xi32> -> tensor<2x2x2xi32>
  %pair:2 = "tt.reduce"(%other, %split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32, %c0: i32, %d0: i32):
    %z0 = arith.xori %a0, %c0 : i32
    %z1 = arith.xori %b0, %d0 : i32
    tt.reduce.return %z0, %z1 : i32, i32
  }) : (tensor<2x2x2xi32>, tensor<2x2x2xi32>) -> (tensor<2x2xi32>, tensor<2x2xi32>)
  %e0 = tt.expand_dims %pair#0 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z2 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z2 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi32>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i32, %b2: i32):
    %z3 = arith.xori %a2, %b2 : i32
    tt.reduce.return %z3 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi32>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi32> -> tensor<8xi32>
  tt.return %collapse, %pair#1 : tensor<8xi32>, tensor<2x2xi32>
}

// -----

// A passthrough reduction body with no arith.xori combiner must not match.
// STRUCT-LABEL: tt.func @flip_1d_passthrough_reduce_no_rewrite(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8xi32>) -> tensor<8xi32> {
// STRUCT-NOT: ascend.flip
// STRUCT: tt.reduce
// STRUCT-NOT: ascend.flip
// STRUCT: tt.return {{.*}} : tensor<8xi32>
tt.func @flip_1d_passthrough_reduce_no_rewrite(%x: tensor<8xi32>) -> tensor<8xi32> {
  %split = tt.reshape %x : tensor<8xi32> -> tensor<2x2x2xi32>
  %r0 = "tt.reduce"(%split) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    tt.reduce.return %a0 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e0 = tt.expand_dims %r0 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
  %ba0 = tt.broadcast %e0 : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<2x2x2xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 1 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z1 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z1 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e1 = tt.expand_dims %r1 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
  %ba1 = tt.broadcast %e1 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<2x2x2xi32>
  %r2 = "tt.reduce"(%xor1) <{axis = 2 : i32}> ({
  ^bb0(%a2: i32, %b2: i32):
    %z2 = arith.xori %a2, %b2 : i32
    tt.reduce.return %z2 : i32
  }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
  %e2 = tt.expand_dims %r2 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
  %ba2 = tt.broadcast %e2 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
  %xor2 = arith.xori %xor1, %ba2 : tensor<2x2x2xi32>
  %collapse = tt.reshape %xor2 : tensor<2x2x2xi32> -> tensor<8xi32>
  tt.return %collapse : tensor<8xi32>
}

// -----

// Reshapes that split a dimension other than the innermost dim (here dim 0 ->
// [4, 2] and dim 1 -> [2, 2]) must not align/map flipDim onto wrong expanded
// axes.
// STRUCT-LABEL: tt.func @flip_1d_multi_expanded_dim_no_rewrite(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8x4xi32>) -> tensor<8x4xi32> {
// STRUCT-NOT: ascend.flip
// STRUCT: tt.reduce
// STRUCT-NOT: ascend.flip
// STRUCT: tt.return {{.*}} : tensor<8x4xi32>
tt.func @flip_1d_multi_expanded_dim_no_rewrite(%x: tensor<8x4xi32>) -> tensor<8x4xi32> {
  %split = tt.reshape %x : tensor<8x4xi32> -> tensor<4x2x2x2xi32>
  %r0 = "tt.reduce"(%split) <{axis = 1 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %z0 = arith.xori %a0, %b0 : i32
    tt.reduce.return %z0 : i32
  }) : (tensor<4x2x2x2xi32>) -> tensor<4x2x2xi32>
  %e0 = tt.expand_dims %r0 {axis = 1 : i32} : tensor<4x2x2xi32> -> tensor<4x1x2x2xi32>
  %ba0 = tt.broadcast %e0 : tensor<4x1x2x2xi32> -> tensor<4x2x2x2xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<4x2x2x2xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 2 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z1 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z1 : i32
  }) : (tensor<4x2x2x2xi32>) -> tensor<4x2x2xi32>
  %e1 = tt.expand_dims %r1 {axis = 2 : i32} : tensor<4x2x2xi32> -> tensor<4x2x1x2xi32>
  %ba1 = tt.broadcast %e1 : tensor<4x2x1x2xi32> -> tensor<4x2x2x2xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<4x2x2x2xi32>
  %collapse = tt.reshape %xor1 : tensor<4x2x2x2xi32> -> tensor<8x4xi32>
  tt.return %collapse : tensor<8x4xi32>
}

// -----

// Same multi-expanded-dim geometry with an additional live passthrough
// reduction on axis 1: must preserve both reductions and emit no ascend.flip.
// STRUCT-LABEL: tt.func @flip_1d_multi_expanded_shared_passthrough_no_rewrite(
// STRUCT-SAME:    %[[ARG:.*]]: tensor<8x4xi32>) -> (tensor<8x4xi32>, tensor<4x2x2xi32>) {
// STRUCT-NOT: ascend.flip
// STRUCT: tt.reduce
// STRUCT-NOT: ascend.flip
// STRUCT: tt.return {{.*}} : tensor<8x4xi32>, tensor<4x2x2xi32>
tt.func @flip_1d_multi_expanded_shared_passthrough_no_rewrite(%x: tensor<8x4xi32>) -> (tensor<8x4xi32>, tensor<4x2x2xi32>) {
  %split = tt.reshape %x : tensor<8x4xi32> -> tensor<4x2x2x2xi32>
  %pass = "tt.reduce"(%split) <{axis = 1 : i32}> ({
  ^bb0(%pa: i32, %pb: i32):
    tt.reduce.return %pa : i32
  }) : (tensor<4x2x2x2xi32>) -> tensor<4x2x2xi32>
  %r0 = "tt.reduce"(%split) <{axis = 1 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %z0 = arith.xori %a0, %b0 : i32
    tt.reduce.return %z0 : i32
  }) : (tensor<4x2x2x2xi32>) -> tensor<4x2x2xi32>
  %e0 = tt.expand_dims %r0 {axis = 1 : i32} : tensor<4x2x2xi32> -> tensor<4x1x2x2xi32>
  %ba0 = tt.broadcast %e0 : tensor<4x1x2x2xi32> -> tensor<4x2x2x2xi32>
  %xor0 = arith.xori %split, %ba0 : tensor<4x2x2x2xi32>
  %r1 = "tt.reduce"(%xor0) <{axis = 2 : i32}> ({
  ^bb0(%a1: i32, %b1: i32):
    %z1 = arith.xori %a1, %b1 : i32
    tt.reduce.return %z1 : i32
  }) : (tensor<4x2x2x2xi32>) -> tensor<4x2x2xi32>
  %e1 = tt.expand_dims %r1 {axis = 2 : i32} : tensor<4x2x2xi32> -> tensor<4x2x1x2xi32>
  %ba1 = tt.broadcast %e1 : tensor<4x2x1x2xi32> -> tensor<4x2x2x2xi32>
  %xor1 = arith.xori %xor0, %ba1 : tensor<4x2x2x2xi32>
  %collapse = tt.reshape %xor1 : tensor<4x2x2x2xi32> -> tensor<8x4xi32>
  tt.return %collapse, %pass : tensor<8x4xi32>, tensor<4x2x2xi32>
}

// -----

// Every rewritten function must carry ascend.flip across the passes between
// triton-to-structured and triton-to-linalg.
// SURVIVE-LABEL: tt.func @flip_1d_i32
// SURVIVE: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_f32_bitcast
// SURVIVE: ascend.flip
// SURVIVE-LABEL: tt.func @flip_2d_leading_dim
// SURVIVE-NOT: ascend.flip
// SURVIVE: tt.reduce
// SURVIVE-NOT: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_mismatched_bitcast
// SURVIVE: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_shared_src_bitcast
// SURVIVE: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_f64_bitcast
// SURVIVE: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_fp8_bitcast
// SURVIVE: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_i4_unsupported_no_rewrite
// SURVIVE-NOT: ascend.flip
// SURVIVE: tt.reduce
// SURVIVE-NOT: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_multi_result_reduce_no_rewrite
// SURVIVE-NOT: ascend.flip
// SURVIVE: tt.reduce
// SURVIVE-NOT: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_passthrough_reduce_no_rewrite
// SURVIVE-NOT: ascend.flip
// SURVIVE: tt.reduce
// SURVIVE-NOT: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_multi_expanded_dim_no_rewrite
// SURVIVE-NOT: ascend.flip
// SURVIVE: tt.reduce
// SURVIVE-NOT: ascend.flip
// SURVIVE-LABEL: tt.func @flip_1d_multi_expanded_shared_passthrough_no_rewrite
// SURVIVE-NOT: ascend.flip
// SURVIVE: tt.reduce
// SURVIVE-NOT: ascend.flip
