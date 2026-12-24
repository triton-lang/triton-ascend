// RUN: triton-opt '--triton-to-structured' --split-input-file --verify-each %s | FileCheck %s --check-prefix=STRUCT
// RUN: triton-opt '--triton-to-structured=enable-mask-fallback-conversion=false optimize-dynamic-offset=false' '--discrete-mask-access-conversion=compile-on-910-95=true compile-mode=simd_simt_template' '--triton-to-annotation' '--triton-to-unstructure=compile-on-910-95=true compile-mode=simd_simt_template' '--triton-to-hivm' '--triton-to-hfusion' '--triton-to-llvm' '--bubble-up-operation' '--triton-to-structured=enable-mask-fallback-conversion=false optimize-dynamic-offset=false' '--triton-to-linalg=compile-on-910-95=true compile-mode=simd_simt_template' --split-input-file --verify-each %s | FileCheck %s --check-prefix=LINALG

// Issue #4021 reproducer (arith.addi form):
//   dst = i % 3000 + 3000 * (i // 3000)
//   tl.store(Y + dst, x, mask=i < n)
// Must fold dst -> i so the Ascend 950 pipeline emits a contiguous unit-stride
// store instead of falling back to triton_indirect_store.
// STRUCT-LABEL: tt.func public @div_rem_addi_issue4021
// STRUCT-NOT: arith.remsi
// STRUCT-NOT: arith.divsi
// STRUCT: tt.store
// LINALG-LABEL: func.func @div_rem_addi_issue4021
// LINALG-NOT: triton_indirect_store
// LINALG: memref.reinterpret_cast {{.*}} strides: [1]
// LINALG-NOT: triton_indirect_store
// LINALG: memref.reinterpret_cast {{.*}} strides: [1]
// LINALG: bufferization.materialize_in_destination
// LINALG-NOT: triton_indirect_store
// LINALG: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @div_rem_addi_issue4021(%X: !tt.ptr<f16>, %Y: !tt.ptr<f16>, %n: i32) {
    %c4096 = arith.constant 4096 : i32
    %c3000 = arith.constant dense<3000> : tensor<4096xi32>
    %zero = arith.constant dense<0.000000e+00> : tensor<4096xf16>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c4096 : i32
    %base_s = tt.splat %base : i32 -> tensor<4096xi32>
    %rng = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %i = arith.addi %base_s, %rng : tensor<4096xi32>
    %n_s = tt.splat %n : i32 -> tensor<4096xi32>
    %mask = arith.cmpi slt, %i, %n_s : tensor<4096xi32>
    %x_base = tt.splat %X : !tt.ptr<f16> -> tensor<4096x!tt.ptr<f16>>
    %x_ptr = tt.addptr %x_base, %i : tensor<4096x!tt.ptr<f16>>, tensor<4096xi32>
    %val = tt.load %x_ptr, %mask, %zero : tensor<4096x!tt.ptr<f16>>
    %rem = arith.remsi %i, %c3000 : tensor<4096xi32>
    %div = arith.divsi %i, %c3000 : tensor<4096xi32>
    %mul = arith.muli %div, %c3000 : tensor<4096xi32>
    %dst = arith.addi %rem, %mul : tensor<4096xi32>
    %y_base = tt.splat %Y : !tt.ptr<f16> -> tensor<4096x!tt.ptr<f16>>
    %y_ptr = tt.addptr %y_base, %dst : tensor<4096x!tt.ptr<f16>>, tensor<4096xi32>
    tt.store %y_ptr, %val, %mask : tensor<4096x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// Chained i32 tt.addptr form (left-associative `Y + (i % W) + W * (i // W)`):
// signed divsi/remsi never overflows i32, so folding across tt.addptr is sound.
// STRUCT-LABEL: tt.func public @div_rem_chained_addptr_i32
// STRUCT-NOT: arith.remsi
// STRUCT-NOT: arith.divsi
// STRUCT: tt.store
// LINALG-LABEL: func.func @div_rem_chained_addptr_i32
// LINALG-NOT: triton_indirect_store
// LINALG: bufferization.materialize_in_destination
// LINALG-NOT: triton_indirect_store
// LINALG: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @div_rem_chained_addptr_i32(%X: !tt.ptr<f16>, %Y: !tt.ptr<f16>, %n: i32) {
    %c4096 = arith.constant 4096 : i32
    %c3000 = arith.constant dense<3000> : tensor<4096xi32>
    %zero = arith.constant dense<0.000000e+00> : tensor<4096xf16>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c4096 : i32
    %base_s = tt.splat %base : i32 -> tensor<4096xi32>
    %rng = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %i = arith.addi %base_s, %rng : tensor<4096xi32>
    %n_s = tt.splat %n : i32 -> tensor<4096xi32>
    %mask = arith.cmpi slt, %i, %n_s : tensor<4096xi32>
    %x_base = tt.splat %X : !tt.ptr<f16> -> tensor<4096x!tt.ptr<f16>>
    %x_ptr = tt.addptr %x_base, %i : tensor<4096x!tt.ptr<f16>>, tensor<4096xi32>
    %val = tt.load %x_ptr, %mask, %zero : tensor<4096x!tt.ptr<f16>>
    %rem = arith.remsi %i, %c3000 : tensor<4096xi32>
    %div = arith.divsi %i, %c3000 : tensor<4096xi32>
    %mul = arith.muli %c3000, %div : tensor<4096xi32>
    %y_base = tt.splat %Y : !tt.ptr<f16> -> tensor<4096x!tt.ptr<f16>>
    %y_p1 = tt.addptr %y_base, %rem : tensor<4096x!tt.ptr<f16>>, tensor<4096xi32>
    %y_p2 = tt.addptr %y_p1, %mul : tensor<4096x!tt.ptr<f16>>, tensor<4096xi32>
    tt.store %y_p2, %val, %mask : tensor<4096x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// Dynamic runtime divisor, commuted operand order, and 1-level reassociation:
// (offset + W * (i // W)) + (i % W) -> offset + i.
// STRUCT-LABEL: tt.func public @div_rem_dynamic_reassoc
// STRUCT-NOT: arith.remsi
// STRUCT-NOT: arith.divsi
// STRUCT: tt.store
// LINALG-LABEL: func.func @div_rem_dynamic_reassoc
// LINALG-NOT: triton_indirect_store
// LINALG: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @div_rem_dynamic_reassoc(%Y: !tt.ptr<f32>, %W: i32, %off: i32) {
    %c128 = arith.constant 128 : i32
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %w_s1 = tt.splat %W : i32 -> tensor<128xi32>
    %w_s2 = tt.splat %W : i32 -> tensor<128xi32>
    %div = arith.divsi %i, %w_s1 : tensor<128xi32>
    %mul = arith.muli %w_s2, %div : tensor<128xi32>
    %rem = arith.remsi %i, %w_s2 : tensor<128xi32>
    %off_s = tt.splat %off : i32 -> tensor<128xi32>
    %t1 = arith.addi %off_s, %mul : tensor<128xi32>
    %dst = arith.addi %t1, %rem : tensor<128xi32>
    %y_base = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y_ptr = tt.addptr %y_base, %dst : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %y_ptr, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Mixed i32/i64 extsi widening across tt.addptr:
// Y + (i % 3000) + extsi(i // 3000) * 3000_i64 -> Y + i.
// STRUCT-LABEL: tt.func public @div_rem_extsi_addptr
// STRUCT-NOT: arith.remsi
// STRUCT-NOT: arith.divsi
// STRUCT: tt.store
// LINALG-LABEL: func.func @div_rem_extsi_addptr
// LINALG-NOT: triton_indirect_store
// LINALG: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @div_rem_extsi_addptr(%Y: !tt.ptr<f32>) {
    %c128 = arith.constant 128 : i32
    %c3000_i32 = arith.constant dense<3000> : tensor<128xi32>
    %c3000_i64 = arith.constant dense<3000> : tensor<128xi64>
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %rem = arith.remsi %i, %c3000_i32 : tensor<128xi32>
    %div = arith.divsi %i, %c3000_i32 : tensor<128xi32>
    %div_i64 = arith.extsi %div : tensor<128xi32> to tensor<128xi64>
    %mul_i64 = arith.muli %div_i64, %c3000_i64 : tensor<128xi64>
    %y_base = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y_p1 = tt.addptr %y_base, %rem : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %y_p2 = tt.addptr %y_p1, %mul_i64 : tensor<128x!tt.ptr<f32>>, tensor<128xi64>
    tt.store %y_p2, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Unsigned divui/remui in arith.addi (i32) and chained i64 tt.addptr: both sound.
// STRUCT-LABEL: tt.func public @div_rem_unsigned_valid
// STRUCT-NOT: arith.remui
// STRUCT-NOT: arith.divui
// STRUCT: tt.store
// STRUCT: tt.store
// LINALG-LABEL: func.func @div_rem_unsigned_valid
// LINALG-NOT: triton_indirect_store
// LINALG: bufferization.materialize_in_destination
// LINALG: bufferization.materialize_in_destination
// LINALG-NOT: triton_indirect_store
// LINALG: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @div_rem_unsigned_valid(%Y1: !tt.ptr<f32>, %Y2: !tt.ptr<f32>) {
    %c128 = arith.constant 128 : i32
    %c3000_i32 = arith.constant dense<3000> : tensor<128xi32>
    %c3000_i64 = arith.constant dense<3000> : tensor<128xi64>
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %rem_u = arith.remui %i, %c3000_i32 : tensor<128xi32>
    %div_u = arith.divui %i, %c3000_i32 : tensor<128xi32>
    %mul_u = arith.muli %div_u, %c3000_i32 : tensor<128xi32>
    %dst_u = arith.addi %rem_u, %mul_u : tensor<128xi32>
    %y1_base = tt.splat %Y1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y1_ptr = tt.addptr %y1_base, %dst_u : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %y1_ptr, %val : tensor<128x!tt.ptr<f32>>
    %i64 = arith.extsi %i : tensor<128xi32> to tensor<128xi64>
    %rem64 = arith.remui %i64, %c3000_i64 : tensor<128xi64>
    %div64 = arith.divui %i64, %c3000_i64 : tensor<128xi64>
    %mul64 = arith.muli %div64, %c3000_i64 : tensor<128xi64>
    %y2_base = tt.splat %Y2 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y2_p1 = tt.addptr %y2_base, %rem64 : tensor<128x!tt.ptr<f32>>, tensor<128xi64>
    %y2_p2 = tt.addptr %y2_p1, %mul64 : tensor<128x!tt.ptr<f32>>, tensor<128xi64>
    tt.store %y2_p2, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Expanded signed modulo `subi(i, muli(divsi(i, W), W))` across chained i32
// tt.addptr, and extui-widened sub-64-bit unsigned chained tt.addptr: both sound.
// STRUCT-LABEL: tt.func public @div_rem_expanded_sub_and_extui_addptr
// STRUCT-NOT: arith.divsi
// STRUCT-NOT: arith.remui
// STRUCT-NOT: arith.divui
// STRUCT: tt.store
// STRUCT: arith.extui %{{.*}} : tensor<128xi32> to tensor<128xi64>
// STRUCT: tt.store
// LINALG-LABEL: func.func @div_rem_expanded_sub_and_extui_addptr
// LINALG: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @div_rem_expanded_sub_and_extui_addptr(%Y1: !tt.ptr<f32>, %Y2: !tt.ptr<f32>) {
    %c128 = arith.constant 128 : i32
    %c3000_i32 = arith.constant dense<3000> : tensor<128xi32>
    %c3000_i64 = arith.constant dense<3000> : tensor<128xi64>
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %div = arith.divsi %i, %c3000_i32 : tensor<128xi32>
    %prod = arith.muli %div, %c3000_i32 : tensor<128xi32>
    %rem_sub = arith.subi %i, %prod : tensor<128xi32>
    %y1_base = tt.splat %Y1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y1_p1 = tt.addptr %y1_base, %rem_sub : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %y1_p2 = tt.addptr %y1_p1, %prod : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %y1_p2, %val : tensor<128x!tt.ptr<f32>>
    %rem_u = arith.remui %i, %c3000_i32 : tensor<128xi32>
    %div_u = arith.divui %i, %c3000_i32 : tensor<128xi32>
    %rem_u64 = arith.extui %rem_u : tensor<128xi32> to tensor<128xi64>
    %div_u64 = arith.extui %div_u : tensor<128xi32> to tensor<128xi64>
    %mul_u64 = arith.muli %div_u64, %c3000_i64 : tensor<128xi64>
    %y2_base = tt.splat %Y2 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y2_p1 = tt.addptr %y2_base, %rem_u64 : tensor<128x!tt.ptr<f32>>, tensor<128xi64>
    %y2_p2 = tt.addptr %y2_p1, %mul_u64 : tensor<128x!tt.ptr<f32>>, tensor<128xi64>
    tt.store %y2_p2, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Negative test: unsigned i32 remui/divui across chained tt.addptr MUST NOT fold
// because tt.addptr sign-extends i32 offsets (x = 0x80000000 would flip from +2^31 to -2^31).
// STRUCT-LABEL: tt.func public @negative_unsigned_i32_chained_addptr
// STRUCT: arith.remui
// STRUCT: arith.divui
// LINALG-LABEL: func.func @negative_unsigned_i32_chained_addptr
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @negative_unsigned_i32_chained_addptr(%Y: !tt.ptr<f32>) {
    %c128 = arith.constant 128 : i32
    %c3000 = arith.constant dense<3000> : tensor<128xi32>
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %rem = arith.remui %i, %c3000 : tensor<128xi32>
    %div = arith.divui %i, %c3000 : tensor<128xi32>
    %mul = arith.muli %div, %c3000 : tensor<128xi32>
    %y_base = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y_p1 = tt.addptr %y_base, %rem : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %y_p2 = tt.addptr %y_p1, %mul : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %y_p2, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Negative test: mismatched stride (3008 != 3000) MUST NOT fold.
// STRUCT-LABEL: tt.func public @negative_mismatched_stride
// STRUCT: arith.remsi
// STRUCT: arith.divsi
// LINALG-LABEL: func.func @negative_mismatched_stride
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @negative_mismatched_stride(%Y: !tt.ptr<f32>) {
    %c128 = arith.constant 128 : i32
    %c3000 = arith.constant dense<3000> : tensor<128xi32>
    %c3008 = arith.constant dense<3008> : tensor<128xi32>
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %rem = arith.remsi %i, %c3000 : tensor<128xi32>
    %div = arith.divsi %i, %c3000 : tensor<128xi32>
    %mul = arith.muli %div, %c3008 : tensor<128xi32>
    %dst = arith.addi %rem, %mul : tensor<128xi32>
    %y_base = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y_ptr = tt.addptr %y_base, %dst : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %y_ptr, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Intervening tt.addptr offset: Y + (i % W) + off + W * (i // W) -> (Y + i) + off.
// STRUCT-LABEL: tt.func public @div_rem_intervening_addptr
// STRUCT-NOT: arith.remsi
// STRUCT-NOT: arith.divsi
// STRUCT: tt.store
// LINALG-LABEL: func.func @div_rem_intervening_addptr
// LINALG-NOT: triton_indirect_store
// LINALG: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @div_rem_intervening_addptr(%Y: !tt.ptr<f32>, %off: i32) {
    %c128 = arith.constant 128 : i32
    %c3000 = arith.constant dense<3000> : tensor<128xi32>
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %rem = arith.remsi %i, %c3000 : tensor<128xi32>
    %div = arith.divsi %i, %c3000 : tensor<128xi32>
    %mul = arith.muli %div, %c3000 : tensor<128xi32>
    %off_s = tt.splat %off : i32 -> tensor<128xi32>
    %y_base = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y_p1 = tt.addptr %y_base, %rem : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %y_p2 = tt.addptr %y_p1, %off_s : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %y_p3 = tt.addptr %y_p2, %mul : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %y_p3, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Negative test: literal zero divisor MUST NOT fold.
// Note that MLIR canonicalization folds muli(div, 0) -> 0 and addi(rem, 0) -> rem,
// leaving arith.remsi as the return value rather than folding to %i.
// STRUCT-LABEL: tt.func public @negative_zero_divisor
// STRUCT: %[[REM:.*]] = arith.remsi
// STRUCT: tt.return %[[REM]]
// LINALG-LABEL: func.func @negative_zero_divisor
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @negative_zero_divisor(%i: tensor<128xi32>) -> tensor<128xi32> {
    %c0 = arith.constant dense<0> : tensor<128xi32>
    %rem = arith.remsi %i, %c0 : tensor<128xi32>
    %div = arith.divsi %i, %c0 : tensor<128xi32>
    %mul = arith.muli %div, %c0 : tensor<128xi32>
    %dst = arith.addi %rem, %mul : tensor<128xi32>
    tt.return %dst : tensor<128xi32>
  }
}

// -----

// Negative test: non-splat dense divisor containing a zero lane MUST NOT fold.
// STRUCT-LABEL: tt.func public @negative_partial_zero_divisor
// STRUCT: arith.remsi
// STRUCT: arith.divsi
// LINALG-LABEL: func.func @negative_partial_zero_divisor
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @negative_partial_zero_divisor(%i: tensor<2xi32>) -> tensor<2xi32> {
    %c = arith.constant dense<[0, 3000]> : tensor<2xi32>
    %rem = arith.remsi %i, %c : tensor<2xi32>
    %div = arith.divsi %i, %c : tensor<2xi32>
    %mul = arith.muli %div, %c : tensor<2xi32>
    %dst = arith.addi %rem, %mul : tensor<2xi32>
    tt.return %dst : tensor<2xi32>
  }
}

// -----

// Negative test: PointerDescriptorRebuild CFO boundary MUST NOT be rewritten.
// STRUCT-LABEL: tt.func public @negative_pointer_descriptor_rebuild
// STRUCT: arith.remsi
// STRUCT: arith.divsi
// STRUCT: PointerDescriptorRebuild
// LINALG-LABEL: func.func @negative_pointer_descriptor_rebuild
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @negative_pointer_descriptor_rebuild(%Y: !tt.ptr<f32>) {
    %c128 = arith.constant 128 : i32
    %c3000 = arith.constant dense<3000> : tensor<128xi32>
    %val = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c128 : i32
    %base_s = tt.splat %base : i32 -> tensor<128xi32>
    %rng = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %i = arith.addi %base_s, %rng : tensor<128xi32>
    %rem = arith.remsi %i, %c3000 : tensor<128xi32>
    %div = arith.divsi %i, %c3000 : tensor<128xi32>
    %mul = arith.muli %div, %c3000 : tensor<128xi32>
    %y_base = tt.splat %Y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %y_p1 = tt.addptr %y_base, %rem {PointerDescriptorRebuild} : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %y_p2 = tt.addptr %y_p1, %mul : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %y_p2, %val : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
