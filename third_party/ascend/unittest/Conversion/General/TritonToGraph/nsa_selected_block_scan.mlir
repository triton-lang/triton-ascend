// REQUIRES: block-ptr
// TODO: Migrate these block pointer cases to tensor descriptors.
// Two modules in one file:
//   1. POSITIVE: the sparse gather kernel from `fla/ops/nsa/nsa_fwd.py`
//      (`parallel_nsa_fwd_kernel`), spelled with pointer-tensor loads/stores
//      and masked addptr tile loads (other = 0). The rule never commits alone:
//      its plan hands a private sandbox to the row lift's real materialize
//      entry (QueryRowBatching.h), so the joint scan + row lift form is what
//      lands. The rule is registered only when BOTH bits are set: 65536 alone
//      and 131072 alone must be exact no-ops, and only 196608 may rewrite.
//   2. NEGATIVE: the same kernel with a third tensor load inside the loop. The
//      rewrite rebuilds the body and can only reproduce the loads it knows, so
//      the matcher must decline and leave the module byte-identical.
//
// Bits 16/17 are known but fixed default-off, so they are
// requested explicitly. The non-950 run checks the target gate declines too.
// RUN: echo -n > %t.empty
// RUN: triton-opt %s --split-input-file --verify-each -graph-optimize='rule-mask=0' -canonicalize -cse -o %t.ctl
// RUN: triton-opt %s --split-input-file --verify-each -graph-optimize='rule-mask=65536' -canonicalize -cse -o %t.a
// RUN: triton-opt %s --split-input-file --verify-each -graph-optimize='rule-mask=131072' -canonicalize -cse -o %t.b
// RUN: triton-opt %s --split-input-file --verify-each -graph-optimize='rule-mask=196608' -canonicalize -cse -o %t.ab
// RUN: diff %t.ctl %t.a
// RUN: diff %t.ctl %t.b
// RUN: not diff %t.ctl %t.ab
// the rewritten shape itself is pinned by the REWRITTEN/EXTRA checks below
// RUN: triton-opt %s --split-input-file --verify-each -graph-optimize='rule-mask=196608' -canonicalize -cse | FileCheck %s --check-prefix=REWRITTEN --check-prefix=EXTRA
// RUN: triton-opt %s --split-input-file --verify-each -graph-optimize='rule-mask=196608' -canonicalize -cse -o /dev/null 2> %t.err
// RUN: diff %t.empty %t.err
// RUN: sed 's/Ascend950PR_9579/Ascend910_95/' %s > %t.a595.mlir
// RUN: triton-opt %t.a595.mlir --split-input-file --verify-each -graph-optimize='rule-mask=0' -canonicalize -cse -o %t.a595.ctl
// RUN: triton-opt %t.a595.mlir --split-input-file --verify-each -graph-optimize='rule-mask=196608' -canonicalize -cse -o %t.a595.out 2> %t.a595.err
// RUN: diff %t.a595.ctl %t.a595.out
// RUN: diff %t.empty %t.a595.err

// ~~~ POSITIVE: the whole index table is read once, the scan is one loop
// REWRITTEN: module attributes {hacc.program_grid_transforms
// REWRITTEN-LABEL: tt.func public @parallel_nsa_fwd_kernel(
// no per-block branch survives and no block-pointer spelling comes back
// REWRITTEN-NOT: scf.if
// REWRITTEN-NOT: tt.make_tensor_ptr
// REWRITTEN-NOT: tt.load %{{.*}} : !tt.ptr<i64>
// REWRITTEN: tt.load %{{.*}} : tensor<2x16x!tt.ptr<i64>>
// the scan upper bound is cdiv(row, BN) with BN = 64
// REWRITTEN: arith.divsi %{{.*}}, %c64_i32 : i32
// one fused scan loop with (o, m, l) carried state
// REWRITTEN: %{{.*}}:3 = scf.for
// the per-token weight reduce runs on the lifted row axis
// REWRITTEN: "tt.reduce"(%{{.*}}) <{axis = 2 : i32}>
// the tile loads keep the pointer-tensor spelling with explicit masks
// REWRITTEN: tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<128x64x!tt.ptr<bf16>>
// REWRITTEN: tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<64x128x!tt.ptr<bf16>>
// both dots carry the lifted row count
// REWRITTEN: tt.dot %{{.*}} : tensor<32x128xbf16> * tensor<128x64xbf16> -> tensor<32x64xf32>
// REWRITTEN: tt.dot %{{.*}} : tensor<32x64xbf16> * tensor<64x128xbf16> -> tensor<32x128xf32>
// REWRITTEN: tt.store
// REWRITTEN: tt.return

// ~~~ NEGATIVE: an extra in-loop load must leave the module untouched
// EXTRA-LABEL: tt.func public @parallel_nsa_extra_load_kernel(
// the pre-rewrite shape is really there
// EXTRA: scf.for
// EXTRA: tt.load %{{.*}} : !tt.ptr<i64>
// EXTRA: scf.if
// and no trace of either rule was added
// EXTRA-NOT: hacc.coalesce_factor
// EXTRA-NOT: hacc.program_grid_transforms
// EXTRA-NOT: arith.divsi %{{.*}}, %c64_i32 : i32

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @parallel_nsa_fwd_kernel(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>, %arg4: !tt.ptr<f32>, %arg5: f32, %arg6: !tt.ptr<i64>, %arg7: !tt.ptr<i64>, %arg8: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<16xf32>
    %c1_i32 = arith.constant 1 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x128xf32>
    %cst_1 = arith.constant dense<0xFF800000> : tensor<16x64xf32>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x64xf32>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16xf32>
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %c16_i32 = arith.constant 16 : i32
    %c128_i32 = arith.constant 128 : i32
    %c4_i32 = arith.constant 4 : i32
    %c128_rows = arith.constant dense<128> : tensor<16xi32>
    %c128_free_k = arith.constant dense<128> : tensor<128x1xi32>
    %c128_free_v = arith.constant dense<128> : tensor<1x128xi32>
    %c512_tok_k = arith.constant dense<512> : tensor<1x64xi32>
    %c512_tok_v = arith.constant dense<512> : tensor<64x1xi32>
    %zero_k = arith.constant dense<0.000000e+00> : tensor<128x64xbf16>
    %zero_v = arith.constant dense<0.000000e+00> : tensor<64x128xbf16>
    %pid_x = tt.get_program_id x : i32
    %pid_y = tt.get_program_id y : i32
    %pid_z = tt.get_program_id z : i32
    %seq = arith.divsi %pid_z, %c4_i32 : i32
    %head = arith.remsi %pid_z, %c4_i32 : i32
    %seq_tk = arith.muli %seq, %arg8 : i32
    %seq_tk_h = arith.muli %seq_tk, %c4_i32 : i32
    %head_slot = arith.addi %seq_tk_h, %head : i32
    %kv_base_off = arith.muli %head_slot, %c128_i32 : i32
    %k_base = tt.addptr %arg1, %kv_base_off : !tt.ptr<bf16>, i32
    %v_base0 = tt.addptr %arg2, %kv_base_off : !tt.ptr<bf16>, i32
    %row_tok = arith.addi %seq_tk, %pid_x : i32
    %lse_head_off = arith.muli %row_tok, %c64_i32 : i32
    %row_slot = arith.muli %head, %c16_i32 : i32
    %lse_base_off = arith.addi %lse_head_off, %row_slot : i32
    %tbl_base = tt.addptr %arg6, %lse_base_off : !tt.ptr<i64>, i32
    %q_base_off = arith.muli %row_tok, %c8192_i32 : i32
    %q_base = tt.addptr %arg0, %q_base_off : !tt.ptr<bf16>, i32
    %v_col_off = arith.muli %pid_y, %c128_i32 : i32
    %v_base = tt.addptr %v_base0, %v_col_off : !tt.ptr<bf16>, i32
    %rows16 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %cols128 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %q_row_splat = tt.splat %row_slot : i32 -> tensor<16xi32>
    %q_rows = arith.addi %q_row_splat, %rows16 : tensor<16xi32>
    %q_row_off = arith.muli %q_rows, %c128_rows : tensor<16xi32>
    %q_row_2d = tt.expand_dims %q_row_off {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %q_col_2d = tt.expand_dims %cols128 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %q_row_br = tt.broadcast %q_row_2d : tensor<16x1xi32> -> tensor<16x128xi32>
    %q_col_br = tt.broadcast %q_col_2d : tensor<1x128xi32> -> tensor<16x128xi32>
    %q_off = arith.addi %q_row_br, %q_col_br : tensor<16x128xi32>
    %q_ptr_splat = tt.splat %q_base : !tt.ptr<bf16> -> tensor<16x128x!tt.ptr<bf16>>
    %q_ptr = tt.addptr %q_ptr_splat, %q_off : tensor<16x128x!tt.ptr<bf16>>, tensor<16x128xi32>
    %q = tt.load %q_ptr : tensor<16x128x!tt.ptr<bf16>>
    %q_f32 = arith.extf %q : tensor<16x128xbf16> to tensor<16x128xf32>
    %scale = tt.splat %arg5 : f32 -> tensor<16x128xf32>
    %q_scaled_f32 = arith.mulf %q_f32, %scale : tensor<16x128xf32>
    %q_scaled = arith.truncf %q_scaled_f32 : tensor<16x128xf32> to tensor<16x128xbf16>
    %o_base = tt.addptr %arg3, %q_base_off : !tt.ptr<bf16>, i32
    %o_col_splat = tt.splat %v_col_off : i32 -> tensor<128xi32>
    %o_cols = arith.addi %o_col_splat, %cols128 : tensor<128xi32>
    %o_col_2d = tt.expand_dims %o_cols {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %o_col_br = tt.broadcast %o_col_2d : tensor<1x128xi32> -> tensor<16x128xi32>
    %o_off = arith.addi %q_row_br, %o_col_br : tensor<16x128xi32>
    %o_ptr_splat = tt.splat %o_base : !tt.ptr<bf16> -> tensor<16x128x!tt.ptr<bf16>>
    %o_ptr = tt.addptr %o_ptr_splat, %o_off : tensor<16x128x!tt.ptr<bf16>>, tensor<16x128xi32>
    %lse_ptr = tt.addptr %arg4, %lse_base_off : !tt.ptr<f32>, i32
    %lse_ptr_splat = tt.splat %lse_ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %lse_ptr_vec = tt.addptr %lse_ptr_splat, %rows16 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %free128 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %k_free_2d = tt.expand_dims %free128 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %k_free_cmp = arith.cmpi slt, %k_free_2d, %c128_free_k : tensor<128x1xi32>
    %k_free_mask = tt.broadcast %k_free_cmp : tensor<128x1xi1> -> tensor<128x64xi1>
    %v_free_2d = tt.expand_dims %free128 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %v_free_cmp = arith.cmpi slt, %v_free_2d, %c128_free_v : tensor<1x128xi32>
    %v_free_mask = tt.broadcast %v_free_cmp : tensor<1x128xi1> -> tensor<64x128xi1>
    %loop:3 = scf.for %iv = %c0_i32 to %c16_i32 step %c1_i32 iter_args(%o_arg = %cst_0, %m_arg = %cst_3, %l_arg = %cst) -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>) : i32 {
      %tbl_ptr = tt.addptr %tbl_base, %iv : !tt.ptr<i64>, i32
      %idx64 = tt.load %tbl_ptr : !tt.ptr<i64>
      %idx = arith.trunci %idx64 : i64 to i32
      %tok_start = arith.muli %idx, %c64_i32 : i32
      %guard_hi = arith.cmpi sle, %tok_start, %pid_x : i32
      %guard_lo = arith.cmpi sge, %tok_start, %c0_i32 : i32
      %guard = arith.andi %guard_hi, %guard_lo : i1
      %branch:3 = scf.if %guard -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>) {
        %tok_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
        %tok_start_splat = tt.splat %tok_start : i32 -> tensor<64xi32>
        %tokens = arith.addi %tok_start_splat, %tok_range : tensor<64xi32>
        %tok_bound = tt.splat %arg8 : i32 -> tensor<64xi32>
        %tok_cmp = arith.cmpi slt, %tokens, %tok_bound : tensor<64xi32>
        %tok_lift_k = tt.expand_dims %tok_cmp {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
        %tok_mask_k = tt.broadcast %tok_lift_k : tensor<1x64xi1> -> tensor<128x64xi1>
        %k_mask = arith.andi %k_free_mask, %tok_mask_k : tensor<128x64xi1>
        %k_tok_exp = tt.expand_dims %tokens {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %k_tok_off = arith.muli %k_tok_exp, %c512_tok_k : tensor<1x64xi32>
        %k_base_splat = tt.splat %k_base : !tt.ptr<bf16> -> tensor<128x1x!tt.ptr<bf16>>
        %k_inner = tt.addptr %k_base_splat, %k_free_2d : tensor<128x1x!tt.ptr<bf16>>, tensor<128x1xi32>
        %k_ptr_inner = tt.broadcast %k_inner : tensor<128x1x!tt.ptr<bf16>> -> tensor<128x64x!tt.ptr<bf16>>
        %k_off_2d = tt.broadcast %k_tok_off : tensor<1x64xi32> -> tensor<128x64xi32>
        %k_ptr = tt.addptr %k_ptr_inner, %k_off_2d : tensor<128x64x!tt.ptr<bf16>>, tensor<128x64xi32>
        %k_tile = tt.load %k_ptr, %k_mask, %zero_k : tensor<128x64x!tt.ptr<bf16>>
        %tok_lift_v = tt.expand_dims %tok_cmp {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
        %tok_mask_v = tt.broadcast %tok_lift_v : tensor<64x1xi1> -> tensor<64x128xi1>
        %v_mask = arith.andi %v_free_mask, %tok_mask_v : tensor<64x128xi1>
        %v_tok_exp = tt.expand_dims %tokens {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
        %v_tok_off = arith.muli %v_tok_exp, %c512_tok_v : tensor<64x1xi32>
        %v_base_splat = tt.splat %v_base : !tt.ptr<bf16> -> tensor<1x128x!tt.ptr<bf16>>
        %v_inner = tt.addptr %v_base_splat, %v_free_2d : tensor<1x128x!tt.ptr<bf16>>, tensor<1x128xi32>
        %v_ptr_inner = tt.broadcast %v_inner : tensor<1x128x!tt.ptr<bf16>> -> tensor<64x128x!tt.ptr<bf16>>
        %v_off_2d = tt.broadcast %v_tok_off : tensor<64x1xi32> -> tensor<64x128xi32>
        %v_ptr = tt.addptr %v_ptr_inner, %v_off_2d : tensor<64x128x!tt.ptr<bf16>>, tensor<64x128xi32>
        %v_tile = tt.load %v_ptr, %v_mask, %zero_v : tensor<64x128x!tt.ptr<bf16>>
        %scores = tt.dot %q_scaled, %k_tile, %cst_2 : tensor<16x128xbf16> * tensor<128x64xbf16> -> tensor<16x64xf32>
        %row_splat = tt.splat %pid_x : i32 -> tensor<64xi32>
        %causal = arith.cmpi sge, %row_splat, %tokens : tensor<64xi32>
        %causal_2d = tt.expand_dims %causal {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
        %causal_br = tt.broadcast %causal_2d : tensor<1x64xi1> -> tensor<16x64xi1>
        %masked_scores = arith.select %causal_br, %scores, %cst_1 : tensor<16x64xi1>, tensor<16x64xf32>
        %tile_max = "tt.reduce"(%masked_scores) <{axis = 1 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %mx = arith.maxnumf %a, %b : f32
          tt.reduce.return %mx : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %m_new = arith.maxnumf %m_arg, %tile_max : tensor<16xf32>
        %alpha = arith.subf %m_arg, %m_new : tensor<16xf32>
        %alpha_exp = math.exp %alpha : tensor<16xf32>
        %m_new_2d = tt.expand_dims %m_new {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %m_new_br = tt.broadcast %m_new_2d : tensor<16x1xf32> -> tensor<16x64xf32>
        %shifted = arith.subf %masked_scores, %m_new_br : tensor<16x64xf32>
        %p = math.exp %shifted : tensor<16x64xf32>
        %l_scaled = arith.mulf %l_arg, %alpha_exp : tensor<16xf32>
        %tile_l = "tt.reduce"(%p) <{axis = 1 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %sum = arith.addf %a, %b : f32
          tt.reduce.return %sum : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %l_new = arith.addf %l_scaled, %tile_l : tensor<16xf32>
        %alpha_exp_2d = tt.expand_dims %alpha_exp {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %alpha_exp_br = tt.broadcast %alpha_exp_2d : tensor<16x1xf32> -> tensor<16x128xf32>
        %o_scaled = arith.mulf %o_arg, %alpha_exp_br : tensor<16x128xf32>
        %p_bf16 = arith.truncf %p : tensor<16x64xf32> to tensor<16x64xbf16>
        %o_new = tt.dot %p_bf16, %v_tile, %o_scaled : tensor<16x64xbf16> * tensor<64x128xbf16> -> tensor<16x128xf32>
        scf.yield %o_new, %m_new, %l_new : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      } else {
        scf.yield %o_arg, %m_arg, %l_arg : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      }
      scf.yield %branch#0, %branch#1, %branch#2 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
    }
    %l_2d = tt.expand_dims %loop#2 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %l_br = tt.broadcast %l_2d : tensor<16x1xf32> -> tensor<16x128xf32>
    %o_norm = arith.divf %loop#0, %l_br : tensor<16x128xf32>
    %l_log = math.log %loop#2 : tensor<16xf32>
    %lse_out = arith.addf %loop#1, %l_log : tensor<16xf32>
    %o_bf16 = arith.truncf %o_norm : tensor<16x128xf32> to tensor<16x128xbf16>
    tt.store %o_ptr, %o_bf16 : tensor<16x128x!tt.ptr<bf16>>
    tt.store %lse_ptr_vec, %lse_out : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @parallel_nsa_extra_load_kernel(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>, %arg4: !tt.ptr<f32>, %arg5: f32, %arg6: !tt.ptr<i64>, %arg7: !tt.ptr<i64>, %arg8: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<16xf32>
    %c1_i32 = arith.constant 1 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x128xf32>
    %cst_1 = arith.constant dense<0xFF800000> : tensor<16x64xf32>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x64xf32>
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16xf32>
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %c16_i32 = arith.constant 16 : i32
    %c128_i32 = arith.constant 128 : i32
    %c4_i32 = arith.constant 4 : i32
    %c128_rows = arith.constant dense<128> : tensor<16xi32>
    %c128_free_k = arith.constant dense<128> : tensor<128x1xi32>
    %c128_free_v = arith.constant dense<128> : tensor<1x128xi32>
    %c512_tok_k = arith.constant dense<512> : tensor<1x64xi32>
    %c512_tok_v = arith.constant dense<512> : tensor<64x1xi32>
    %zero_k = arith.constant dense<0.000000e+00> : tensor<128x64xbf16>
    %zero_v = arith.constant dense<0.000000e+00> : tensor<64x128xbf16>
    %pid_x = tt.get_program_id x : i32
    %pid_y = tt.get_program_id y : i32
    %pid_z = tt.get_program_id z : i32
    %seq = arith.divsi %pid_z, %c4_i32 : i32
    %head = arith.remsi %pid_z, %c4_i32 : i32
    %seq_tk = arith.muli %seq, %arg8 : i32
    %seq_tk_h = arith.muli %seq_tk, %c4_i32 : i32
    %head_slot = arith.addi %seq_tk_h, %head : i32
    %kv_base_off = arith.muli %head_slot, %c128_i32 : i32
    %k_base = tt.addptr %arg1, %kv_base_off : !tt.ptr<bf16>, i32
    %v_base0 = tt.addptr %arg2, %kv_base_off : !tt.ptr<bf16>, i32
    %row_tok = arith.addi %seq_tk, %pid_x : i32
    %lse_head_off = arith.muli %row_tok, %c64_i32 : i32
    %row_slot = arith.muli %head, %c16_i32 : i32
    %lse_base_off = arith.addi %lse_head_off, %row_slot : i32
    %tbl_base = tt.addptr %arg6, %lse_base_off : !tt.ptr<i64>, i32
    %q_base_off = arith.muli %row_tok, %c8192_i32 : i32
    %q_base = tt.addptr %arg0, %q_base_off : !tt.ptr<bf16>, i32
    %v_col_off = arith.muli %pid_y, %c128_i32 : i32
    %v_base = tt.addptr %v_base0, %v_col_off : !tt.ptr<bf16>, i32
    %rows16 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %cols128 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %q_row_splat = tt.splat %row_slot : i32 -> tensor<16xi32>
    %q_rows = arith.addi %q_row_splat, %rows16 : tensor<16xi32>
    %q_row_off = arith.muli %q_rows, %c128_rows : tensor<16xi32>
    %q_row_2d = tt.expand_dims %q_row_off {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %q_col_2d = tt.expand_dims %cols128 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %q_row_br = tt.broadcast %q_row_2d : tensor<16x1xi32> -> tensor<16x128xi32>
    %q_col_br = tt.broadcast %q_col_2d : tensor<1x128xi32> -> tensor<16x128xi32>
    %q_off = arith.addi %q_row_br, %q_col_br : tensor<16x128xi32>
    %q_ptr_splat = tt.splat %q_base : !tt.ptr<bf16> -> tensor<16x128x!tt.ptr<bf16>>
    %q_ptr = tt.addptr %q_ptr_splat, %q_off : tensor<16x128x!tt.ptr<bf16>>, tensor<16x128xi32>
    %q = tt.load %q_ptr : tensor<16x128x!tt.ptr<bf16>>
    %q_f32 = arith.extf %q : tensor<16x128xbf16> to tensor<16x128xf32>
    %scale = tt.splat %arg5 : f32 -> tensor<16x128xf32>
    %q_scaled_f32 = arith.mulf %q_f32, %scale : tensor<16x128xf32>
    %q_scaled = arith.truncf %q_scaled_f32 : tensor<16x128xf32> to tensor<16x128xbf16>
    %o_base = tt.addptr %arg3, %q_base_off : !tt.ptr<bf16>, i32
    %o_col_splat = tt.splat %v_col_off : i32 -> tensor<128xi32>
    %o_cols = arith.addi %o_col_splat, %cols128 : tensor<128xi32>
    %o_col_2d = tt.expand_dims %o_cols {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %o_col_br = tt.broadcast %o_col_2d : tensor<1x128xi32> -> tensor<16x128xi32>
    %o_off = arith.addi %q_row_br, %o_col_br : tensor<16x128xi32>
    %o_ptr_splat = tt.splat %o_base : !tt.ptr<bf16> -> tensor<16x128x!tt.ptr<bf16>>
    %o_ptr = tt.addptr %o_ptr_splat, %o_off : tensor<16x128x!tt.ptr<bf16>>, tensor<16x128xi32>
    %lse_ptr = tt.addptr %arg4, %lse_base_off : !tt.ptr<f32>, i32
    %lse_ptr_splat = tt.splat %lse_ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %lse_ptr_vec = tt.addptr %lse_ptr_splat, %rows16 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %free128 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %k_free_2d = tt.expand_dims %free128 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %k_free_cmp = arith.cmpi slt, %k_free_2d, %c128_free_k : tensor<128x1xi32>
    %k_free_mask = tt.broadcast %k_free_cmp : tensor<128x1xi1> -> tensor<128x64xi1>
    %v_free_2d = tt.expand_dims %free128 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %v_free_cmp = arith.cmpi slt, %v_free_2d, %c128_free_v : tensor<1x128xi32>
    %v_free_mask = tt.broadcast %v_free_cmp : tensor<1x128xi1> -> tensor<64x128xi1>
    %loop:3 = scf.for %iv = %c0_i32 to %c16_i32 step %c1_i32 iter_args(%o_arg = %cst_0, %m_arg = %cst_3, %l_arg = %cst) -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>) : i32 {
      %tbl_ptr = tt.addptr %tbl_base, %iv : !tt.ptr<i64>, i32
      %idx64 = tt.load %tbl_ptr : !tt.ptr<i64>
      %idx = arith.trunci %idx64 : i64 to i32
      %tok_start = arith.muli %idx, %c64_i32 : i32
      %guard_hi = arith.cmpi sle, %tok_start, %pid_x : i32
      %guard_lo = arith.cmpi sge, %tok_start, %c0_i32 : i32
      %guard = arith.andi %guard_hi, %guard_lo : i1
      %branch:3 = scf.if %guard -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>) {
        %tok_range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
        %tok_start_splat = tt.splat %tok_start : i32 -> tensor<64xi32>
        %tokens = arith.addi %tok_start_splat, %tok_range : tensor<64xi32>
        %tok_bound = tt.splat %arg8 : i32 -> tensor<64xi32>
        %tok_cmp = arith.cmpi slt, %tokens, %tok_bound : tensor<64xi32>
        %tok_lift_k = tt.expand_dims %tok_cmp {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
        %tok_mask_k = tt.broadcast %tok_lift_k : tensor<1x64xi1> -> tensor<128x64xi1>
        %k_mask = arith.andi %k_free_mask, %tok_mask_k : tensor<128x64xi1>
        %k_tok_exp = tt.expand_dims %tokens {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %k_tok_off = arith.muli %k_tok_exp, %c512_tok_k : tensor<1x64xi32>
        %k_base_splat = tt.splat %k_base : !tt.ptr<bf16> -> tensor<128x1x!tt.ptr<bf16>>
        %k_inner = tt.addptr %k_base_splat, %k_free_2d : tensor<128x1x!tt.ptr<bf16>>, tensor<128x1xi32>
        %k_ptr_inner = tt.broadcast %k_inner : tensor<128x1x!tt.ptr<bf16>> -> tensor<128x64x!tt.ptr<bf16>>
        %k_off_2d = tt.broadcast %k_tok_off : tensor<1x64xi32> -> tensor<128x64xi32>
        %k_ptr = tt.addptr %k_ptr_inner, %k_off_2d : tensor<128x64x!tt.ptr<bf16>>, tensor<128x64xi32>
        %k_tile = tt.load %k_ptr, %k_mask, %zero_k : tensor<128x64x!tt.ptr<bf16>>
        %extra = tt.load %k_ptr, %k_mask, %zero_k : tensor<128x64x!tt.ptr<bf16>>
        %tok_lift_v = tt.expand_dims %tok_cmp {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
        %tok_mask_v = tt.broadcast %tok_lift_v : tensor<64x1xi1> -> tensor<64x128xi1>
        %v_mask = arith.andi %v_free_mask, %tok_mask_v : tensor<64x128xi1>
        %v_tok_exp = tt.expand_dims %tokens {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
        %v_tok_off = arith.muli %v_tok_exp, %c512_tok_v : tensor<64x1xi32>
        %v_base_splat = tt.splat %v_base : !tt.ptr<bf16> -> tensor<1x128x!tt.ptr<bf16>>
        %v_inner = tt.addptr %v_base_splat, %v_free_2d : tensor<1x128x!tt.ptr<bf16>>, tensor<1x128xi32>
        %v_ptr_inner = tt.broadcast %v_inner : tensor<1x128x!tt.ptr<bf16>> -> tensor<64x128x!tt.ptr<bf16>>
        %v_off_2d = tt.broadcast %v_tok_off : tensor<64x1xi32> -> tensor<64x128xi32>
        %v_ptr = tt.addptr %v_ptr_inner, %v_off_2d : tensor<64x128x!tt.ptr<bf16>>, tensor<64x128xi32>
        %v_tile = tt.load %v_ptr, %v_mask, %zero_v : tensor<64x128x!tt.ptr<bf16>>
        %scores = tt.dot %q_scaled, %k_tile, %cst_2 : tensor<16x128xbf16> * tensor<128x64xbf16> -> tensor<16x64xf32>
        %row_splat = tt.splat %pid_x : i32 -> tensor<64xi32>
        %causal = arith.cmpi sge, %row_splat, %tokens : tensor<64xi32>
        %causal_2d = tt.expand_dims %causal {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
        %causal_br = tt.broadcast %causal_2d : tensor<1x64xi1> -> tensor<16x64xi1>
        %masked_scores = arith.select %causal_br, %scores, %cst_1 : tensor<16x64xi1>, tensor<16x64xf32>
        %tile_max = "tt.reduce"(%masked_scores) <{axis = 1 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %mx = arith.maxnumf %a, %b : f32
          tt.reduce.return %mx : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %m_new = arith.maxnumf %m_arg, %tile_max : tensor<16xf32>
        %alpha = arith.subf %m_arg, %m_new : tensor<16xf32>
        %alpha_exp = math.exp %alpha : tensor<16xf32>
        %m_new_2d = tt.expand_dims %m_new {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %m_new_br = tt.broadcast %m_new_2d : tensor<16x1xf32> -> tensor<16x64xf32>
        %shifted = arith.subf %masked_scores, %m_new_br : tensor<16x64xf32>
        %p = math.exp %shifted : tensor<16x64xf32>
        %l_scaled = arith.mulf %l_arg, %alpha_exp : tensor<16xf32>
        %tile_l = "tt.reduce"(%p) <{axis = 1 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %sum = arith.addf %a, %b : f32
          tt.reduce.return %sum : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %l_new = arith.addf %l_scaled, %tile_l : tensor<16xf32>
        %alpha_exp_2d = tt.expand_dims %alpha_exp {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %alpha_exp_br = tt.broadcast %alpha_exp_2d : tensor<16x1xf32> -> tensor<16x128xf32>
        %o_scaled = arith.mulf %o_arg, %alpha_exp_br : tensor<16x128xf32>
        %p_bf16 = arith.truncf %p : tensor<16x64xf32> to tensor<16x64xbf16>
        %o_new = tt.dot %p_bf16, %v_tile, %o_scaled : tensor<16x64xbf16> * tensor<64x128xbf16> -> tensor<16x128xf32>
        scf.yield %o_new, %m_new, %l_new : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      } else {
        scf.yield %o_arg, %m_arg, %l_arg : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      }
      scf.yield %branch#0, %branch#1, %branch#2 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
    }
    %l_2d = tt.expand_dims %loop#2 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %l_br = tt.broadcast %l_2d : tensor<16x1xf32> -> tensor<16x128xf32>
    %o_norm = arith.divf %loop#0, %l_br : tensor<16x128xf32>
    %l_log = math.log %loop#2 : tensor<16xf32>
    %lse_out = arith.addf %loop#1, %l_log : tensor<16xf32>
    %o_bf16 = arith.truncf %o_norm : tensor<16x128xf32> to tensor<16x128xbf16>
    tt.store %o_ptr, %o_bf16 : tensor<16x128x!tt.ptr<bf16>>
    tt.store %lse_ptr_vec, %lse_out : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
