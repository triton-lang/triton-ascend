// REQUIRES: block-ptr
// TODO: Migrate these block pointer cases to tensor descriptors.
// Two modules in one file:
//   1. POSITIVE: the sparse gather kernel. The rule never commits alone: its
//      plan hands a private sandbox to the row lift's real materialize entry
//      (QueryRowBatching.h), so the joint scan + row lift form is what lands.
//      The rule is registered only when BOTH bits are set: 65536 alone and
//      131072 alone must be exact no-ops, and only 196608 may rewrite.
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
// no per-block branch survives
// REWRITTEN-NOT: scf.if
// REWRITTEN-NOT: tt.load %{{.*}} : !tt.ptr<i64>
// REWRITTEN: tt.load %{{.*}} : tensor<16x16x!tt.ptr<i64>>
// the scan upper bound is cdiv(row, BN) with BN = 64
// REWRITTEN: arith.divsi %{{.*}}, %c64_i32 : i32
// one fused scan loop with (o, m, l) carried state
// REWRITTEN: %{{.*}}:4 = scf.for
// the per-token weight reduce runs on the lifted row axis
// REWRITTEN: "tt.reduce"(%{{.*}}) <{axis = 2 : i32}>
// both dots keep the lifted M = 16 * 16 rows
// REWRITTEN: tt.dot %{{.*}} : tensor<256x128xbf16> * tensor<128x64xbf16> -> tensor<256x64xf32>
// REWRITTEN: tt.dot %{{.*}} : tensor<256x64xbf16> * tensor<64x64xbf16> -> tensor<256x64xf32>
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
    %c512_i64 = arith.constant 512 : i64
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16xf32>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c16_i32 = arith.constant 16 : i32
    %c128_i32 = arith.constant 128 : i32
    %c4_i32 = arith.constant 4 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.get_program_id z : i32
    %3 = arith.divsi %2, %c4_i32 : i32
    %4 = arith.remsi %2, %c4_i32 : i32
    %5 = arith.muli %3, %arg8 : i32
    %6 = arith.muli %5, %c4_i32 : i32
    %7 = arith.addi %6, %4 : i32
    %8 = arith.muli %7, %c128_i32 : i32
    %9 = tt.addptr %arg1, %8 : !tt.ptr<bf16>, i32
    %10 = tt.addptr %arg2, %8 : !tt.ptr<bf16>, i32
    %11 = arith.addi %5, %0 : i32
    %12 = arith.muli %11, %c64_i32 : i32
    %13 = arith.muli %4, %c16_i32 : i32
    %14 = arith.addi %12, %13 : i32
    %15 = tt.addptr %arg6, %14 : !tt.ptr<i64>, i32
    %16 = arith.muli %11, %c8192_i32 : i32
    %17 = tt.addptr %arg0, %16 : !tt.ptr<bf16>, i32
    %18 = tt.make_tensor_ptr %17, [%c64_i64, %c128_i64], [%c128_i64, %c1_i64], [%13, %c0_i32] {order = array<i32: 1, 0>} : <tensor<16x128xbf16>>
    %19 = tt.load %18 {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<16x128xbf16>>
    %20 = arith.extf %19 : tensor<16x128xbf16> to tensor<16x128xf32>
    %21 = tt.splat %arg5 : f32 -> tensor<16x128xf32>
    %22 = arith.mulf %20, %21 : tensor<16x128xf32>
    %23 = arith.truncf %22 : tensor<16x128xf32> to tensor<16x128xbf16>
    %24 = tt.addptr %arg3, %16 : !tt.ptr<bf16>, i32
    %25 = arith.muli %1, %c128_i32 : i32
    %26 = tt.make_tensor_ptr %24, [%c64_i64, %c128_i64], [%c128_i64, %c1_i64], [%13, %25] {order = array<i32: 1, 0>} : <tensor<16x128xbf16>>
    %27 = tt.addptr %arg4, %12 : !tt.ptr<f32>, i32
    %28 = tt.addptr %27, %13 : !tt.ptr<f32>, i32
    %29 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %30 = tt.splat %28 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %31 = tt.addptr %30, %29 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %32:3 = scf.for %arg9 = %c0_i32 to %c16_i32 step %c1_i32 iter_args(%arg10 = %cst_0, %arg11 = %cst_3, %arg12 = %cst) -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>)  : i32 {
      %39 = tt.addptr %15, %arg9 : !tt.ptr<i64>, i32
      %40 = tt.load %39 : !tt.ptr<i64>
      %41 = arith.trunci %40 : i64 to i32
      %42 = arith.muli %41, %c64_i32 : i32
      %43 = arith.cmpi sle, %42, %0 : i32
      %44 = arith.cmpi sge, %42, %c0_i32 : i32
      %45 = arith.andi %43, %44 : i1
      %46:3 = scf.if %45 -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>) {
        %47 = arith.extsi %arg8 : i32 to i64
        %48 = tt.make_tensor_ptr %9, [%c128_i64, %47], [%c1_i64, %c512_i64], [%c0_i32, %42] {order = array<i32: 0, 1>} : <tensor<128x64xbf16>>
        %49 = tt.make_tensor_ptr %10, [%47, %c128_i64], [%c512_i64, %c1_i64], [%42, %25] {order = array<i32: 1, 0>} : <tensor<64x128xbf16>>
        %50 = tt.load %48 {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<128x64xbf16>>
        %51 = tt.load %49 {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<64x128xbf16>>
        %52 = tt.dot %23, %50, %cst_2 : tensor<16x128xbf16> * tensor<128x64xbf16> -> tensor<16x64xf32>
        %53 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
        %54 = tt.splat %42 : i32 -> tensor<64xi32>
        %55 = arith.addi %54, %53 : tensor<64xi32>
        %56 = tt.splat %0 : i32 -> tensor<64xi32>
        %57 = arith.cmpi sge, %56, %55 : tensor<64xi32>
        %58 = tt.expand_dims %57 {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
        %59 = tt.broadcast %58 : tensor<1x64xi1> -> tensor<16x64xi1>
        %60 = arith.select %59, %52, %cst_1 : tensor<16x64xi1>, tensor<16x64xf32>
        %61 = "tt.reduce"(%60) <{axis = 1 : i32}> ({
        ^bb0(%arg13: f32, %arg14: f32):
          %77 = arith.maxnumf %arg13, %arg14 : f32
          tt.reduce.return %77 : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %62 = arith.maxnumf %arg11, %61 : tensor<16xf32>
        %63 = arith.subf %arg11, %62 : tensor<16xf32>
        %64 = math.exp %63 : tensor<16xf32>
        %65 = tt.expand_dims %62 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %66 = tt.broadcast %65 : tensor<16x1xf32> -> tensor<16x64xf32>
        %67 = arith.subf %60, %66 : tensor<16x64xf32>
        %68 = math.exp %67 : tensor<16x64xf32>
        %69 = arith.mulf %arg12, %64 : tensor<16xf32>
        %70 = "tt.reduce"(%68) <{axis = 1 : i32}> ({
        ^bb0(%arg13: f32, %arg14: f32):
          %77 = arith.addf %arg13, %arg14 : f32
          tt.reduce.return %77 : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %71 = arith.addf %69, %70 : tensor<16xf32>
        %72 = tt.expand_dims %64 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %73 = tt.broadcast %72 : tensor<16x1xf32> -> tensor<16x128xf32>
        %74 = arith.mulf %arg10, %73 : tensor<16x128xf32>
        %75 = arith.truncf %68 : tensor<16x64xf32> to tensor<16x64xbf16>
        %76 = tt.dot %75, %51, %74 : tensor<16x64xbf16> * tensor<64x128xbf16> -> tensor<16x128xf32>
        scf.yield %76, %62, %71 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      } else {
        scf.yield %arg10, %arg11, %arg12 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      }
      scf.yield %46#0, %46#1, %46#2 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
    }
    %33 = tt.expand_dims %32#2 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %34 = tt.broadcast %33 : tensor<16x1xf32> -> tensor<16x128xf32>
    %35 = arith.divf %32#0, %34 : tensor<16x128xf32>
    %36 = math.log %32#2 : tensor<16xf32>
    %37 = arith.addf %32#1, %36 : tensor<16xf32>
    %38 = arith.truncf %35 : tensor<16x128xf32> to tensor<16x128xbf16>
    tt.store %26, %38 {boundaryCheck = array<i32: 0, 1>} : !tt.ptr<tensor<16x128xbf16>>
    tt.store %31, %37 : tensor<16x!tt.ptr<f32>>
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
    %c512_i64 = arith.constant 512 : i64
    %cst_3 = arith.constant dense<0xFF800000> : tensor<16xf32>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c16_i32 = arith.constant 16 : i32
    %c128_i32 = arith.constant 128 : i32
    %c4_i32 = arith.constant 4 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.get_program_id z : i32
    %3 = arith.divsi %2, %c4_i32 : i32
    %4 = arith.remsi %2, %c4_i32 : i32
    %5 = arith.muli %3, %arg8 : i32
    %6 = arith.muli %5, %c4_i32 : i32
    %7 = arith.addi %6, %4 : i32
    %8 = arith.muli %7, %c128_i32 : i32
    %9 = tt.addptr %arg1, %8 : !tt.ptr<bf16>, i32
    %10 = tt.addptr %arg2, %8 : !tt.ptr<bf16>, i32
    %11 = arith.addi %5, %0 : i32
    %12 = arith.muli %11, %c64_i32 : i32
    %13 = arith.muli %4, %c16_i32 : i32
    %14 = arith.addi %12, %13 : i32
    %15 = tt.addptr %arg6, %14 : !tt.ptr<i64>, i32
    %16 = arith.muli %11, %c8192_i32 : i32
    %17 = tt.addptr %arg0, %16 : !tt.ptr<bf16>, i32
    %18 = tt.make_tensor_ptr %17, [%c64_i64, %c128_i64], [%c128_i64, %c1_i64], [%13, %c0_i32] {order = array<i32: 1, 0>} : <tensor<16x128xbf16>>
    %19 = tt.load %18 {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<16x128xbf16>>
    %20 = arith.extf %19 : tensor<16x128xbf16> to tensor<16x128xf32>
    %21 = tt.splat %arg5 : f32 -> tensor<16x128xf32>
    %22 = arith.mulf %20, %21 : tensor<16x128xf32>
    %23 = arith.truncf %22 : tensor<16x128xf32> to tensor<16x128xbf16>
    %24 = tt.addptr %arg3, %16 : !tt.ptr<bf16>, i32
    %25 = arith.muli %1, %c128_i32 : i32
    %26 = tt.make_tensor_ptr %24, [%c64_i64, %c128_i64], [%c128_i64, %c1_i64], [%13, %25] {order = array<i32: 1, 0>} : <tensor<16x128xbf16>>
    %27 = tt.addptr %arg4, %12 : !tt.ptr<f32>, i32
    %28 = tt.addptr %27, %13 : !tt.ptr<f32>, i32
    %29 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %30 = tt.splat %28 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %31 = tt.addptr %30, %29 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %32:3 = scf.for %arg9 = %c0_i32 to %c16_i32 step %c1_i32 iter_args(%arg10 = %cst_0, %arg11 = %cst_3, %arg12 = %cst) -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>)  : i32 {
      %39 = tt.addptr %15, %arg9 : !tt.ptr<i64>, i32
      %40 = tt.load %39 : !tt.ptr<i64>
      %41 = arith.trunci %40 : i64 to i32
      %42 = arith.muli %41, %c64_i32 : i32
      %43 = arith.cmpi sle, %42, %0 : i32
      %44 = arith.cmpi sge, %42, %c0_i32 : i32
      %45 = arith.andi %43, %44 : i1
      %46:3 = scf.if %45 -> (tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>) {
        %47 = arith.extsi %arg8 : i32 to i64
        %48 = tt.make_tensor_ptr %9, [%c128_i64, %47], [%c1_i64, %c512_i64], [%c0_i32, %42] {order = array<i32: 0, 1>} : <tensor<128x64xbf16>>
        %49 = tt.make_tensor_ptr %10, [%47, %c128_i64], [%c512_i64, %c1_i64], [%42, %25] {order = array<i32: 1, 0>} : <tensor<64x128xbf16>>
        %50 = tt.load %48 {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<128x64xbf16>>
        %51 = tt.load %49 {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<64x128xbf16>>
        %extra = tt.load %48 {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<128x64xbf16>>
        %52 = tt.dot %23, %50, %cst_2 : tensor<16x128xbf16> * tensor<128x64xbf16> -> tensor<16x64xf32>
        %53 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
        %54 = tt.splat %42 : i32 -> tensor<64xi32>
        %55 = arith.addi %54, %53 : tensor<64xi32>
        %56 = tt.splat %0 : i32 -> tensor<64xi32>
        %57 = arith.cmpi sge, %56, %55 : tensor<64xi32>
        %58 = tt.expand_dims %57 {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
        %59 = tt.broadcast %58 : tensor<1x64xi1> -> tensor<16x64xi1>
        %60 = arith.select %59, %52, %cst_1 : tensor<16x64xi1>, tensor<16x64xf32>
        %61 = "tt.reduce"(%60) <{axis = 1 : i32}> ({
        ^bb0(%arg13: f32, %arg14: f32):
          %77 = arith.maxnumf %arg13, %arg14 : f32
          tt.reduce.return %77 : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %62 = arith.maxnumf %arg11, %61 : tensor<16xf32>
        %63 = arith.subf %arg11, %62 : tensor<16xf32>
        %64 = math.exp %63 : tensor<16xf32>
        %65 = tt.expand_dims %62 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %66 = tt.broadcast %65 : tensor<16x1xf32> -> tensor<16x64xf32>
        %67 = arith.subf %60, %66 : tensor<16x64xf32>
        %68 = math.exp %67 : tensor<16x64xf32>
        %69 = arith.mulf %arg12, %64 : tensor<16xf32>
        %70 = "tt.reduce"(%68) <{axis = 1 : i32}> ({
        ^bb0(%arg13: f32, %arg14: f32):
          %77 = arith.addf %arg13, %arg14 : f32
          tt.reduce.return %77 : f32
        }) : (tensor<16x64xf32>) -> tensor<16xf32>
        %71 = arith.addf %69, %70 : tensor<16xf32>
        %72 = tt.expand_dims %64 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
        %73 = tt.broadcast %72 : tensor<16x1xf32> -> tensor<16x128xf32>
        %74 = arith.mulf %arg10, %73 : tensor<16x128xf32>
        %75 = arith.truncf %68 : tensor<16x64xf32> to tensor<16x64xbf16>
        %76 = tt.dot %75, %51, %74 : tensor<16x64xbf16> * tensor<64x128xbf16> -> tensor<16x128xf32>
        scf.yield %76, %62, %71 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      } else {
        scf.yield %arg10, %arg11, %arg12 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
      }
      scf.yield %46#0, %46#1, %46#2 : tensor<16x128xf32>, tensor<16xf32>, tensor<16xf32>
    }
    %33 = tt.expand_dims %32#2 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %34 = tt.broadcast %33 : tensor<16x1xf32> -> tensor<16x128xf32>
    %35 = arith.divf %32#0, %34 : tensor<16x128xf32>
    %36 = math.log %32#2 : tensor<16xf32>
    %37 = arith.addf %32#1, %36 : tensor<16xf32>
    %38 = arith.truncf %35 : tensor<16x128xf32> to tensor<16x128xbf16>
    tt.store %26, %38 {boundaryCheck = array<i32: 0, 1>} : !tt.ptr<tensor<16x128xbf16>>
    tt.store %31, %37 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
