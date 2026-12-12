// RUN: triton-opt --triton-to-annotation '--triton-memory-access=compile-on-910-95=true compile-mode=simd' --triton-to-hivm --triton-to-hfusion --triton-to-llvm --bubble-up-operation '--triton-to-linalg=global-kernel=false named-ops=True enable-nd2nz-on-vector=False compile-on-910-95=true' --split-input-file %s | FileCheck %s

module {
		tt.func public @tt_clamp_3d(%arg0: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
		%cst = arith.constant dense<4> : tensor<1x29x1xi32>
		%cst_0 = arith.constant dense<4> : tensor<2x1x1xi32>
		%cst_1 = arith.constant dense<29> : tensor<2x1x1xi32>
		%c4_i32 = arith.constant 4 : i32
		%c29_i32 = arith.constant 29 : i32
		%c2_i32 = arith.constant 2 : i32
		%0 = tt.get_program_id x : i32
		%1 = arith.muli %0, %c2_i32 : i32
		%2 = tt.get_program_id y : i32
		%3 = arith.muli %2, %c29_i32 : i32
		%4 = tt.get_program_id z : i32
		%5 = arith.muli %4, %c4_i32 : i32
		%6 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
		%7 = tt.splat %1 : i32 -> tensor<2xi32>
		%8 = arith.addi %6, %7 : tensor<2xi32>
		%9 = tt.make_range {end = 29 : i32, start = 0 : i32} : tensor<29xi32>
		%10 = tt.splat %3 : i32 -> tensor<29xi32>
		%11 = arith.addi %9, %10 : tensor<29xi32>
		%12 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
		%13 = tt.splat %5 : i32 -> tensor<4xi32>
		%14 = arith.addi %12, %13 : tensor<4xi32>
		%15 = tt.expand_dims %8 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
		%16 = tt.expand_dims %15 {axis = 2 : i32} : tensor<2x1xi32> -> tensor<2x1x1xi32>
		%17 = arith.muli %16, %cst_1 : tensor<2x1x1xi32>
		%18 = arith.muli %17, %cst_0 : tensor<2x1x1xi32>
		%19 = tt.expand_dims %11 {axis = 0 : i32} : tensor<29xi32> -> tensor<1x29xi32>
		%20 = tt.expand_dims %19 {axis = 2 : i32} : tensor<1x29xi32> -> tensor<1x29x1xi32>
		%21 = arith.muli %20, %cst : tensor<1x29x1xi32>
		%22 = tt.broadcast %18 : tensor<2x1x1xi32> -> tensor<2x29x1xi32>
		%23 = tt.broadcast %21 : tensor<1x29x1xi32> -> tensor<2x29x1xi32>
		%24 = arith.addi %22, %23 : tensor<2x29x1xi32>
		%25 = tt.expand_dims %14 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
		%26 = tt.expand_dims %25 {axis = 1 : i32} : tensor<1x4xi32> -> tensor<1x1x4xi32>
		%27 = tt.broadcast %24 : tensor<2x29x1xi32> -> tensor<2x29x4xi32>
		%28 = tt.broadcast %26 : tensor<1x1x4xi32> -> tensor<2x29x4xi32>
		%29 = arith.addi %27, %28 : tensor<2x29x4xi32>
		%30 = tt.splat %arg0 : !tt.ptr<f8E4M3FN> -> tensor<2x29x4x!tt.ptr<f8E4M3FN>>
		%31 = tt.addptr %30, %29 : tensor<2x29x4x!tt.ptr<f8E4M3FN>>, tensor<2x29x4xi32>
		%32 = tt.load %31 : tensor<2x29x4x!tt.ptr<f8E4M3FN>>
		%33 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<2x29x4x!tt.ptr<f32>>
		%34 = tt.addptr %33, %29 : tensor<2x29x4x!tt.ptr<f32>>, tensor<2x29x4xi32>
		%35 = tt.load %34 : tensor<2x29x4x!tt.ptr<f32>>
		%36 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<2x29x4x!tt.ptr<f32>>
		%37 = tt.addptr %36, %29 : tensor<2x29x4x!tt.ptr<f32>>, tensor<2x29x4xi32>
		%38 = tt.load %37 : tensor<2x29x4x!tt.ptr<f32>>
		%39 = tt.fp_to_fp %32 : tensor<2x29x4xf8E4M3FN> -> tensor<2x29x4xf32>
		%40 = tt.clampf %39, %35, %38, propagateNan = none : tensor<2x29x4xf32>
		%41 = tt.splat %arg1 : !tt.ptr<f8E4M3FN> -> tensor<2x29x4x!tt.ptr<f8E4M3FN>>
		%42 = tt.addptr %41, %29 : tensor<2x29x4x!tt.ptr<f8E4M3FN>>, tensor<2x29x4xi32>
		%43 = tt.fp_to_fp %40, rounding = rtne : tensor<2x29x4xf32> -> tensor<2x29x4xf8E4M3FN>
		tt.store %42, %43 : tensor<2x29x4x!tt.ptr<f8E4M3FN>>
		tt.return
	}
}

// CHECK-LABEL: func.func @tt_clamp_3d(
// CHECK: %[[F8_PTR:.*]] = memref.reinterpret_cast %arg2 {{.*}} sizes: [2, 29, 4], strides: [116, 4, 1]
// CHECK: %[[ALLOC_F8:.*]] = memref.alloc() : memref<2x29x4xf8E4M3FN>
// CHECK: memref.copy %[[F8_PTR]], %[[ALLOC_F8]]
// CHECK: %[[TENSOR_F8:.*]] = bufferization.to_tensor %[[ALLOC_F8]]
// CHECK: %[[MIN_PTR:.*]] = memref.reinterpret_cast %arg4 {{.*}} sizes: [2, 29, 4], strides: [116, 4, 1]
// CHECK: %[[ALLOC_MIN:.*]] = memref.alloc() : memref<2x29x4xf32>
// CHECK: memref.copy %[[MIN_PTR]], %[[ALLOC_MIN]]
// CHECK: %[[TENSOR_MIN:.*]] = bufferization.to_tensor %[[ALLOC_MIN]]
// CHECK: %[[MAX_PTR:.*]] = memref.reinterpret_cast %arg5 {{.*}} sizes: [2, 29, 4], strides: [116, 4, 1]
// CHECK: %[[ALLOC_MAX:.*]] = memref.alloc() : memref<2x29x4xf32>
// CHECK: memref.copy %[[MAX_PTR]], %[[ALLOC_MAX]]
// CHECK: %[[TENSOR_MAX:.*]] = bufferization.to_tensor %[[ALLOC_MAX]]
// CHECK: %[[WIDE:.*]] = arith.extf %[[TENSOR_F8]] {round_mode = #hfusion.round_mode<rint>} : tensor<2x29x4xf8E4M3FN> to tensor<2x29x4xf32>
// CHECK: %[[LOWER:.*]] = arith.maxnumf %[[WIDE]], %[[TENSOR_MIN]] : tensor<2x29x4xf32>
// CHECK: %[[UPPER:.*]] = arith.minnumf %[[LOWER]], %[[TENSOR_MAX]] : tensor<2x29x4xf32>
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg3 {{.*}} sizes: [2, 29, 4], strides: [116, 4, 1]
// CHECK: %[[NARROW:.*]] = arith.truncf %[[UPPER]] {enable_saturate = true, round_mode = #hfusion.round_mode<rint>} : tensor<2x29x4xf32> to tensor<2x29x4xf8E4M3FN>
// CHECK: bufferization.materialize_in_destination %[[NARROW]] in writable %[[DST]]

// -----
