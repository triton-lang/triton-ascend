// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=true' --split-input-file | FileCheck %s --check-prefix=ON-CHECK
// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=false' --split-input-file | FileCheck %s --check-prefix=OFF-CHECK

// isSimtScan() decides which tt.scan ops are routed to the SIMT scan
// templates; the observable signal is the converted func.func carrying
// parallel_mode = "mix_simd_simt" (vs "simd").
//
// Routed:
//   - cumsum (single arith.addf/arith.addi body) collapsed to 1-D
//   - >=16-bit cumprod (single arith.mulf/arith.muli body) collapsed to 1-D
//   - >=16-bit cumprod scanning the innermost axis of any rank (the last-axis
//     2D/3D templates are SIMT chain kernels; their async_invoke entries fault
//     in a pure SIMD kernel)
// Not routed (stay SIMD):
//   - 8-bit cumprod (scalar path in the template library)
//   - cumprod on a non-innermost axis
//   - multi-dim cumsum (only the 1-D collapse is SIMT)
//   - combine bodies that are not a single add or mul

// ON-CHECK-LABEL: func.func @cumsum_1d_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumsum_1d_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumsum_1d_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<f32>>
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.addf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<1024xf32>) -> tensor<1024xf32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_addrs, %0 : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumsum_1d_i32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumsum_1d_i32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumsum_1d_i32(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<i32>>
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %1 = arith.addi %a, %b : i32
      tt.scan.return %1 : i32
    }) : (tensor<1024xi32>) -> tensor<1024xi32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
    tt.store %out_addrs, %0 : tensor<1024x!tt.ptr<i32>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumprod_1d_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_1d_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_1d_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<f32>>
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<1024xf32>) -> tensor<1024xf32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_addrs, %0 : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumprod_2d_innermost_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_2d_innermost_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_2d_innermost_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<f32>>
    %in2d = tt.reshape %input : tensor<1024xf32> -> tensor<8x128xf32>
    %0 = "tt.scan"(%in2d) <{axis = 1 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<8x128xf32>) -> tensor<8x128xf32>
    %res1d = tt.reshape %0 : tensor<8x128xf32> -> tensor<1024xf32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_addrs, %res1d : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumprod_3d_innermost_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_3d_innermost_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_3d_innermost_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offsets = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
    %input = tt.load %in_addrs : tensor<2048x!tt.ptr<f32>>
    %in2d = tt.reshape %input : tensor<2048xf32> -> tensor<2x4x256xf32>
    %0 = "tt.scan"(%in2d) <{axis = 2 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<2x4x256xf32>) -> tensor<2x4x256xf32>
    %res1d = tt.reshape %0 : tensor<2x4x256xf32> -> tensor<2048xf32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
    tt.store %out_addrs, %res1d : tensor<2048x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumprod_1d_bf16
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_1d_bf16
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_1d_bf16(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<bf16>>
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: bf16, %b: bf16):
      %1 = arith.mulf %a, %b : bf16
      tt.scan.return %1 : bf16
    }) : (tensor<1024xbf16>) -> tensor<1024xbf16>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    tt.store %out_addrs, %0 : tensor<1024x!tt.ptr<bf16>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumprod_1d_i8
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @cumprod_1d_i8
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_1d_i8(%arg0: !tt.ptr<i8>, %arg1: !tt.ptr<i8>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<i8> -> tensor<1024x!tt.ptr<i8>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<i8>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<i8>>
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %1 = arith.muli %a, %b : i8
      tt.scan.return %1 : i8
    }) : (tensor<1024xi8>) -> tensor<1024xi8>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<i8> -> tensor<1024x!tt.ptr<i8>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<i8>>, tensor<1024xi32>
    tt.store %out_addrs, %0 : tensor<1024x!tt.ptr<i8>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumprod_2d_outer_f32
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @cumprod_2d_outer_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_2d_outer_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<f32>>
    %in2d = tt.reshape %input : tensor<1024xf32> -> tensor<16x64xf32>
    %0 = "tt.scan"(%in2d) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<16x64xf32>) -> tensor<16x64xf32>
    %res1d = tt.reshape %0 : tensor<16x64xf32> -> tensor<1024xf32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_addrs, %res1d : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @cumsum_2d_f32
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @cumsum_2d_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumsum_2d_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<f32>>
    %in2d = tt.reshape %input : tensor<1024xf32> -> tensor<8x128xf32>
    %0 = "tt.scan"(%in2d) <{axis = 1 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.addf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<8x128xf32>) -> tensor<8x128xf32>
    %res1d = tt.reshape %0 : tensor<8x128xf32> -> tensor<1024xf32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_addrs, %res1d : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// ON-CHECK-LABEL: func.func @scan_compound_body
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @scan_compound_body
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @scan_compound_body(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in_ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %in_addrs = tt.addptr %in_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %input = tt.load %in_addrs : tensor<1024x!tt.ptr<f32>>
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      %2 = arith.addf %1, %b : f32
      tt.scan.return %2 : f32
    }) : (tensor<1024xf32>) -> tensor<1024xf32>
    %out_ptrs = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_addrs = tt.addptr %out_ptrs, %offsets : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_addrs, %0 : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// Multi-result tt.scan with one live arith.addi routes to ScanConverter::
// convertToTargetOpExtended rather than SIMT scan templates, so parallel_mode
// must remain "simd".
// ON-CHECK-LABEL: func.func @scan_pair_single_addi
// ON-CHECK-SAME: parallel_mode = "simd"
// ON-CHECK-NOT: tt.scan
// ON-CHECK: scf.for
// ON-CHECK-NOT: tt.scan
// ON-CHECK: return
// OFF-CHECK-LABEL: func.func @scan_pair_single_addi
// OFF-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-NOT: tt.scan
// OFF-CHECK: scf.for
// OFF-CHECK-NOT: tt.scan
// OFF-CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @scan_pair_single_addi(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<i32>, %arg3: !tt.ptr<i32>) {
    %offsets = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x_base = tt.splat %arg0 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %x_ptrs = tt.addptr %x_base, %offsets : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %y_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %y_ptrs = tt.addptr %y_base, %offsets : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %x_ptrs : tensor<4x!tt.ptr<i32>>
    %y = tt.load %y_ptrs : tensor<4x!tt.ptr<i32>>
    %0:2 = "tt.scan"(%x, %y) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i32, %a1: i32, %b0: i32, %b1: i32):
      %sum = arith.addi %a0, %b0 : i32
      tt.scan.return %sum, %b1 : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    %out0_base = tt.splat %arg2 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %out0_ptrs = tt.addptr %out0_base, %offsets : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %out1_base = tt.splat %arg3 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %out1_ptrs = tt.addptr %out1_base, %offsets : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %out0_ptrs, %0#0 : tensor<4x!tt.ptr<i32>>
    tt.store %out1_ptrs, %0#1 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
