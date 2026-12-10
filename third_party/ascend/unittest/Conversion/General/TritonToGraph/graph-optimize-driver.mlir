// RUN: triton-opt --split-input-file --verify-each %s -graph-optimize='rule-mask=0 max-rewrites-per-function=1' -o - | FileCheck %s
// RUN: triton-opt --split-input-file --verify-each %s -graph-optimize='rule-mask=512 ub-capacity-bytes=262144' -o - | FileCheck %s
// RUN: triton-opt --split-input-file --verify-each %s -graph-optimize -graph-optimize -o - | FileCheck %s

// CHECK-LABEL: tt.func @graph_optimize_first()
tt.func @graph_optimize_first() {
  // CHECK-NEXT: tt.return
  tt.return
  // CHECK-NEXT: }
}

// -----

// CHECK-LABEL: tt.func @graph_optimize_second(
tt.func @graph_optimize_second(%value: i32) -> i32 {
  // CHECK-NEXT: tt.return %{{.*}} : i32
  tt.return %value : i32
  // CHECK-NEXT: }
}

// -----

// Keep the reduction when lifting the program ID would require reshaping the
// tensorized load result. A rejected candidate must leave the launch grid intact.
// CHECK: module attributes {hacc.target = #hacc.target<"Ascend960DT_968B7">}
// CHECK-LABEL: tt.func public @merge_reshape(
module attributes {hacc.target = #hacc.target<"Ascend960DT_968B7">} {
  tt.func public @merge_reshape(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>,
                               %head_stride: i32, %batch_stride: i32) {
    %batch = tt.get_program_id x : i32
    %head = tt.get_program_id y : i32
    %head_offset = arith.muli %head, %head_stride : i32
    %input_base = tt.addptr %src, %head_offset : !tt.ptr<i32>, i32
    %input_range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %input_splat = tt.splat %input_base : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %input_ptr = tt.addptr %input_splat, %input_range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %input = tt.load %input_ptr : tensor<16x!tt.ptr<i32>>
    // CHECK: tt.reshape {{.*}} : tensor<16xi32> -> tensor<2x8xi32>
    %rows = tt.reshape %input : tensor<16xi32> -> tensor<2x8xi32>
    // CHECK: "tt.reduce"({{.*}}) <{axis = 0 : i32}>
    %sum = "tt.reduce"(%rows) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %result = arith.addi %a, %b : i32
      tt.reduce.return %result : i32
    }) : (tensor<2x8xi32>) -> tensor<8xi32>
    %batch_offset = arith.muli %batch, %batch_stride : i32
    %output_head = tt.addptr %dst, %head_offset : !tt.ptr<i32>, i32
    %output_base = tt.addptr %output_head, %batch_offset : !tt.ptr<i32>, i32
    %output_range = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %output_splat = tt.splat %output_base : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %output_ptr = tt.addptr %output_splat, %output_range : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    // CHECK: tt.store {{.*}} : tensor<8x!tt.ptr<i32>>
    tt.store %output_ptr, %sum : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
