// Copyright 2025 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// RUN: triton-opt --add-block-id-for-control-ops --data-dependency-analysis --inter-core-transfer-and-sync --remove-ssbuf-attr %s | FileCheck %s

// Only the alignment padding carries the marker after pipeline cleanup.
// CHECK-LABEL: func.func @pad_v2c
// CHECK: %[[RHS:.*]] = tensor.insert_slice {{.*}}[0, 0] [8, 192] [1, 1] : tensor<8x192xf32> into tensor<56x192xf32>
// CHECK: %[[PAD:.*]] = tensor.insert_slice %[[RHS]] into {{.*}}[0, 0] [56, 192] [1, 1] {hivm.convert_layout_padding} : tensor<56x192xf32> into tensor<64x192xf32>
// CHECK: tensor.reshape %[[PAD]](
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @pad_v2c(%head: tensor<8x192xf32>, %base: tensor<56x192xf32>, %lhs: tensor<32x56xf32>, %acc: tensor<32x192xf32>) {
    %rhs = tensor.insert_slice %head into %base[0, 0] [8, 192] [1, 1] {ssbuffer.block_id = 0 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8x192xf32> into tensor<56x192xf32>
    %mm = linalg.matmul {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%lhs, %rhs : tensor<32x56xf32>, tensor<56x192xf32>) outs(%acc : tensor<32x192xf32>) -> tensor<32x192xf32>
    return
  }
}
