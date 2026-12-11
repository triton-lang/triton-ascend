// RUN: triton-opt --triton-memory-access %s -o %t.memory 2>%t.diag
// RUN: FileCheck %s --check-prefix=DIAG --implicit-check-not="aligned-store:1:1: warning:" < %t.diag
// RUN: FileCheck %s --check-prefixes=MEM,IR < %t.memory
// RUN: triton-opt --triton-memory-access --triton-to-linalg %s -o %t.linalg 2>%t.diag
// RUN: FileCheck %s --check-prefix=DIAG --implicit-check-not="aligned-store:1:1: warning:" < %t.diag
// RUN: FileCheck %s --check-prefixes=FINAL,IR < %t.linalg

// Loaded byte offsets require the caller's guarantee. The store uses 4*i bytes.
// DIAG: indirect-load:1:1: warning: cannot prove that all offsets of this widening pointer bitcast are divisible by 4 in source elements. Ensure divisibility at runtime
// MEM-LABEL: tt.func public @copy_indirect_words(
// FINAL-LABEL: func.func @copy_indirect_words(
// IR-SAME: %[[INDICES:[a-zA-Z0-9_]+]]: memref<?xi32>
// MEM: %[[FOURS:.*]] = arith.constant dense<4> : tensor<8xi64>
// FINAL: %[[FOUR:.*]] = arith.constant 4 : i64
// FINAL: %[[FOURS:.*]] = linalg.fill ins(%[[FOUR]] : i64)
// IR: %[[VIEW:.*]] = memref.reinterpret_cast %[[INDICES]] to offset: [0], sizes: [8], strides: [1]
// IR: memref.copy %[[VIEW]], %[[BUFFER:[a-zA-Z0-9_]+]]
// IR: %[[BYTES:.*]] = bufferization.to_tensor %[[BUFFER]]
// IR: %[[WIDE:.*]] = arith.extsi %[[BYTES]] : tensor<8xi32> to tensor<8xi64>
// IR: %[[WORDS:.*]] = arith.divsi %[[WIDE]], %[[FOURS]] : tensor<8xi64>
// IR: tensor.extract %[[WORDS]][
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @copy_indirect_words(%src: !tt.ptr<i8>, %dst: !tt.ptr<i8>, %indices: !tt.ptr<i32>) {
    %lanes = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %indices_base = tt.splat %indices : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %indices_ptr = tt.addptr %indices_base, %lanes : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %offsets = tt.load %indices_ptr : tensor<8x!tt.ptr<i32>>
    %src_base = tt.splat %src : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
    %bytes = tt.addptr %src_base, %offsets : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
    %words = tt.bitcast %bytes : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>> loc("indirect-load":1:1)
    %values = tt.load %words : tensor<8x!tt.ptr<i32>>
    %four = arith.constant dense<4> : tensor<8xi32>
    %aligned = arith.muli %lanes, %four : tensor<8xi32>
    %dst_base = tt.splat %dst : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
    %out_bytes = tt.addptr %dst_base, %aligned : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
    %out = tt.bitcast %out_bytes : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>> loc("aligned-store":1:1)
    tt.store %out, %values : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
