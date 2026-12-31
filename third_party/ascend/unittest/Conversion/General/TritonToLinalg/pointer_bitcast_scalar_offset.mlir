// RUN: split-file %s %t
// RUN: not triton-opt --triton-memory-access --triton-to-linalg %t/nondiv.mlir 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: triton-opt --triton-memory-access --triton-to-linalg --canonicalize %t/aligned.mlir -o %t/aligned.out 2>%t/aligned.diag
// RUN: FileCheck %s --check-prefix=ALIGNED < %t/aligned.out
// RUN: FileCheck %s --check-prefix=QUIET --allow-empty < %t/aligned.diag
// RUN: triton-opt --triton-memory-access --triton-to-linalg %t/dynamic.mlir -o %t/dynamic.out 2>%t/dynamic.diag
// RUN: FileCheck %s --check-prefix=WARN < %t/dynamic.diag
// RUN: FileCheck %s --check-prefix=DYNAMIC < %t/dynamic.out

// ERROR: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 5
//--- nondiv.mlir

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @static_nondiv(%src: !tt.ptr<i8>, %out: !tt.ptr<i32>) {
    %five = arith.constant 5 : i32
    %shifted = tt.addptr %src, %five : !tt.ptr<i8>, i32
    %view = tt.bitcast %shifted : !tt.ptr<i8> -> !tt.ptr<i32>
    %value = tt.load %view : !tt.ptr<i32>
    tt.store %out, %value : !tt.ptr<i32>
    tt.return
  }
}

//--- aligned.mlir
// QUIET-NOT: warning: cannot prove
// ALIGNED-LABEL: func.func @static_divisible(
// ALIGNED-SAME: %[[SRC:[a-zA-Z0-9_]+]]: memref<?xi8> {tt.tensor_kind
// ALIGNED-DAG: %[[FOUR:.*]] = arith.constant 4 : i64
// ALIGNED-DAG: %[[PTR:.*]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<?xi8>
// ALIGNED: %[[BASE:.*]] = arith.index_cast %[[PTR]] : index to i64
// ALIGNED: %[[ADDR:.*]] = arith.addi %[[BASE]], %[[FOUR]] : i64
// ALIGNED: %[[WORD:.*]] = hivm.hir.pointer_cast(%[[ADDR]]) {{.*}} : memref<?xi32>
// ALIGNED: %[[VIEW:.*]] = memref.reinterpret_cast %[[WORD]] to offset: [0], sizes: [1], strides: [1]
// ALIGNED: memref.load %[[VIEW]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @static_divisible(%src: !tt.ptr<i8>, %out: !tt.ptr<i32>) {
    %four = arith.constant 4 : i32
    %shifted = tt.addptr %src, %four : !tt.ptr<i8>, i32
    %view = tt.bitcast %shifted : !tt.ptr<i8> -> !tt.ptr<i32>
    %value = tt.load %view : !tt.ptr<i32>
    tt.store %out, %value : !tt.ptr<i32>
    tt.return
  }
}

//--- dynamic.mlir
// WARN: warning: cannot prove that all offsets of this widening pointer bitcast are divisible by 4 in source elements
// DYNAMIC-LABEL: func.func @dynamic_offset(
// DYNAMIC-SAME: %[[OUT:[a-zA-Z0-9_]+]]: memref<?xi32>
// DYNAMIC-SAME: %[[BYTES:[a-zA-Z0-9_]+]]: i32
// DYNAMIC-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// DYNAMIC-DAG: %[[OFFSET:.*]] = arith.index_cast %[[BYTES]] : i32 to index
// DYNAMIC: %[[WORDS:.*]] = arith.divsi %[[OFFSET]], %[[FOUR]] : index
// DYNAMIC: memref.load {{.*}} : memref<1xi32
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @dynamic_offset(%src: !tt.ptr<i8>, %out: !tt.ptr<i32>, %offset: i32) {
    %shifted = tt.addptr %src, %offset : !tt.ptr<i8>, i32
    %view = tt.bitcast %shifted : !tt.ptr<i8> -> !tt.ptr<i32>
    %value = tt.load %view : !tt.ptr<i32>
    tt.store %out, %value : !tt.ptr<i32>
    tt.return
  }
}
