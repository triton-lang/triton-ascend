// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --split-input-file %s | FileCheck %s
// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --split-input-file %s | FileCheck %s --check-prefix=NO-ADVANCE

// NO-ADVANCE: module
// NO-ADVANCE-NOT: tt.advance
// NO-ADVANCE-LABEL: tt.func public @for_block_ptr_invariant_delta_carried
// NO-ADVANCE-NOT: tt.advance
// NO-ADVANCE-NOT: tt.int_to_ptr
// NO-ADVANCE: tt.return
// NO-ADVANCE-NOT: tt.advance

module {
  tt.func public @for_block_ptr_dynamic_step(%base: !tt.ptr<f16>, %ub: index) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %final = scf.for %iv = %c0 to %ub step %c1 iter_args(%ptr = %ptr0) -> (!tt.ptr<tensor<32xf16>>) {
      %iv_i32 = arith.index_cast %iv : index to i32
      %next = tt.advance %ptr, [%iv_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %next : !tt.ptr<tensor<32xf16>>
    }
    tt.return %final : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @for_block_ptr_dynamic_step(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[UB:[^ ,:]+]]: index
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]]) -> (index) {
// CHECK-NOT:     arith.muli
// CHECK:         %[[CUR_ZERO:[^ ,:]+]] = arith.constant 0 : index
// CHECK:         %[[CUR_LOW:[^ ,:]+]] = arith.constant -32 : index
// CHECK:         %[[CUR_CLAMP:[^ ,:]+]] = arith.maxsi %[[OFF]], %[[CUR_LOW]] : index
// CHECK:         %[[CUR_R:[^ ,:]+]] = arith.minsi %[[CUR_CLAMP]], %[[CUR_ZERO]] : index
// CHECK:         %[[CUR_OFFSET:[^ ,:]+]] = arith.index_cast %[[CUR_R]] : index to i32
// CHECK:         %[[CUR_SHIFT:[^ ,:]+]] = arith.subi %[[OFF]], %[[CUR_R]] : index
// CHECK:         %[[CUR_DISP:[^ ,:]+]] = arith.index_cast %[[CUR_SHIFT]] : index to i64
// CHECK:         %[[CUR_POS:[^ ,:]+]] = arith.maxsi %[[OFF]], %[[CUR_ZERO]] : index
// CHECK:         %[[CUR_EXTENT:[^ ,:]+]] = arith.constant 32 : index
// CHECK:         %[[CUR_LEFT:[^ ,:]+]] = arith.subi %[[CUR_EXTENT]], %[[CUR_POS]] : index
// CHECK:         %[[CUR_NONNEG:[^ ,:]+]] = arith.maxsi %[[CUR_LEFT]], %[[CUR_ZERO]] : index
// CHECK:         %[[CUR_BLOCK:[^ ,:]+]] = arith.constant 32 : index
// CHECK:         %[[CUR_REMAINING:[^ ,:]+]] = arith.minsi %[[CUR_NONNEG]], %[[CUR_BLOCK]] : index
// CHECK:         %[[CUR_SHAPE:[^ ,:]+]] = arith.index_cast %[[CUR_REMAINING]] : index to i64
// CHECK:         %[[CUR_ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[CUR_DISP]] : !tt.ptr<f16>, i64
// CHECK:         %[[CURRENT:[^ ,:]+]] = tt.make_tensor_ptr %[[CUR_ADJUSTED]], [%[[CUR_SHAPE]]], [%[[STRIDE]]], [%[[CUR_OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:         %[[IV32:[^ ,:]+]] = arith.index_cast %[[IV]] : index to i32
// CHECK:         %[[WIDE:[^ ,:]+]] = arith.index_cast %[[IV32]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[WIDE]] : index
// CHECK:         scf.yield %[[NEXT]] : index
// CHECK:       }
// CHECK:       %[[ZERO:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[LOW:[^ ,:]+]] = arith.constant -32 : index
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]], %[[LOW]] : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %[[ZERO]] : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[FOR]], %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[POS:[^ ,:]+]] = arith.maxsi %[[FOR]], %[[ZERO]] : index
// CHECK:       %[[EXTENT:[^ ,:]+]] = arith.constant 32 : index
// CHECK:       %[[LEFT:[^ ,:]+]] = arith.subi %[[EXTENT]], %[[POS]] : index
// CHECK:       %[[NONNEG:[^ ,:]+]] = arith.maxsi %[[LEFT]], %[[ZERO]] : index
// CHECK:       %[[BLOCK:[^ ,:]+]] = arith.constant 32 : index
// CHECK:       %[[REMAINING:[^ ,:]+]] = arith.minsi %[[NONNEG]], %[[BLOCK]] : index
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %[[REMAINING]] : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @for_block_ptr_invariant_delta_carried(%base: !tt.ptr<f16>, %ub: index, %stride: i32) -> tensor<32xf16> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %empty_i32 = tt.splat %c0_i32 : i32 -> tensor<32xi32>
    %empty_f16 = arith.sitofp %empty_i32 : tensor<32xi32> to tensor<32xf16>
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %res:2 = scf.for %iv = %c0 to %ub step %c1 iter_args(%ptr = %ptr0, %acc = %empty_f16) -> (!tt.ptr<tensor<32xf16>>, tensor<32xf16>) {
      %next = tt.advance %ptr, [%stride] : !tt.ptr<tensor<32xf16>>
      %loaded = tt.load %next : !tt.ptr<tensor<32xf16>>
      scf.yield %next, %loaded : !tt.ptr<tensor<32xf16>>, tensor<32xf16>
    }
    tt.return %res#1 : tensor<32xf16>
  }
}

// CHECK-LABEL: tt.func public @for_block_ptr_invariant_delta_carried(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[UB:[^ ,:]+]]: index, %[[DELTA:[^ ,:]+]]: i32
// CHECK:       %[[BASE_ADDRESS:[^ ,:]+]] = tt.ptr_to_int %[[BASE]]
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[EMPTY:[^ ,:]+]] = arith.sitofp %{{.*}} : tensor<32xi32> to tensor<32xf16>
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]]:2 = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]], %[[ACC:[^ ,:]+]] = %[[EMPTY]]) -> (index, tensor<32xf16>) {
// CHECK-NOT:     arith.muli
// CHECK:         %[[CURRENT:[^ ,:]+]] = tt.make_tensor_ptr %{{[^ ,:]+}}, [%{{[^ ,:]+}}], [%[[STRIDE]]], [%{{[^ ,:]+}}] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK-NOT:     arith.muli
// CHECK-NOT:     arith.index_cast
// CHECK:         %[[WIDE:[^ ,:]+]] = arith.index_cast %[[DELTA]] : i32 to index
// CHECK-NOT:     arith.index_cast
// CHECK-NOT:     arith.muli
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[WIDE]] : index
// CHECK:         %[[ZERO:[^ ,:]+]] = arith.constant 0 : index
// CHECK:         %[[LOW:[^ ,:]+]] = arith.constant -32 : index
// CHECK:         %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[NEXT]], %[[LOW]] : index
// CHECK:         %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %[[ZERO]] : index
// CHECK:         %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:         %[[SHIFT:[^ ,:]+]] = arith.subi %[[NEXT]], %[[R]] : index
// CHECK:         %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:         %[[POS:[^ ,:]+]] = arith.maxsi %[[NEXT]], %[[ZERO]] : index
// CHECK:         %[[EXTENT:[^ ,:]+]] = arith.constant 32 : index
// CHECK:         %[[LEFT:[^ ,:]+]] = arith.subi %[[EXTENT]], %[[POS]] : index
// CHECK:         %[[NONNEG:[^ ,:]+]] = arith.maxsi %[[LEFT]], %[[ZERO]] : index
// CHECK:         %[[BLOCK:[^ ,:]+]] = arith.constant 32 : index
// CHECK:         %[[REMAINING:[^ ,:]+]] = arith.minsi %[[NONNEG]], %[[BLOCK]] : index
// CHECK:         %[[SHAPE:[^ ,:]+]] = arith.index_cast %[[REMAINING]] : index to i64
// CHECK:         %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:         %[[LOAD_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:         %[[LOADED:[^ ,:]+]] = tt.load %[[LOAD_PTR]] : !tt.ptr<tensor<32xf16>>
// CHECK:         scf.yield %[[NEXT]], %[[LOADED]] : index, tensor<32xf16>
// CHECK:       }
// CHECK:       tt.return %[[FOR]]#1 : tensor<32xf16>

// -----

module {
  tt.func public @for_block_ptr_dynamic_bounds_and_step(%base: !tt.ptr<f16>, %lb: index, %ub: index, %step: index, %delta: i32) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %final = scf.for %iv = %lb to %ub step %step iter_args(%ptr = %ptr0) -> (!tt.ptr<tensor<32xf16>>) {
      %next = tt.advance %ptr, [%delta] : !tt.ptr<tensor<32xf16>>
      scf.yield %next : !tt.ptr<tensor<32xf16>>
    }
    tt.return %final : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @for_block_ptr_dynamic_bounds_and_step(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[LB:[^ ,:]+]]: index, %[[UB:[^ ,:]+]]: index, %[[STEP:[^ ,:]+]]: index, %[[DELTA:[^ ,:]+]]: i32
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]]) -> (index) {
// CHECK-NOT:     arith.muli
// CHECK:         %[[WIDE:[^ ,:]+]] = arith.index_cast %[[DELTA]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[WIDE]] : index
// CHECK:         scf.yield %[[NEXT]] : index
// CHECK:       }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]], %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[FOR]], %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @for_block_ptr_iter_arg_delta(%base: !tt.ptr<f16>, %ub: index) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %res:2 = scf.for %iv = %c0 to %ub step %c1 iter_args(%ptr = %ptr0, %delta = %c1_i32) -> (!tt.ptr<tensor<32xf16>>, i32) {
      %next_ptr = tt.advance %ptr, [%delta] : !tt.ptr<tensor<32xf16>>
      %next_delta = arith.addi %delta, %c1_i32 : i32
      scf.yield %next_ptr, %next_delta : !tt.ptr<tensor<32xf16>>, i32
    }
    tt.return %res#0 : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @for_block_ptr_iter_arg_delta(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[UB:[^ ,:]+]]: index
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]]:2 = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]], %[[DELTA:[^ ,:]+]] = %[[C1]]) -> (index, i32) {
// CHECK:         %[[WIDE:[^ ,:]+]] = arith.index_cast %[[DELTA]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[WIDE]] : index
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.addi %[[DELTA]], %[[C1]] : i32
// CHECK:         scf.yield %[[NEXT]], %[[NEXT_DELTA]] : index, i32
// CHECK:       }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]]#0, %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[FOR]]#0, %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @for_block_ptr_multidim_delta(%base: !tt.ptr<f16>) -> !tt.ptr<tensor<16x32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %ptr0 = tt.make_tensor_ptr %base, [%c16_i64, %c32_i64], [%c32_i64, %c1_i64], [%c2_i32, %c3_i32] {order = array<i32: 1, 0>} : !tt.ptr<tensor<16x32xf16>>
    %final = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %ptr0) -> (!tt.ptr<tensor<16x32xf16>>) {
      %next = tt.advance %ptr, [%c1_i32, %c2_i32] : !tt.ptr<tensor<16x32xf16>>
      scf.yield %next : !tt.ptr<tensor<16x32xf16>>
    }
    tt.return %final : !tt.ptr<tensor<16x32xf16>>
  }
}

// CHECK-LABEL: tt.func public @for_block_ptr_multidim_delta(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[C3:[^ ,:]+]] = arith.constant 3 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[ROWS:[^ ,:]+]] = arith.constant 16 : i64
// CHECK:       %[[COLS:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[ROWS]], %[[COLS]]], [%[[COLS]], %[[STRIDE]]], [%[[C2]], %[[C3]]] {order = array<i32: 1, 0>} : <tensor<16x32xf16>>
// CHECK:       %[[ROW:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:       %[[COL:[^ ,:]+]] = arith.index_cast %[[C3]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]]:2 = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[ROW]], %[[OFF1:[^ ,:]+]] = %[[COL]]) -> (index, index) {
// CHECK:         %[[NEXT0_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[NEXT0:[^ ,:]+]] = arith.addi %[[OFF]], %[[NEXT0_DELTA]] : index
// CHECK:         %[[NEXT1_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[NEXT1:[^ ,:]+]] = arith.addi %[[OFF1]], %[[NEXT1_DELTA]] : index
// CHECK:         scf.yield %[[NEXT0]], %[[NEXT1]] : index, index
// CHECK:       }
// CHECK:       %[[ROW_ZERO:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[ROW_LOW:[^ ,:]+]] = arith.constant -16 : index
// CHECK:       %[[ROW_CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]]#0, %[[ROW_LOW]] : index
// CHECK:       %[[ROW_R:[^ ,:]+]] = arith.minsi %[[ROW_CLAMP]], %[[ROW_ZERO]] : index
// CHECK:       %[[ROW_OFFSET:[^ ,:]+]] = arith.index_cast %[[ROW_R]] : index to i32
// CHECK:       %[[ROW_SHIFT:[^ ,:]+]] = arith.subi %[[FOR]]#0, %[[ROW_R]] : index
// CHECK:       %[[ROW_DISP:[^ ,:]+]] = arith.index_cast %[[ROW_SHIFT]] : index to i64
// CHECK:       %[[ROW_ELEMENTS:[^ ,:]+]] = arith.muli %[[ROW_DISP]], %[[COLS]] : i64
// CHECK:       %[[ROW_POS:[^ ,:]+]] = arith.maxsi %[[FOR]]#0, %[[ROW_ZERO]] : index
// CHECK:       %[[ROW_EXTENT:[^ ,:]+]] = arith.constant 16 : index
// CHECK:       %[[ROW_LEFT:[^ ,:]+]] = arith.subi %[[ROW_EXTENT]], %[[ROW_POS]] : index
// CHECK:       %[[ROW_NONNEG:[^ ,:]+]] = arith.maxsi %[[ROW_LEFT]], %[[ROW_ZERO]] : index
// CHECK:       %[[ROW_BLOCK:[^ ,:]+]] = arith.constant 16 : index
// CHECK:       %[[ROW_REMAINING:[^ ,:]+]] = arith.minsi %[[ROW_NONNEG]], %[[ROW_BLOCK]] : index
// CHECK:       %[[ROW_SHAPE:[^ ,:]+]] = arith.index_cast %[[ROW_REMAINING]] : index to i64
// CHECK:       %[[COL_ZERO:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[COL_LOW:[^ ,:]+]] = arith.constant -32 : index
// CHECK:       %[[COL_CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]]#1, %[[COL_LOW]] : index
// CHECK:       %[[COL_R:[^ ,:]+]] = arith.minsi %[[COL_CLAMP]], %[[COL_ZERO]] : index
// CHECK:       %[[COL_OFFSET:[^ ,:]+]] = arith.index_cast %[[COL_R]] : index to i32
// CHECK:       %[[COL_SHIFT:[^ ,:]+]] = arith.subi %[[FOR]]#1, %[[COL_R]] : index
// CHECK:       %[[COL_DISP:[^ ,:]+]] = arith.index_cast %[[COL_SHIFT]] : index to i64
// CHECK:       %[[DISP:[^ ,:]+]] = arith.addi %[[ROW_ELEMENTS]], %[[COL_DISP]] : i64
// CHECK:       %[[COL_POS:[^ ,:]+]] = arith.maxsi %[[FOR]]#1, %[[COL_ZERO]] : index
// CHECK:       %[[COL_EXTENT:[^ ,:]+]] = arith.constant 32 : index
// CHECK:       %[[COL_LEFT:[^ ,:]+]] = arith.subi %[[COL_EXTENT]], %[[COL_POS]] : index
// CHECK:       %[[COL_NONNEG:[^ ,:]+]] = arith.maxsi %[[COL_LEFT]], %[[COL_ZERO]] : index
// CHECK:       %[[COL_BLOCK:[^ ,:]+]] = arith.constant 32 : index
// CHECK:       %[[COL_REMAINING:[^ ,:]+]] = arith.minsi %[[COL_NONNEG]], %[[COL_BLOCK]] : index
// CHECK:       %[[COL_SHAPE:[^ ,:]+]] = arith.index_cast %[[COL_REMAINING]] : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[ROW_SHAPE]], %[[COL_SHAPE]]], [%[[COLS]], %[[STRIDE]]], [%[[ROW_OFFSET]], %[[COL_OFFSET]]] {order = array<i32: 1, 0>} : <tensor<16x32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<16x32xf16>>

// -----

module {
  tt.func public @for_block_ptr_zero_trip(%base: !tt.ptr<f16>) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %final = scf.for %iv = %c4 to %c0 step %c1 iter_args(%ptr = %ptr0) -> (!tt.ptr<tensor<32xf16>>) {
      %next = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %next : !tt.ptr<tensor<32xf16>>
    }
    tt.return %final : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @for_block_ptr_zero_trip(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[UB]] to %[[LB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]]) -> (index) {
// CHECK:         %[[WIDE:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[WIDE]] : index
// CHECK:         scf.yield %[[NEXT]] : index
// CHECK:       }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]], %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[FOR]], %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @while_block_ptr_basic(%base: !tt.ptr<f16>, %n: i32) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %res:2 = scf.while (%i = %c0_i32, %ptr = %ptr0) : (i32, !tt.ptr<tensor<32xf16>>) -> (i32, !tt.ptr<tensor<32xf16>>) {
      %cond = arith.cmpi slt, %i, %n : i32
      scf.condition(%cond) %i, %ptr : i32, !tt.ptr<tensor<32xf16>>
    } do {
    ^bb0(%i_a: i32, %ptr_a: !tt.ptr<tensor<32xf16>>):
      %next_i = arith.addi %i_a, %c1_i32 : i32
      %next_ptr = tt.advance %ptr_a, [%c1_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %next_i, %next_ptr : i32, !tt.ptr<tensor<32xf16>>
    }
    tt.return %res#1 : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @while_block_ptr_basic(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[N:[^ ,:]+]]: i32
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[WHILE:[^ ,:]+]]:2 = scf.while (%[[I:[^ ,:]+]] = %[[C0]], %[[BEFORE:[^ ,:]+]] = %[[INIT]]) : (i32, index) -> (i32, index) {
// CHECK:         %[[TEST:[^ ,:]+]] = arith.cmpi slt, %[[I]], %[[N]] : i32
// CHECK:         scf.condition(%[[TEST]]) %[[I]], %[[BEFORE]] : i32, index
// CHECK:       } do {
// CHECK:       ^bb0(%[[ITER:[^ ,:]+]]: i32, %[[OFF:[^ ,:]+]]: index):
// CHECK:         %[[NEXT_I:[^ ,:]+]] = arith.addi %[[ITER]], %[[C1]] : i32
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[NEXT_DELTA]] : index
// CHECK:         %[[CUR_CLAMP:[^ ,:]+]] = arith.maxsi %[[NEXT]], %{{[^ ,:]+}} : index
// CHECK:         %[[CUR_R:[^ ,:]+]] = arith.minsi %[[CUR_CLAMP]], %{{[^ ,:]+}} : index
// CHECK:         %[[CUR_OFFSET:[^ ,:]+]] = arith.index_cast %[[CUR_R]] : index to i32
// CHECK:         %[[CUR_SHIFT:[^ ,:]+]] = arith.subi %[[NEXT]], %[[CUR_R]] : index
// CHECK:         %[[CUR_DISP:[^ ,:]+]] = arith.index_cast %[[CUR_SHIFT]] : index to i64
// CHECK:         %[[CUR_SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:         %[[CUR_ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[CUR_DISP]] : !tt.ptr<f16>, i64
// CHECK:         %[[CURRENT:[^ ,:]+]] = tt.make_tensor_ptr %[[CUR_ADJUSTED]], [%[[CUR_SHAPE]]], [%[[STRIDE]]], [%[[CUR_OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:         scf.yield %[[NEXT_I]], %[[NEXT]] : i32, index
// CHECK:       }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[WHILE]]#1, %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[WHILE]]#1, %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @if_block_ptr_same_base_offsets(%base: !tt.ptr<f16>, %cond: i1) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %selected = scf.if %cond -> (!tt.ptr<tensor<32xf16>>) {
      %then_ptr = tt.advance %ptr0, [%c1_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %then_ptr : !tt.ptr<tensor<32xf16>>
    } else {
      %else_ptr = tt.advance %ptr0, [%c2_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %else_ptr : !tt.ptr<tensor<32xf16>>
    }
    tt.return %selected : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @if_block_ptr_same_base_offsets(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:         %[[THEN_INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:         %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[THEN:[^ ,:]+]] = arith.addi %[[THEN_INIT]], %[[THEN_DELTA]] : index
// CHECK:         scf.yield %[[THEN]] : index
// CHECK:       } else {
// CHECK:         %[[ELSE_INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:         %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[ELSE:[^ ,:]+]] = arith.addi %[[ELSE_INIT]], %[[ELSE_DELTA]] : index
// CHECK:         scf.yield %[[ELSE]] : index
// CHECK:       }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[SELECTED]], %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[SELECTED]], %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @if_tensor_ptr_same_base_offsets(%base: !tt.ptr<f32>, %cond: i1) -> tensor<4x!tt.ptr<f32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %off1 = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %off2 = tt.splat %c2_i32 : i32 -> tensor<4xi32>
    %splat = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %selected = scf.if %cond -> (tensor<4x!tt.ptr<f32>>) {
      %then_ptr = tt.addptr %splat, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %then_ptr : tensor<4x!tt.ptr<f32>>
    } else {
      %else_ptr = tt.addptr %splat, %off2 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %else_ptr : tensor<4x!tt.ptr<f32>>
    }
    tt.return %selected : tensor<4x!tt.ptr<f32>>
  }
}

// CHECK-LABEL: tt.func public @if_tensor_ptr_same_base_offsets(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[IF:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:         %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         scf.yield %[[THEN_DELTA]] : index
// CHECK:       } else {
// CHECK:         %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         scf.yield %[[ELSE_DELTA]] : index
// CHECK:       }
// CHECK:       %[[PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:       %[[PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[IF]] : index to i64
// CHECK:       %[[PTR_SPLAT:[^ ,:]+]] = tt.splat %[[PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:       %[[PTR:[^ ,:]+]] = tt.addptr %[[PTR_BASE]], %[[PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:       tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>

// -----

module {
  tt.func public @if_tensor_ptr_same_base_chained_addptr(
      %base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1) {
    %then_offset = arith.constant dense<2> : tensor<16xi32>
    %else_offset = arith.constant dense<5> : tensor<16xi32>
    %lane = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %selected = scf.if %cond -> (tensor<16x!tt.ptr<f32>>) {
      %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
      %lane_ptr = tt.addptr %base_tensor, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
      %then_ptr = tt.addptr %lane_ptr, %then_offset : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
      scf.yield %then_ptr : tensor<16x!tt.ptr<f32>>
    } else {
      %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
      %lane_ptr = tt.addptr %base_tensor, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
      %else_ptr = tt.addptr %lane_ptr, %else_offset : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
      scf.yield %else_ptr : tensor<16x!tt.ptr<f32>>
    }
    %output_tensor = tt.splat %output : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %output_ptr = tt.addptr %output_tensor, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %loaded = tt.load %selected : tensor<16x!tt.ptr<f32>>
    tt.store %output_ptr, %loaded : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @if_tensor_ptr_same_base_chained_addptr(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[OUTPUT:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[LANES:[^ ,:]+]] = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
// CHECK:       %[[IF:[^ ,:]+]]:2 = scf.if %[[COND]] -> (tensor<16xi64>, index) {
// CHECK:         %[[THEN_LANES:[^ ,:]+]] = arith.extsi %[[LANES]] : tensor<16xi32> to tensor<16xi64>
// CHECK:         %[[THEN_DELTA:[^ ,:]+]] = arith.constant 2 : index
// CHECK:         scf.yield %[[THEN_LANES]], %[[THEN_DELTA]] : tensor<16xi64>, index
// CHECK:       } else {
// CHECK:         %[[ELSE_LANES:[^ ,:]+]] = arith.extsi %[[LANES]] : tensor<16xi32> to tensor<16xi64>
// CHECK:         %[[ELSE_DELTA:[^ ,:]+]] = arith.constant 5 : index
// CHECK:         scf.yield %[[ELSE_LANES]], %[[ELSE_DELTA]] : tensor<16xi64>, index
// CHECK:       }
// CHECK:       %[[PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
// CHECK:       %[[PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[IF]]#1 : index to i64
// CHECK:       %[[PTR_SPLAT:[^ ,:]+]] = tt.splat %[[PTR_WIDE]] : i64 -> tensor<16xi64>
// CHECK:       %[[PTR_OFF:[^ ,:]+]] = arith.addi %[[IF]]#0, %[[PTR_SPLAT]] : tensor<16xi64>
// CHECK:       %[[PTR:[^ ,:]+]] = tt.addptr %[[PTR_BASE]], %[[PTR_OFF]] : tensor<16x!tt.ptr<f32>>, tensor<16xi64>
// CHECK:       %[[OUT_BASE:[^ ,:]+]] = tt.splat %[[OUTPUT]] : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
// CHECK:       %[[OUT:[^ ,:]+]] = tt.addptr %[[OUT_BASE]], %[[LANES]] : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
// CHECK:       %[[LOADED:[^ ,:]+]] = tt.load %[[PTR]] : tensor<16x!tt.ptr<f32>>
// CHECK:       tt.store %[[OUT]], %[[LOADED]] : tensor<16x!tt.ptr<f32>>

// -----

module {
  tt.func public @while_block_ptr_large_step(%base: !tt.ptr<f16>, %n: i32) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c37_i32 = arith.constant 37 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %ptr0 = tt.make_tensor_ptr %base, [%c128_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %res:2 = scf.while (%i = %c0_i32, %ptr = %ptr0) : (i32, !tt.ptr<tensor<32xf16>>) -> (i32, !tt.ptr<tensor<32xf16>>) {
      %cond = arith.cmpi slt, %i, %n : i32
      scf.condition(%cond) %i, %ptr : i32, !tt.ptr<tensor<32xf16>>
    } do {
    ^bb0(%i_a: i32, %ptr_a: !tt.ptr<tensor<32xf16>>):
      %next_i = arith.addi %i_a, %c1_i32 : i32
      %next_ptr = tt.advance %ptr_a, [%c37_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %next_i, %next_ptr : i32, !tt.ptr<tensor<32xf16>>
    }
    tt.return %res#1 : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @while_block_ptr_large_step(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[N:[^ ,:]+]]: i32
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C37:[^ ,:]+]] = arith.constant 37 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 128 : i64
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[WHILE:[^ ,:]+]]:2 = scf.while (%[[I:[^ ,:]+]] = %[[C0]], %[[BEFORE:[^ ,:]+]] = %[[INIT]]) : (i32, index) -> (i32, index) {
// CHECK:         %[[TEST:[^ ,:]+]] = arith.cmpi slt, %[[I]], %[[N]] : i32
// CHECK:         scf.condition(%[[TEST]]) %[[I]], %[[BEFORE]] : i32, index
// CHECK:       } do {
// CHECK:       ^bb0(%[[ITER:[^ ,:]+]]: i32, %[[OFF:[^ ,:]+]]: index):
// CHECK:         %[[NEXT_I:[^ ,:]+]] = arith.addi %[[ITER]], %[[C1]] : i32
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C37]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[NEXT_DELTA]] : index
// CHECK:         %[[CUR_ZERO:[^ ,:]+]] = arith.constant 0 : index
// CHECK:         %[[CUR_LOW:[^ ,:]+]] = arith.constant -32 : index
// CHECK:         %[[CUR_CLAMP:[^ ,:]+]] = arith.maxsi %[[NEXT]], %[[CUR_LOW]] : index
// CHECK:         %[[CUR_R:[^ ,:]+]] = arith.minsi %[[CUR_CLAMP]], %[[CUR_ZERO]] : index
// CHECK:         %[[CUR_OFFSET:[^ ,:]+]] = arith.index_cast %[[CUR_R]] : index to i32
// CHECK:         %[[CUR_SHIFT:[^ ,:]+]] = arith.subi %[[NEXT]], %[[CUR_R]] : index
// CHECK:         %[[CUR_DISP:[^ ,:]+]] = arith.index_cast %[[CUR_SHIFT]] : index to i64
// CHECK:         %[[CUR_POS:[^ ,:]+]] = arith.maxsi %[[NEXT]], %[[CUR_ZERO]] : index
// CHECK:         %[[CUR_EXTENT:[^ ,:]+]] = arith.constant 128 : index
// CHECK:         %[[CUR_LEFT:[^ ,:]+]] = arith.subi %[[CUR_EXTENT]], %[[CUR_POS]] : index
// CHECK:         %[[CUR_NONNEG:[^ ,:]+]] = arith.maxsi %[[CUR_LEFT]], %[[CUR_ZERO]] : index
// CHECK:         %[[CUR_BLOCK:[^ ,:]+]] = arith.constant 32 : index
// CHECK:         %[[CUR_REMAINING:[^ ,:]+]] = arith.minsi %[[CUR_NONNEG]], %[[CUR_BLOCK]] : index
// CHECK:         %[[CUR_SHAPE:[^ ,:]+]] = arith.index_cast %[[CUR_REMAINING]] : index to i64
// CHECK:         %[[CUR_ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[CUR_DISP]] : !tt.ptr<f16>, i64
// CHECK:         %[[CURRENT:[^ ,:]+]] = tt.make_tensor_ptr %[[CUR_ADJUSTED]], [%[[CUR_SHAPE]]], [%[[STRIDE]]], [%[[CUR_OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:         scf.yield %[[NEXT_I]], %[[NEXT]] : i32, index
// CHECK:       }
// CHECK:       %[[ZERO:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[LOW:[^ ,:]+]] = arith.constant -32 : index
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[WHILE]]#1, %[[LOW]] : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %[[ZERO]] : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[WHILE]]#1, %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[POS:[^ ,:]+]] = arith.maxsi %[[WHILE]]#1, %[[ZERO]] : index
// CHECK:       %[[EXTENT:[^ ,:]+]] = arith.constant 128 : index
// CHECK:       %[[LEFT:[^ ,:]+]] = arith.subi %[[EXTENT]], %[[POS]] : index
// CHECK:       %[[NONNEG:[^ ,:]+]] = arith.maxsi %[[LEFT]], %[[ZERO]] : index
// CHECK:       %[[BLOCK:[^ ,:]+]] = arith.constant 32 : index
// CHECK:       %[[REMAINING:[^ ,:]+]] = arith.minsi %[[NONNEG]], %[[BLOCK]] : index
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %[[REMAINING]] : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @while_tensor_ptr_addptr_step(%base: !tt.ptr<f32>, %n: i32) -> tensor<4x!tt.ptr<f32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %splat = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %res:2 = scf.while (%i = %c0_i32, %ptr = %splat) : (i32, tensor<4x!tt.ptr<f32>>) -> (i32, tensor<4x!tt.ptr<f32>>) {
      %cond = arith.cmpi slt, %i, %n : i32
      scf.condition(%cond) %i, %ptr : i32, tensor<4x!tt.ptr<f32>>
    } do {
    ^bb0(%i_a: i32, %ptr_a: tensor<4x!tt.ptr<f32>>):
      %next_i = arith.addi %i_a, %c1_i32 : i32
      %step = tt.splat %c4_i32 : i32 -> tensor<4xi32>
      %next_ptr = tt.addptr %ptr_a, %step : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %next_i, %next_ptr : i32, tensor<4x!tt.ptr<f32>>
    }
    tt.return %res#1 : tensor<4x!tt.ptr<f32>>
  }
}

// CHECK-LABEL: tt.func public @while_tensor_ptr_addptr_step(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[N:[^ ,:]+]]: i32
// CHECK:       %[[INIT:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C4:[^ ,:]+]] = arith.constant 4 : i32
// CHECK:       %[[WHILE:[^ ,:]+]]:2 = scf.while (%[[I:[^ ,:]+]] = %[[C0]], %[[BEFORE:[^ ,:]+]] = %[[INIT]]) : (i32, index) -> (i32, index) {
// CHECK:         %[[TEST:[^ ,:]+]] = arith.cmpi slt, %[[I]], %[[N]] : i32
// CHECK:         scf.condition(%[[TEST]]) %[[I]], %[[BEFORE]] : i32, index
// CHECK:       } do {
// CHECK:       ^bb0(%[[ITER:[^ ,:]+]]: i32, %[[OFF:[^ ,:]+]]: index):
// CHECK:         %[[NEXT_I:[^ ,:]+]] = arith.addi %[[ITER]], %[[C1]] : i32
// CHECK:         %[[STEP:[^ ,:]+]] = tt.splat %[[C4]] : i32 -> tensor<4xi32>
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C4]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[NEXT_DELTA]] : index
// CHECK:         scf.yield %[[NEXT_I]], %[[NEXT]] : i32, index
// CHECK:       }
// CHECK:       %[[PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:       %[[PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[WHILE]]#1 : index to i64
// CHECK:       %[[PTR_SPLAT:[^ ,:]+]] = tt.splat %[[PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:       %[[PTR:[^ ,:]+]] = tt.addptr %[[PTR_BASE]], %[[PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:       tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>

// -----

module {
  tt.func public @for_tensor_ptr_preserves_wide_loop_offset(%base: !tt.ptr<f32>, %ub: index) -> tensor<4x!tt.ptr<f32>> {
    %c1_i32 = arith.constant 1 : i32
    %c8_i64 = arith.constant 8 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %wide_offset = tt.splat %c8_i64 : i64 -> tensor<4xi64>
    %narrow_step = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %splat = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptr0 = tt.addptr %splat, %wide_offset : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %final = scf.for %iv = %c0 to %ub step %c1 iter_args(%ptr = %ptr0) -> (tensor<4x!tt.ptr<f32>>) {
      %next = tt.addptr %ptr, %narrow_step : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %next : tensor<4x!tt.ptr<f32>>
    }
    tt.return %final : tensor<4x!tt.ptr<f32>>
  }
}

// CHECK-LABEL: tt.func public @for_tensor_ptr_preserves_wide_loop_offset(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[UB:[^ ,:]+]]: index
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C8:[^ ,:]+]] = arith.constant 8 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[WIDE:[^ ,:]+]] = arith.index_cast %[[C8]] : i64 to index
// CHECK:       %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[WIDE]]) -> (index) {
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[NEXT_DELTA]] : index
// CHECK:         scf.yield %[[NEXT]] : index
// CHECK:       }
// CHECK:       %[[PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:       %[[PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[FOR]] : index to i64
// CHECK:       %[[PTR_SPLAT:[^ ,:]+]] = tt.splat %[[PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:       %[[PTR:[^ ,:]+]] = tt.addptr %[[PTR_BASE]], %[[PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:       tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>

// -----

module {
  tt.func public @for_if_block_ptr_same_base_post_advance(%base: !tt.ptr<f16>, %cond: i1) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %final = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %ptr0) -> (!tt.ptr<tensor<32xf16>>) {
      %selected = scf.if %cond -> (!tt.ptr<tensor<32xf16>>) {
        %then_ptr = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<32xf16>>
        scf.yield %then_ptr : !tt.ptr<tensor<32xf16>>
      } else {
        %else_ptr = tt.advance %ptr, [%c3_i32] : !tt.ptr<tensor<32xf16>>
        scf.yield %else_ptr : !tt.ptr<tensor<32xf16>>
      }
      %next = tt.advance %selected, [%c2_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %next : !tt.ptr<tensor<32xf16>>
    }
    tt.return %final : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @for_if_block_ptr_same_base_post_advance(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[C3:[^ ,:]+]] = arith.constant 3 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]]) -> (index) {
// CHECK:         %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:           %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:           %[[THEN:[^ ,:]+]] = arith.addi %[[OFF]], %[[THEN_DELTA]] : index
// CHECK:           scf.yield %[[THEN]] : index
// CHECK:         } else {
// CHECK:           %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C3]] : i32 to index
// CHECK:           %[[ELSE:[^ ,:]+]] = arith.addi %[[OFF]], %[[ELSE_DELTA]] : index
// CHECK:           scf.yield %[[ELSE]] : index
// CHECK:         }
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[SELECTED]], %[[NEXT_DELTA]] : index
// CHECK:         scf.yield %[[NEXT]] : index
// CHECK:       }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]], %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[FOR]], %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @while_if_block_ptr_same_base_post_advance(%base: !tt.ptr<f16>, %n: i32) -> !tt.ptr<tensor<32xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %res:2 = scf.while (%i = %c0_i32, %ptr = %ptr0) : (i32, !tt.ptr<tensor<32xf16>>) -> (i32, !tt.ptr<tensor<32xf16>>) {
      %cond = arith.cmpi slt, %i, %n : i32
      scf.condition(%cond) %i, %ptr : i32, !tt.ptr<tensor<32xf16>>
    } do {
    ^bb0(%i_a: i32, %ptr_a: !tt.ptr<tensor<32xf16>>):
      %is_one = arith.cmpi eq, %i_a, %c1_i32 : i32
      %selected = scf.if %is_one -> (!tt.ptr<tensor<32xf16>>) {
        %then_ptr = tt.advance %ptr_a, [%c3_i32] : !tt.ptr<tensor<32xf16>>
        scf.yield %then_ptr : !tt.ptr<tensor<32xf16>>
      } else {
        %else_ptr = tt.advance %ptr_a, [%c1_i32] : !tt.ptr<tensor<32xf16>>
        scf.yield %else_ptr : !tt.ptr<tensor<32xf16>>
      }
      %next_ptr = tt.advance %selected, [%c2_i32] : !tt.ptr<tensor<32xf16>>
      %next_i = arith.addi %i_a, %c1_i32 : i32
      scf.yield %next_i, %next_ptr : i32, !tt.ptr<tensor<32xf16>>
    }
    tt.return %res#1 : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @while_if_block_ptr_same_base_post_advance(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[N:[^ ,:]+]]: i32
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[C3:[^ ,:]+]] = arith.constant 3 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[WHILE:[^ ,:]+]]:2 = scf.while (%[[I:[^ ,:]+]] = %[[C0]], %[[BEFORE:[^ ,:]+]] = %[[INIT]]) : (i32, index) -> (i32, index) {
// CHECK:         %[[TEST:[^ ,:]+]] = arith.cmpi slt, %[[I]], %[[N]] : i32
// CHECK:         scf.condition(%[[TEST]]) %[[I]], %[[BEFORE]] : i32, index
// CHECK:       } do {
// CHECK:       ^bb0(%[[ITER:[^ ,:]+]]: i32, %[[OFF:[^ ,:]+]]: index):
// CHECK:         %[[COND:[^ ,:]+]] = arith.cmpi eq, %[[ITER]], %[[C1]] : i32
// CHECK:         %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:           %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C3]] : i32 to index
// CHECK:           %[[THEN:[^ ,:]+]] = arith.addi %[[OFF]], %[[THEN_DELTA]] : index
// CHECK:           scf.yield %[[THEN]] : index
// CHECK:         } else {
// CHECK:           %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:           %[[ELSE:[^ ,:]+]] = arith.addi %[[OFF]], %[[ELSE_DELTA]] : index
// CHECK:           scf.yield %[[ELSE]] : index
// CHECK:         }
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[SELECTED]], %[[NEXT_DELTA]] : index
// CHECK:         %[[CUR_CLAMP:[^ ,:]+]] = arith.maxsi %[[NEXT]], %{{[^ ,:]+}} : index
// CHECK:         %[[CUR_R:[^ ,:]+]] = arith.minsi %[[CUR_CLAMP]], %{{[^ ,:]+}} : index
// CHECK:         %[[CUR_OFFSET:[^ ,:]+]] = arith.index_cast %[[CUR_R]] : index to i32
// CHECK:         %[[CUR_SHIFT:[^ ,:]+]] = arith.subi %[[NEXT]], %[[CUR_R]] : index
// CHECK:         %[[CUR_DISP:[^ ,:]+]] = arith.index_cast %[[CUR_SHIFT]] : index to i64
// CHECK:         %[[CUR_SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:         %[[CUR_ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[CUR_DISP]] : !tt.ptr<f16>, i64
// CHECK:         %[[CURRENT:[^ ,:]+]] = tt.make_tensor_ptr %[[CUR_ADJUSTED]], [%[[CUR_SHAPE]]], [%[[STRIDE]]], [%[[CUR_OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:         %[[NEXT_I:[^ ,:]+]] = arith.addi %[[ITER]], %[[C1]] : i32
// CHECK:         scf.yield %[[NEXT_I]], %[[NEXT]] : i32, index
// CHECK:       }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[WHILE]]#1, %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[WHILE]]#1, %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @for_if_tensor_ptr_same_base_post_addptr(%base: !tt.ptr<f32>, %cond: i1) -> tensor<4x!tt.ptr<f32>> {
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %off1 = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %off2 = tt.splat %c2_i32 : i32 -> tensor<4xi32>
    %off3 = tt.splat %c3_i32 : i32 -> tensor<4xi32>
    %splat = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %final = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %splat) -> (tensor<4x!tt.ptr<f32>>) {
      %selected = scf.if %cond -> (tensor<4x!tt.ptr<f32>>) {
        %then_ptr = tt.addptr %ptr, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        scf.yield %then_ptr : tensor<4x!tt.ptr<f32>>
      } else {
        %else_ptr = tt.addptr %ptr, %off3 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        scf.yield %else_ptr : tensor<4x!tt.ptr<f32>>
      }
      %next = tt.addptr %selected, %off2 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %next : tensor<4x!tt.ptr<f32>>
    }
    tt.return %final : tensor<4x!tt.ptr<f32>>
  }
}

// CHECK-LABEL: tt.func public @for_if_tensor_ptr_same_base_post_addptr(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[INIT:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[C3:[^ ,:]+]] = arith.constant 3 : i32
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[POST_STEP:[^ ,:]+]] = tt.splat %[[C2]] : i32 -> tensor<4xi32>
// CHECK:       %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]]) -> (index) {
// CHECK:         %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:           %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:           %[[THEN:[^ ,:]+]] = arith.addi %[[OFF]], %[[THEN_DELTA]] : index
// CHECK:           scf.yield %[[THEN]] : index
// CHECK:         } else {
// CHECK:           %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C3]] : i32 to index
// CHECK:           %[[ELSE:[^ ,:]+]] = arith.addi %[[OFF]], %[[ELSE_DELTA]] : index
// CHECK:           scf.yield %[[ELSE]] : index
// CHECK:         }
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[SELECTED]], %[[NEXT_DELTA]] : index
// CHECK:         scf.yield %[[NEXT]] : index
// CHECK:       }
// CHECK:       %[[PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:       %[[PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[FOR]] : index to i64
// CHECK:       %[[PTR_SPLAT:[^ ,:]+]] = tt.splat %[[PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:       %[[PTR:[^ ,:]+]] = tt.addptr %[[PTR_BASE]], %[[PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:       tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>

// -----

module {
  tt.func public @for_if_block_ptr_load_after_post_advance(%base: !tt.ptr<f16>, %cond: i1) -> tensor<32xf16> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %empty = tt.splat %c0_i32 : i32 -> tensor<32xi32>
    %empty_f16 = arith.sitofp %empty : tensor<32xi32> to tensor<32xf16>
    %ptr0 = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %res:2 = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %ptr0, %acc = %empty_f16) -> (!tt.ptr<tensor<32xf16>>, tensor<32xf16>) {
      %selected = scf.if %cond -> (!tt.ptr<tensor<32xf16>>) {
        %then_ptr = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<32xf16>>
        scf.yield %then_ptr : !tt.ptr<tensor<32xf16>>
      } else {
        %else_ptr = tt.advance %ptr, [%c3_i32] : !tt.ptr<tensor<32xf16>>
        scf.yield %else_ptr : !tt.ptr<tensor<32xf16>>
      }
      %next = tt.advance %selected, [%c2_i32] : !tt.ptr<tensor<32xf16>>
      %loaded = tt.load %next : !tt.ptr<tensor<32xf16>>
      scf.yield %next, %loaded : !tt.ptr<tensor<32xf16>>, tensor<32xf16>
    }
    tt.return %res#1 : tensor<32xf16>
  }
}

// CHECK-LABEL: tt.func public @for_if_block_ptr_load_after_post_advance(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[C3:[^ ,:]+]] = arith.constant 3 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 32 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]]:2 = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]], %[[ACC:[^ ,:]+]] = %{{.*}}) -> (index, tensor<32xf16>) {
// CHECK:         %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:           %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:           %[[THEN:[^ ,:]+]] = arith.addi %[[OFF]], %[[THEN_DELTA]] : index
// CHECK:           scf.yield %[[THEN]] : index
// CHECK:         } else {
// CHECK:           %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C3]] : i32 to index
// CHECK:           %[[ELSE:[^ ,:]+]] = arith.addi %[[OFF]], %[[ELSE_DELTA]] : index
// CHECK:           scf.yield %[[ELSE]] : index
// CHECK:         }
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[SELECTED]], %[[NEXT_DELTA]] : index
// CHECK:         %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[NEXT]], %{{[^ ,:]+}} : index
// CHECK:         %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:         %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:         %[[SHIFT:[^ ,:]+]] = arith.subi %[[NEXT]], %[[R]] : index
// CHECK:         %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:         %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:         %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:         %[[LOAD_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<32xf16>>
// CHECK:         %[[LOADED:[^ ,:]+]] = tt.load %[[LOAD_PTR]] : !tt.ptr<tensor<32xf16>>
// CHECK:         scf.yield %[[NEXT]], %[[LOADED]] : index, tensor<32xf16>
// CHECK:       }
// CHECK:       tt.return %[[FOR]]#1 : tensor<32xf16>

// -----

module {
  tt.func public @for_nested_if_block_ptr_load_after_post_advance(%base: !tt.ptr<f32>, %cond0: i1, %cond1: i1) -> tensor<16xf32> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %empty_i32 = tt.splat %c0_i32 : i32 -> tensor<16xi32>
    %empty_f32 = arith.sitofp %empty_i32 : tensor<16xi32> to tensor<16xf32>
    %ptr0 = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
    %res:2 = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %ptr0, %acc = %empty_f32) -> (!tt.ptr<tensor<16xf32>>, tensor<16xf32>) {
      %selected = scf.if %cond0 -> (!tt.ptr<tensor<16xf32>>) {
        %a = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<16xf32>>
        %inner = scf.if %cond1 -> (!tt.ptr<tensor<16xf32>>) {
          %b = tt.advance %a, [%c2_i32] : !tt.ptr<tensor<16xf32>>
          scf.yield %b : !tt.ptr<tensor<16xf32>>
        } else {
          %b = tt.advance %a, [%c4_i32] : !tt.ptr<tensor<16xf32>>
          scf.yield %b : !tt.ptr<tensor<16xf32>>
        }
        scf.yield %inner : !tt.ptr<tensor<16xf32>>
      } else {
        %a = tt.advance %ptr, [%c3_i32] : !tt.ptr<tensor<16xf32>>
        %inner = scf.if %cond1 -> (!tt.ptr<tensor<16xf32>>) {
          %b = tt.advance %a, [%c1_i32] : !tt.ptr<tensor<16xf32>>
          scf.yield %b : !tt.ptr<tensor<16xf32>>
        } else {
          %b = tt.advance %a, [%c2_i32] : !tt.ptr<tensor<16xf32>>
          scf.yield %b : !tt.ptr<tensor<16xf32>>
        }
        scf.yield %inner : !tt.ptr<tensor<16xf32>>
      }
      %next = tt.advance %selected, [%c1_i32] : !tt.ptr<tensor<16xf32>>
      %loaded = tt.load %next : !tt.ptr<tensor<16xf32>>
      scf.yield %next, %loaded : !tt.ptr<tensor<16xf32>>, tensor<16xf32>
    }
    tt.return %res#1 : tensor<16xf32>
  }
}

// CHECK-LABEL: tt.func public @for_nested_if_block_ptr_load_after_post_advance(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1, %[[INNER:[^ ,:]+]]: i1
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[C3:[^ ,:]+]] = arith.constant 3 : i32
// CHECK:       %[[C4:[^ ,:]+]] = arith.constant 4 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 16 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<16xf32>>
// CHECK:       %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:       %[[FOR:[^ ,:]+]]:2 = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]], %[[ACC:[^ ,:]+]] = %{{.*}}) -> (index, tensor<16xf32>) {
// CHECK:         %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:           %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:           %[[THEN:[^ ,:]+]] = arith.addi %[[OFF]], %[[THEN_DELTA]] : index
// CHECK:           %[[THEN_INNER:[^ ,:]+]] = scf.if %[[INNER]] -> (index) {
// CHECK:             %[[THEN_A_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:             %[[THEN_A:[^ ,:]+]] = arith.addi %[[THEN]], %[[THEN_A_DELTA]] : index
// CHECK:             scf.yield %[[THEN_A]] : index
// CHECK:           } else {
// CHECK:             %[[THEN_B_DELTA:[^ ,:]+]] = arith.index_cast %[[C4]] : i32 to index
// CHECK:             %[[THEN_B:[^ ,:]+]] = arith.addi %[[THEN]], %[[THEN_B_DELTA]] : index
// CHECK:             scf.yield %[[THEN_B]] : index
// CHECK:           }
// CHECK:           scf.yield %[[THEN_INNER]] : index
// CHECK:         } else {
// CHECK:           %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C3]] : i32 to index
// CHECK:           %[[ELSE:[^ ,:]+]] = arith.addi %[[OFF]], %[[ELSE_DELTA]] : index
// CHECK:           %[[ELSE_INNER:[^ ,:]+]] = scf.if %[[INNER]] -> (index) {
// CHECK:             %[[ELSE_A_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:             %[[ELSE_A:[^ ,:]+]] = arith.addi %[[ELSE]], %[[ELSE_A_DELTA]] : index
// CHECK:             scf.yield %[[ELSE_A]] : index
// CHECK:           } else {
// CHECK:             %[[ELSE_B_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:             %[[ELSE_B:[^ ,:]+]] = arith.addi %[[ELSE]], %[[ELSE_B_DELTA]] : index
// CHECK:             scf.yield %[[ELSE_B]] : index
// CHECK:           }
// CHECK:           scf.yield %[[ELSE_INNER]] : index
// CHECK:         }
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[SELECTED]], %[[NEXT_DELTA]] : index
// CHECK:         %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[NEXT]], %{{[^ ,:]+}} : index
// CHECK:         %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:         %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:         %[[SHIFT:[^ ,:]+]] = arith.subi %[[NEXT]], %[[R]] : index
// CHECK:         %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:         %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:         %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f32>, i64
// CHECK:         %[[LOAD_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<16xf32>>
// CHECK:         %[[LOADED:[^ ,:]+]] = tt.load %[[LOAD_PTR]] : !tt.ptr<tensor<16xf32>>
// CHECK:         scf.yield %[[NEXT]], %[[LOADED]] : index, tensor<16xf32>
// CHECK:       }
// CHECK:       tt.return %[[FOR]]#1 : tensor<16xf32>

// -----

module {
  tt.func public @for_nested_if_tensor_ptr_load_after_post_addptr(%base: !tt.ptr<f32>, %cond0: i1, %cond1: i1) -> tensor<4xf32> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %off1 = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %off2 = tt.splat %c2_i32 : i32 -> tensor<4xi32>
    %off3 = tt.splat %c3_i32 : i32 -> tensor<4xi32>
    %off4 = tt.splat %c4_i32 : i32 -> tensor<4xi32>
    %empty_i32 = tt.splat %c0_i32 : i32 -> tensor<4xi32>
    %empty_f32 = arith.sitofp %empty_i32 : tensor<4xi32> to tensor<4xf32>
    %ptr0 = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %res:2 = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %ptr0, %acc = %empty_f32) -> (tensor<4x!tt.ptr<f32>>, tensor<4xf32>) {
      %selected = scf.if %cond0 -> (tensor<4x!tt.ptr<f32>>) {
        %a = tt.addptr %ptr, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %inner = scf.if %cond1 -> (tensor<4x!tt.ptr<f32>>) {
          %b = tt.addptr %a, %off2 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
          scf.yield %b : tensor<4x!tt.ptr<f32>>
        } else {
          %b = tt.addptr %a, %off4 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
          scf.yield %b : tensor<4x!tt.ptr<f32>>
        }
        scf.yield %inner : tensor<4x!tt.ptr<f32>>
      } else {
        %a = tt.addptr %ptr, %off3 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %inner = scf.if %cond1 -> (tensor<4x!tt.ptr<f32>>) {
          %b = tt.addptr %a, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
          scf.yield %b : tensor<4x!tt.ptr<f32>>
        } else {
          %b = tt.addptr %a, %off2 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
          scf.yield %b : tensor<4x!tt.ptr<f32>>
        }
        scf.yield %inner : tensor<4x!tt.ptr<f32>>
      }
      %next = tt.addptr %selected, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %loaded = tt.load %next : tensor<4x!tt.ptr<f32>>
      scf.yield %next, %loaded : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    }
    tt.return %res#1 : tensor<4xf32>
  }
}

// CHECK-LABEL: tt.func public @for_nested_if_tensor_ptr_load_after_post_addptr(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1, %[[INNER:[^ ,:]+]]: i1
// CHECK:       %[[INIT:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[C3:[^ ,:]+]] = arith.constant 3 : i32
// CHECK:       %[[C4:[^ ,:]+]] = arith.constant 4 : i32
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[FOR:[^ ,:]+]]:2 = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]], %[[ACC:[^ ,:]+]] = %{{.*}}) -> (index, tensor<4xf32>) {
// CHECK:         %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:           %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:           %[[THEN:[^ ,:]+]] = arith.addi %[[OFF]], %[[THEN_DELTA]] : index
// CHECK:           %[[THEN_INNER:[^ ,:]+]] = scf.if %[[INNER]] -> (index) {
// CHECK:             %[[THEN_A_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:             %[[THEN_A:[^ ,:]+]] = arith.addi %[[THEN]], %[[THEN_A_DELTA]] : index
// CHECK:             scf.yield %[[THEN_A]] : index
// CHECK:           } else {
// CHECK:             %[[THEN_B_DELTA:[^ ,:]+]] = arith.index_cast %[[C4]] : i32 to index
// CHECK:             %[[THEN_B:[^ ,:]+]] = arith.addi %[[THEN]], %[[THEN_B_DELTA]] : index
// CHECK:             scf.yield %[[THEN_B]] : index
// CHECK:           }
// CHECK:           %[[THEN_PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:           %[[THEN_PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[THEN_INNER]] : index to i64
// CHECK:           %[[THEN_PTR_SPLAT:[^ ,:]+]] = tt.splat %[[THEN_PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:           %[[THEN_PTR:[^ ,:]+]] = tt.addptr %[[THEN_PTR_BASE]], %[[THEN_PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:           scf.yield %[[THEN_INNER]] : index
// CHECK:         } else {
// CHECK:           %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C3]] : i32 to index
// CHECK:           %[[ELSE:[^ ,:]+]] = arith.addi %[[OFF]], %[[ELSE_DELTA]] : index
// CHECK:           %[[ELSE_INNER:[^ ,:]+]] = scf.if %[[INNER]] -> (index) {
// CHECK:             %[[ELSE_A_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:             %[[ELSE_A:[^ ,:]+]] = arith.addi %[[ELSE]], %[[ELSE_A_DELTA]] : index
// CHECK:             scf.yield %[[ELSE_A]] : index
// CHECK:           } else {
// CHECK:             %[[ELSE_B_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:             %[[ELSE_B:[^ ,:]+]] = arith.addi %[[ELSE]], %[[ELSE_B_DELTA]] : index
// CHECK:             scf.yield %[[ELSE_B]] : index
// CHECK:           }
// CHECK:           %[[ELSE_PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:           %[[ELSE_PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[ELSE_INNER]] : index to i64
// CHECK:           %[[ELSE_PTR_SPLAT:[^ ,:]+]] = tt.splat %[[ELSE_PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:           %[[ELSE_PTR:[^ ,:]+]] = tt.addptr %[[ELSE_PTR_BASE]], %[[ELSE_PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:           scf.yield %[[ELSE_INNER]] : index
// CHECK:         }
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[SELECTED]], %[[NEXT_DELTA]] : index
// CHECK:         %[[LOAD_PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:         %[[LOAD_PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[NEXT]] : index to i64
// CHECK:         %[[LOAD_PTR_SPLAT:[^ ,:]+]] = tt.splat %[[LOAD_PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:         %[[LOAD_PTR:[^ ,:]+]] = tt.addptr %[[LOAD_PTR_BASE]], %[[LOAD_PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:         %[[LOADED:[^ ,:]+]] = tt.load %[[LOAD_PTR]] : tensor<4x!tt.ptr<f32>>
// CHECK:         scf.yield %[[NEXT]], %[[LOADED]] : index, tensor<4xf32>
// CHECK:       }
// CHECK:       tt.return %[[FOR]]#1 : tensor<4xf32>

// -----

module {
  tt.func public @if_block_ptr_same_base_dynamic_shape(%base: !tt.ptr<f32>, %cond: i1, %shape0: i64, %shape1: i64) -> !tt.ptr<tensor<16xf32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %selected = scf.if %cond -> (!tt.ptr<tensor<16xf32>>) {
      %then_ptr = tt.make_tensor_ptr %base, [%shape0], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
      scf.yield %then_ptr : !tt.ptr<tensor<16xf32>>
    } else {
      %else_ptr = tt.make_tensor_ptr %base, [%shape1], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
      scf.yield %else_ptr : !tt.ptr<tensor<16xf32>>
    }
    tt.return %selected : !tt.ptr<tensor<16xf32>>
  }
}

// CHECK-LABEL: tt.func public @if_block_ptr_same_base_dynamic_shape(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1, %[[THEN_SHAPE:[^ ,:]+]]: i64, %[[ELSE_SHAPE:[^ ,:]+]]: i64
// CHECK:       %[[BASE_ADDRESS:[^ ,:]+]] = tt.ptr_to_int %[[BASE]]
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = scf.if %[[COND]] -> (i64) {
// CHECK:         %[[THEN_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[THEN_SHAPE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<16xf32>>
// CHECK:         scf.yield %[[THEN_SHAPE]] : i64
// CHECK:       } else {
// CHECK:         %[[ELSE_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[ELSE_SHAPE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<16xf32>>
// CHECK:         scf.yield %[[ELSE_SHAPE]] : i64
// CHECK:       }
// CHECK-NOT:   tt.int_to_ptr %[[BASE_ADDRESS]]
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<16xf32>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<16xf32>>

// -----

module {
  tt.func public @if_same_nested_result_fully_decoupled(%base: !tt.ptr<f32>, %cond0: i1, %cond1: i1) -> !tt.ptr<tensor<16xf32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %ptr = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
    %inner = scf.if %cond0 -> (!tt.ptr<tensor<16xf32>>) {
      %then_ptr = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<16xf32>>
      scf.yield %then_ptr : !tt.ptr<tensor<16xf32>>
    } else {
      %else_ptr = tt.advance %ptr, [%c2_i32] : !tt.ptr<tensor<16xf32>>
      scf.yield %else_ptr : !tt.ptr<tensor<16xf32>>
    }
    %outer = scf.if %cond1 -> (!tt.ptr<tensor<16xf32>>) {
      scf.yield %inner : !tt.ptr<tensor<16xf32>>
    } else {
      scf.yield %inner : !tt.ptr<tensor<16xf32>>
    }
    tt.return %outer : !tt.ptr<tensor<16xf32>>
  }
}

// CHECK-LABEL: tt.func public @if_same_nested_result_fully_decoupled(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1, %[[OUTER:[^ ,:]+]]: i1
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 16 : i64
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<16xf32>>
// CHECK:       %[[SELECTED:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:         %[[THEN_INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:         %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[THEN:[^ ,:]+]] = arith.addi %[[THEN_INIT]], %[[THEN_DELTA]] : index
// CHECK:         scf.yield %[[THEN]] : index
// CHECK:       } else {
// CHECK:         %[[ELSE_INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:         %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[ELSE:[^ ,:]+]] = arith.addi %[[ELSE_INIT]], %[[ELSE_DELTA]] : index
// CHECK:         scf.yield %[[ELSE]] : index
// CHECK:       }
// CHECK:       scf.if %[[OUTER]] {
// CHECK-NEXT:  } else {
// CHECK-NEXT:  }
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[SELECTED]], %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[SELECTED]], %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f32>, i64
// CHECK:       %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<16xf32>>
// CHECK:       tt.return %[[PTR]] : !tt.ptr<tensor<16xf32>>

// -----

module {
  tt.func public @if_mixed_block_and_tensor_ptr(%block_base: !tt.ptr<f16>, %tensor_base: !tt.ptr<f32>, %cond: i1) -> (!tt.ptr<tensor<16xf16>>, tensor<4x!tt.ptr<f32>>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %tensor_off1 = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %tensor_off2 = tt.splat %c2_i32 : i32 -> tensor<4xi32>
    %block_ptr = tt.make_tensor_ptr %block_base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
    %tensor_ptr = tt.splat %tensor_base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %result:2 = scf.if %cond -> (!tt.ptr<tensor<16xf16>>, tensor<4x!tt.ptr<f32>>) {
      %then_block = tt.advance %block_ptr, [%c1_i32] : !tt.ptr<tensor<16xf16>>
      %then_tensor = tt.addptr %tensor_ptr, %tensor_off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %then_block, %then_tensor : !tt.ptr<tensor<16xf16>>, tensor<4x!tt.ptr<f32>>
    } else {
      %else_block = tt.advance %block_ptr, [%c2_i32] : !tt.ptr<tensor<16xf16>>
      %else_tensor = tt.addptr %tensor_ptr, %tensor_off2 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %else_block, %else_tensor : !tt.ptr<tensor<16xf16>>, tensor<4x!tt.ptr<f32>>
    }
    tt.return %result#0, %result#1 : !tt.ptr<tensor<16xf16>>, tensor<4x!tt.ptr<f32>>
  }
}

// CHECK-LABEL: tt.func public @if_mixed_block_and_tensor_ptr(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[TBASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 16 : i64
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<16xf16>>
// CHECK:       %[[IF:[^ ,:]+]]:2 = scf.if %[[COND]] -> (index, index) {
// CHECK:         %[[THEN_ZERO:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:         %[[THEN_BLOCK_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[THEN_BLOCK:[^ ,:]+]] = arith.addi %[[THEN_ZERO]], %[[THEN_BLOCK_DELTA]] : index
// CHECK:         %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         scf.yield %[[THEN_BLOCK]], %[[THEN_DELTA]] : index, index
// CHECK:       } else {
// CHECK:         %[[ELSE_ZERO:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:         %[[ELSE_BLOCK_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         %[[ELSE_BLOCK:[^ ,:]+]] = arith.addi %[[ELSE_ZERO]], %[[ELSE_BLOCK_DELTA]] : index
// CHECK:         %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         scf.yield %[[ELSE_BLOCK]], %[[ELSE_DELTA]] : index, index
// CHECK:       }
// CHECK:       %[[TENSOR_BASE:[^ ,:]+]] = tt.splat %[[TBASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:       %[[TENSOR_WIDE:[^ ,:]+]] = arith.index_cast %[[IF]]#1 : index to i64
// CHECK:       %[[TENSOR_SPLAT:[^ ,:]+]] = tt.splat %[[TENSOR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:       %[[TENSOR:[^ ,:]+]] = tt.addptr %[[TENSOR_BASE]], %[[TENSOR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:       %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[IF]]#0, %{{[^ ,:]+}} : index
// CHECK:       %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:       %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:       %[[SHIFT:[^ ,:]+]] = arith.subi %[[IF]]#0, %[[R]] : index
// CHECK:       %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:       %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:       %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:       %[[BLOCK:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<16xf16>>
// CHECK:       tt.return %[[BLOCK]], %[[TENSOR]] : !tt.ptr<tensor<16xf16>>, tensor<4x!tt.ptr<f32>>

// -----

module {
  tt.func public @if_without_else_rewrites_nested_block_ptr(%base: !tt.ptr<f16>, %cond: i1) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %ptr0 = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
    scf.if %cond {
      %final = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %ptr0) -> (!tt.ptr<tensor<16xf16>>) {
        %next = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<16xf16>>
        scf.yield %next : !tt.ptr<tensor<16xf16>>
      }
      %loaded = tt.load %final : !tt.ptr<tensor<16xf16>>
      scf.yield
    }
    tt.return
  }
}

// CHECK-LABEL: tt.func public @if_without_else_rewrites_nested_block_ptr(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f16>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[C0:[^ ,:]+]] = arith.constant 0 : i32
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[STRIDE:[^ ,:]+]] = arith.constant 1 : i64
// CHECK:       %[[SIZE:[^ ,:]+]] = arith.constant 16 : i64
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[INITIAL_PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%[[STRIDE]]], [%[[C0]]] {order = array<i32: 0>} : <tensor<16xf16>>
// CHECK:       scf.if %[[COND]] {
// CHECK:         %[[INIT:[^ ,:]+]] = arith.index_cast %[[C0]] : i32 to index
// CHECK:         %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[INIT]]) -> (index) {
// CHECK:           %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:           %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[NEXT_DELTA]] : index
// CHECK:           scf.yield %[[NEXT]] : index
// CHECK:         }
// CHECK:         %[[CLAMP:[^ ,:]+]] = arith.maxsi %[[FOR]], %{{[^ ,:]+}} : index
// CHECK:         %[[R:[^ ,:]+]] = arith.minsi %[[CLAMP]], %{{[^ ,:]+}} : index
// CHECK:         %[[OFFSET:[^ ,:]+]] = arith.index_cast %[[R]] : index to i32
// CHECK:         %[[SHIFT:[^ ,:]+]] = arith.subi %[[FOR]], %[[R]] : index
// CHECK:         %[[DISP:[^ ,:]+]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK:         %[[SHAPE:[^ ,:]+]] = arith.index_cast %{{[^ ,:]+}} : index to i64
// CHECK:         %[[ADJUSTED:[^ ,:]+]] = tt.addptr %[[BASE]], %[[DISP]] : !tt.ptr<f16>, i64
// CHECK:         %[[PTR:[^ ,:]+]] = tt.make_tensor_ptr %[[ADJUSTED]], [%[[SHAPE]]], [%[[STRIDE]]], [%[[OFFSET]]] {order = array<i32: 0>} : <tensor<16xf16>>
// CHECK:         tt.load %[[PTR]] : !tt.ptr<tensor<16xf16>>
// CHECK:       }

// -----

module {
  tt.func public @sibling_if_result_initializes_for_tensor_ptr(%base: !tt.ptr<f32>, %cond: i1) -> tensor<4x!tt.ptr<f32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %off1 = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %off2 = tt.splat %c2_i32 : i32 -> tensor<4xi32>
    %ptr0 = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %selected = scf.if %cond -> (tensor<4x!tt.ptr<f32>>) {
      %then_ptr = tt.addptr %ptr0, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %then_ptr : tensor<4x!tt.ptr<f32>>
    } else {
      %else_ptr = tt.addptr %ptr0, %off2 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %else_ptr : tensor<4x!tt.ptr<f32>>
    }
    %final = scf.for %iv = %c0 to %c4 step %c1 iter_args(%ptr = %selected) -> (tensor<4x!tt.ptr<f32>>) {
      %next = tt.addptr %ptr, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %next : tensor<4x!tt.ptr<f32>>
    }
    tt.return %final : tensor<4x!tt.ptr<f32>>
  }
}

// CHECK-LABEL: tt.func public @sibling_if_result_initializes_for_tensor_ptr(
// CHECK-SAME:  %[[BASE:[^ ,:]+]]: !tt.ptr<f32>, %[[COND:[^ ,:]+]]: i1
// CHECK:       %[[C1:[^ ,:]+]] = arith.constant 1 : i32
// CHECK:       %[[C2:[^ ,:]+]] = arith.constant 2 : i32
// CHECK:       %[[LB:[^ ,:]+]] = arith.constant 0 : index
// CHECK:       %[[UB:[^ ,:]+]] = arith.constant 4 : index
// CHECK:       %[[STEP:[^ ,:]+]] = arith.constant 1 : index
// CHECK:       %[[IF:[^ ,:]+]] = scf.if %[[COND]] -> (index) {
// CHECK:         %[[THEN_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         scf.yield %[[THEN_DELTA]] : index
// CHECK:       } else {
// CHECK:         %[[ELSE_DELTA:[^ ,:]+]] = arith.index_cast %[[C2]] : i32 to index
// CHECK:         scf.yield %[[ELSE_DELTA]] : index
// CHECK:       }
// CHECK:       %[[SELECTED_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:       %[[SELECTED_WIDE:[^ ,:]+]] = arith.index_cast %[[IF]] : index to i64
// CHECK:       %[[SELECTED_SPLAT:[^ ,:]+]] = tt.splat %[[SELECTED_WIDE]] : i64 -> tensor<4xi64>
// CHECK:       %[[SELECTED:[^ ,:]+]] = tt.addptr %[[SELECTED_BASE]], %[[SELECTED_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:       %[[FOR:[^ ,:]+]] = scf.for %[[IV:[^ ,:]+]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[OFF:[^ ,:]+]] = %[[IF]]) -> (index) {
// CHECK:         %[[CURRENT_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:         %[[CURRENT_WIDE:[^ ,:]+]] = arith.index_cast %[[OFF]] : index to i64
// CHECK:         %[[CURRENT_SPLAT:[^ ,:]+]] = tt.splat %[[CURRENT_WIDE]] : i64 -> tensor<4xi64>
// CHECK:         %[[CURRENT:[^ ,:]+]] = tt.addptr %[[CURRENT_BASE]], %[[CURRENT_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:         %[[NEXT_DELTA:[^ ,:]+]] = arith.index_cast %[[C1]] : i32 to index
// CHECK:         %[[NEXT:[^ ,:]+]] = arith.addi %[[OFF]], %[[NEXT_DELTA]] : index
// CHECK:         scf.yield %[[NEXT]] : index
// CHECK:       }
// CHECK:       %[[PTR_BASE:[^ ,:]+]] = tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CHECK:       %[[PTR_WIDE:[^ ,:]+]] = arith.index_cast %[[FOR]] : index to i64
// CHECK:       %[[PTR_SPLAT:[^ ,:]+]] = tt.splat %[[PTR_WIDE]] : i64 -> tensor<4xi64>
// CHECK:       %[[PTR:[^ ,:]+]] = tt.addptr %[[PTR_BASE]], %[[PTR_SPLAT]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CHECK:       tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>
