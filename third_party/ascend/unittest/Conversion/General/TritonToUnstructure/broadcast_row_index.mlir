// RUN: triton-opt %s --bubble-up-operation | FileCheck %s
// RUN: triton-opt %s --bubble-up-operation='enable-aggressive-mode=false' | FileCheck %s
// RUN: triton-opt %s --bubble-up-operation='compile-on-910-95=true' | FileCheck %s --check-prefix=REG

module {
  // CHECK-LABEL: tt.func @range_div_rem
  // CHECK-DAG: %[[SHIFT:.*]] = arith.constant dense<2> : tensor<16xi32>
  // CHECK-DAG: %[[MASK:.*]] = arith.constant dense<3> : tensor<16xi32>
  // CHECK: arith.shrui {{.*}}, %[[SHIFT]]
  // CHECK: arith.andi {{.*}}, %[[MASK]]
  // CHECK: arith.divsi
  // CHECK: arith.remsi
  // CHECK: arith.divsi
  // CHECK: arith.remsi
  // REG-LABEL: tt.func @range_div_rem
  // REG: arith.divsi
  // REG: arith.remsi
  tt.func @range_div_rem(%base: tensor<16xi32>) -> (tensor<16xi1>, tensor<16xi32>, tensor<16xi1>, tensor<16xi32>, tensor<16xi1>, tensor<16xi32>) {
    %x = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %y = tt.make_range {start = -8 : i32, end = 8 : i32} : tensor<16xi32>
    %four = arith.constant dense<4> : tensor<16xi32>
    %five = arith.constant dense<5> : tensor<16xi32>
    %aq = arith.divsi %x, %four : tensor<16xi32>
    %slot = arith.addi %base, %aq : tensor<16xi32>
    %a = arith.cmpi slt, %slot, %five : tensor<16xi32>
    %b = arith.remsi %x, %four : tensor<16xi32>
    %cq = arith.divsi %y, %four : tensor<16xi32>
    %c = arith.cmpi slt, %cq, %five : tensor<16xi32>
    %d = arith.remsi %y, %four : tensor<16xi32>
    %eq = arith.divsi %x, %five : tensor<16xi32>
    %e = arith.cmpi slt, %eq, %five : tensor<16xi32>
    %f = arith.remsi %x, %five : tensor<16xi32>
    tt.return %a, %b, %c, %d, %e, %f : tensor<16xi1>, tensor<16xi32>, tensor<16xi1>, tensor<16xi32>, tensor<16xi1>, tensor<16xi32>
  }

  // An unrelated remainder must not cause a standalone quotient to be
  // rewritten before select analysis sees the runtime bounds check.
  // CHECK-LABEL: tt.func @runtime_scalar_quotient
  // CHECK: %[[Q:.*]] = arith.divsi
  // CHECK: %[[SUM:.*]] = arith.addi {{.*}}, %[[Q]]
  // CHECK: arith.cmpi slt, %[[SUM]],
  // CHECK: arith.remsi
  tt.func @runtime_scalar_quotient(%base: tensor<4xi32>, %bound: tensor<4xi32>) -> (tensor<4xi1>, tensor<4xi32>) {
    %x = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %four = arith.constant dense<4> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<4xi32>
    %q = arith.divsi %x, %four : tensor<4xi32>
    %sum = arith.addi %base, %q : tensor<4xi32>
    %mask = arith.cmpi slt, %sum, %bound : tensor<4xi32>
    %other = arith.remsi %x, %two : tensor<4xi32>
    tt.return %mask, %other : tensor<4xi1>, tensor<4xi32>
  }

  // A short trailing broadcast must stay flat when the whole index vector
  // survives. Scalar lookups should still read the original masked load.
  // CHECK-LABEL: tt.func @masked_page_indices
  // CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[SIZE:.*]] = arith.constant 64 : index
  // CHECK: %[[KEYS:.*]] = tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<16x!tt.ptr<i32>>
  // CHECK-NOT: linalg.broadcast
  // CHECK-NOT: tensor.reshape
  // CHECK: %[[OUT:.*]] = scf.for %[[I:.*]] = %[[ZERO]] to %[[SIZE]] step %[[ONE]] iter_args(%[[BUF:.*]] = {{.*}}) -> (tensor<64xi32>)
  // CHECK: %[[PAGE:.*]] = arith.divui %[[I]], %[[FOUR]]
  // CHECK: %[[KEY:.*]] = tensor.extract %[[KEYS]][%[[PAGE]]]
  // CHECK: tensor.insert %[[KEY]] into %[[BUF]][%[[I]]]
  // CHECK: } {ExtractedLoadOrStore}
  // CHECK: tensor.extract %[[KEYS]][{{.*}}] {DiscreteMemAccess}
  // CHECK: tt.return %[[OUT]],
  // REG-LABEL: tt.func @masked_page_indices
  // REG: linalg.broadcast
  // REG: tensor.reshape
  tt.func @masked_page_indices(%ptr: tensor<16x!tt.ptr<i32>>, %mask: tensor<16xi1>, %row: index)
      -> (tensor<64xi32>, i32) {
    %pad = arith.constant dense<-1> : tensor<16xi32>
    %shape = arith.constant dense<64> : tensor<1xi64>
    %keys = tt.load %ptr, %mask, %pad : tensor<16x!tt.ptr<i32>>
    %init = tensor.empty() : tensor<16x4xi32>
    %br = linalg.broadcast ins(%keys : tensor<16xi32>) outs(%init : tensor<16x4xi32>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<16x4xi32>, tensor<1xi64>) -> tensor<64xi32>
    %key = tensor.extract %flat[%row] {DiscreteMemAccess} : tensor<64xi32>
    tt.return %flat, %key : tensor<64xi32>, i32
  }

  // The validity mask may be applied only to downstream K/V loads.
  // CHECK-LABEL: tt.func @unmasked_page_indices
  // CHECK: tt.load
  // CHECK-NOT: linalg.broadcast
  // CHECK: scf.for
  // CHECK: tensor.insert
  // CHECK: tt.return
  tt.func @unmasked_page_indices(%ptr: tensor<16x!tt.ptr<i32>>) -> tensor<64xi32> {
    %shape = arith.constant dense<64> : tensor<1xi64>
    %keys = tt.load %ptr : tensor<16x!tt.ptr<i32>>
    %init = tensor.empty() : tensor<16x4xi32>
    %br = linalg.broadcast ins(%keys : tensor<16xi32>) outs(%init : tensor<16x4xi32>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<16x4xi32>, tensor<1xi64>) -> tensor<64xi32>
    tt.return %flat : tensor<64xi32>
  }

  // A masked load feeds both row loops and a consumer of the full flat tensor.
  // CHECK-LABEL: tt.func @two_queries
  // CHECK: %[[G:.*]] = arith.constant 32 : index
  // CHECK: %[[KEYS:.*]] = tt.load
  // CHECK: %[[BR:.*]] = linalg.broadcast ins(%[[KEYS]]
  // CHECK: %[[FLAT:.*]] = tensor.reshape %[[BR]]
  // CHECK: scf.for %[[ROW:.*]] = {{.*}} iter_args
  // CHECK: %[[SLOT:.*]] = arith.divui %[[ROW]], %[[G]] : index
  // CHECK: %[[QID:.*]] = tensor.extract %[[KEYS]][%[[SLOT]]] {DiscreteMemAccess}
  // CHECK: tt.splat %[[QID]]
  // CHECK: scf.for %[[FIXED:.*]] = {{.*}} iter_args
  // CHECK: %[[FIXED_SLOT:.*]] = arith.divui %[[FIXED]], %[[G]]
  // CHECK: tensor.extract %[[KEYS]][%[[FIXED_SLOT]]] {DiscreteMemAccess}
  // CHECK: tt.return %[[FLAT]],
  tt.func @two_queries(%csr: !tt.ptr<i32>, %mask: tensor<2xi1>,
                       %q: tensor<1x16x!tt.ptr<f16>>, %end: index)
      -> (tensor<64xi32>, tensor<1x16xf16>, tensor<1x16xf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %shape = arith.constant dense<64> : tensor<1xi64>
    %pad = arith.constant dense<7> : tensor<2xi32>
    %zero = arith.constant dense<0.0> : tensor<1x16xf16>
    %range = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %ptrs = tt.splat %csr : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %ptr = tt.addptr %ptrs, %range : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %keys = tt.load %ptr, %mask, %pad : tensor<2x!tt.ptr<i32>>
    %empty = tensor.empty() : tensor<2x32xi32>
    %br = linalg.broadcast ins(%keys : tensor<2xi32>) outs(%empty : tensor<2x32xi32>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<2x32xi32>, tensor<1xi64>) -> tensor<64xi32>
    %dynamic = scf.for %row = %c0 to %end step %c1 iter_args(%v = %zero) -> tensor<1x16xf16> {
      %key = tensor.extract %flat[%row] {DiscreteMemAccess} : tensor<64xi32>
      %offset = tt.splat %key : i32 -> tensor<1x16xi32>
      %p = tt.addptr %q, %offset : tensor<1x16x!tt.ptr<f16>>, tensor<1x16xi32>
      %data = tt.load %p {DiscreteMemAccess} : tensor<1x16x!tt.ptr<f16>>
      scf.yield %data : tensor<1x16xf16>
    } {ExtractedLoadOrStore}
    %fixed = scf.for %row = %c0 to %c64 step %c1 iter_args(%v = %zero) -> tensor<1x16xf16> {
      %key = tensor.extract %flat[%row] {DiscreteMemAccess} : tensor<64xi32>
      %offset = tt.splat %key : i32 -> tensor<1x16xi32>
      %p = tt.addptr %q, %offset : tensor<1x16x!tt.ptr<f16>>, tensor<1x16xi32>
      %data = tt.load %p {DiscreteMemAccess} : tensor<1x16x!tt.ptr<f16>>
      scf.yield %data : tensor<1x16xf16>
    } {ExtractedLoadOrStore}
    tt.return %flat, %dynamic, %fixed : tensor<64xi32>, tensor<1x16xf16>, tensor<1x16xf16>
  }

  // Axis 1 repeats each key 32 times. Axis 0 repeats the entire key vector.
  // CHECK-LABEL: tt.func @four_queries
  // CHECK-DAG: %[[G:.*]] = arith.constant 32 : index
  // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 4 : index
  // CHECK: %[[KEYS:.*]] = tt.load
  // CHECK-NOT: linalg.broadcast
  // CHECK-NOT: tensor.reshape
  // CHECK: scf.for %[[ROW:.*]] = {{.*}} iter_args
  // CHECK: %[[SLOT:.*]] = arith.divui %[[ROW]], %[[G]]
  // CHECK: tensor.extract %[[KEYS]][%[[SLOT]]] {DiscreteMemAccess}
  // CHECK: %[[REMAINDER:.*]] = arith.remui %[[ROW]], %[[WIDTH]] : index
  // CHECK: tensor.extract %[[KEYS]][%[[REMAINDER]]] {DiscreteMemAccess}
  // CHECK: scf.for %[[TAIL:.*]] = {{.*}} iter_args
  // CHECK: %[[TAIL_SLOT:.*]] = arith.divui %[[TAIL]], %[[G]]
  // CHECK: tensor.extract %[[KEYS]][%[[TAIL_SLOT]]] {DiscreteMemAccess}
  // CHECK: tensor.extract %[[KEYS]][%[[TAIL_SLOT]]] : tensor<4xi32>
  tt.func @four_queries(%csr: !tt.ptr<i32>, %q: tensor<1x16x!tt.ptr<f16>>, %end: index)
      -> tensor<1x16xf16> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    %shape = arith.constant dense<128> : tensor<1xi64>
    %zero = arith.constant dense<0.0> : tensor<1x16xf16>
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ptrs = tt.splat %csr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptr = tt.addptr %ptrs, %range : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %keys = tt.load %ptr : tensor<4x!tt.ptr<i32>>
    %empty1 = tensor.empty() : tensor<4x32xi32>
    %inner = linalg.broadcast ins(%keys : tensor<4xi32>) outs(%empty1 : tensor<4x32xi32>) dimensions = [1]
    %a = tensor.reshape %inner(%shape) : (tensor<4x32xi32>, tensor<1xi64>) -> tensor<128xi32>
    %empty0 = tensor.empty() : tensor<32x4xi32>
    %outer = linalg.broadcast ins(%keys : tensor<4xi32>) outs(%empty0 : tensor<32x4xi32>) dimensions = [0]
    %b = tensor.reshape %outer(%shape) : (tensor<32x4xi32>, tensor<1xi64>) -> tensor<128xi32>
    %last = scf.for %row = %c0 to %c128 step %c1 iter_args(%v = %zero) -> tensor<1x16xf16> {
      %x = tensor.extract %a[%row] {DiscreteMemAccess} : tensor<128xi32>
      %y = tensor.extract %b[%row] {DiscreteMemAccess} : tensor<128xi32>
      %sum = arith.addi %x, %y : i32
      %offset = tt.splat %sum : i32 -> tensor<1x16xi32>
      %p = tt.addptr %q, %offset : tensor<1x16x!tt.ptr<f16>>, tensor<1x16xi32>
      %data = tt.load %p {DiscreteMemAccess} : tensor<1x16x!tt.ptr<f16>>
      scf.yield %data : tensor<1x16xf16>
    } {ExtractedLoadOrStore}
    %tail = scf.for %row = %c0 to %end step %c1 iter_args(%v = %last) -> tensor<1x16xf16> {
      %key = tensor.extract %a[%row] {DiscreteMemAccess} : tensor<128xi32>
      %ordinary = tensor.extract %a[%row] : tensor<128xi32>
      %sum = arith.addi %key, %ordinary : i32
      %offset = tt.splat %sum : i32 -> tensor<1x16xi32>
      %p = tt.addptr %q, %offset : tensor<1x16x!tt.ptr<f16>>, tensor<1x16xi32>
      %data = tt.load %p {DiscreteMemAccess} : tensor<1x16x!tt.ptr<f16>>
      scf.yield %data : tensor<1x16xf16>
    } {ExtractedLoadOrStore}
    tt.return %tail : tensor<1x16xf16>
  }

  // The eight-query address and the four-query mask share the row quotient.
  // CHECK-LABEL: tt.func @eight_queries_and_mask
  // CHECK: %[[WIDTH:.*]] = arith.constant 32 : index
  // CHECK: %[[KEYS8:.*]] = tt.load {{.*}} : tensor<8x!tt.ptr<i32>>
  // CHECK: %[[KEYS4:.*]] = tt.load {{.*}} : tensor<4x!tt.ptr<i32>>
  // CHECK: scf.for %[[ROW:.*]] = {{.*}} iter_args
  // CHECK: %[[SLOT:.*]] = arith.divui %[[ROW]], %[[WIDTH]]
  // CHECK: tensor.extract %[[KEYS8]][%[[SLOT]]] {DiscreteMemAccess}
  // CHECK: tensor.extract %[[KEYS4]][%[[SLOT]]] {DiscreteMemAccess}
  tt.func @eight_queries_and_mask(%csr: !tt.ptr<i32>, %q: tensor<1x16x!tt.ptr<f16>>,
                                  %end: index) -> tensor<1x16xf16> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %shape8 = arith.constant dense<256> : tensor<1xi64>
    %shape4 = arith.constant dense<128> : tensor<1xi64>
    %zero = arith.constant dense<0.0> : tensor<1x16xf16>
    %range8 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %ptrs8 = tt.splat %csr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %ptr8 = tt.addptr %ptrs8, %range8 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %keys8 = tt.load %ptr8 : tensor<8x!tt.ptr<i32>>
    %empty8 = tensor.empty() : tensor<8x32xi32>
    %br8 = linalg.broadcast ins(%keys8 : tensor<8xi32>) outs(%empty8 : tensor<8x32xi32>) dimensions = [1]
    %addr = tensor.reshape %br8(%shape8) : (tensor<8x32xi32>, tensor<1xi64>) -> tensor<256xi32>
    %range4 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ptrs4 = tt.splat %csr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptr4 = tt.addptr %ptrs4, %range4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %keys4 = tt.load %ptr4 : tensor<4x!tt.ptr<i32>>
    %empty4 = tensor.empty() : tensor<4x32xi32>
    %br4 = linalg.broadcast ins(%keys4 : tensor<4xi32>) outs(%empty4 : tensor<4x32xi32>) dimensions = [1]
    %mask = tensor.reshape %br4(%shape4) : (tensor<4x32xi32>, tensor<1xi64>) -> tensor<128xi32>
    %last = scf.for %row = %c0 to %end step %c1 iter_args(%v = %zero) -> tensor<1x16xf16> {
      %key = tensor.extract %addr[%row] {DiscreteMemAccess} : tensor<256xi32>
      %offset = tt.splat %key : i32 -> tensor<1x16xi32>
      %p = tt.addptr %q, %offset : tensor<1x16x!tt.ptr<f16>>, tensor<1x16xi32>
      %bit = tensor.extract %mask[%row] {DiscreteMemAccess} : tensor<128xi32>
      %enabled = arith.cmpi ne, %bit, %c0_i32 : i32
      %lanes = tt.splat %enabled : i1 -> tensor<1x16xi1>
      %data = tt.load %p, %lanes, %zero {DiscreteMemAccess} : tensor<1x16x!tt.ptr<f16>>
      scf.yield %data : tensor<1x16xf16>
    } {ExtractedLoadOrStore}
    tt.return %last : tensor<1x16xf16>
  }

  // A nonconstant shape operand still describes a flattening to one dimension.
  // CHECK-LABEL: func.func @non_power_of_two
  // CHECK-SAME: (%[[INPUT:[^:]+]]: tensor<5xf32>, %[[ROW:[^:]+]]: index,
  // CHECK: %[[THREE:.*]] = arith.constant 3 : index
  // CHECK: %[[SLOT:.*]] = arith.divui %[[ROW]], %[[THREE]]
  // CHECK: tensor.extract %[[INPUT]][%[[SLOT]]] : tensor<5xf32>
  func.func @non_power_of_two(%input: tensor<5xf32>, %row: index, %shape: tensor<1xi64>) -> f32 {
    %init = tensor.empty() : tensor<5x3xf32>
    %br = linalg.broadcast ins(%input : tensor<5xf32>) outs(%init : tensor<5x3xf32>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<5x3xf32>, tensor<1xi64>) -> tensor<?xf32>
    %v = tensor.extract %flat[%row] : tensor<?xf32>
    return %v : f32
  }

  // Both dimensions vary at runtime. Read the trailing dimension of the init.
  // CHECK-LABEL: func.func @dynamic_width
  // CHECK-SAME: (%[[INPUT:[^:]+]]: tensor<?xi64>, %[[INIT:[^:]+]]: tensor<?x?xi64>, %[[ROW:[^:]+]]: index,
  // CHECK: %[[ONE:.*]] = arith.constant 1 : index
  // CHECK: %[[WIDTH:.*]] = tensor.dim %[[INIT]], %[[ONE]]
  // CHECK: %[[DIVISOR:.*]] = arith.maxui %[[WIDTH]], %[[ONE]]
  // CHECK: %[[SLOT:.*]] = arith.divui %[[ROW]], %[[DIVISOR]]
  // CHECK: tensor.extract %[[INPUT]][%[[SLOT]]] : tensor<?xi64>
  func.func @dynamic_width(%input: tensor<?xi64>, %init: tensor<?x?xi64>, %row: index, %shape: tensor<1xi64>) -> i64 {
    %br = linalg.broadcast ins(%input : tensor<?xi64>) outs(%init : tensor<?x?xi64>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<?x?xi64>, tensor<1xi64>) -> tensor<?xi64>
    %v = tensor.extract %flat[%row] : tensor<?xi64>
    return %v : i64
  }

  // CHECK-LABEL: func.func @dynamic_leading_broadcast
  // CHECK-SAME: (%[[INPUT:[^:]+]]: tensor<?xi64>, %[[INIT:[^:]+]]: tensor<?x?xi64>, %[[ROW:[^:]+]]: index,
  // CHECK: %[[ONE:.*]] = arith.constant 1 : index
  // CHECK: %[[WIDTH:.*]] = tensor.dim %[[INIT]], %[[ONE]]
  // CHECK: %[[DIVISOR:.*]] = arith.maxui %[[WIDTH]], %[[ONE]]
  // CHECK: %[[SLOT:.*]] = arith.remui %[[ROW]], %[[DIVISOR]] : index
  // CHECK: tensor.extract %[[INPUT]][%[[SLOT]]] : tensor<?xi64>
  func.func @dynamic_leading_broadcast(%input: tensor<?xi64>, %init: tensor<?x?xi64>, %row: index, %shape: tensor<1xi64>) -> i64 {
    %br = linalg.broadcast ins(%input : tensor<?xi64>) outs(%init : tensor<?x?xi64>) dimensions = [0]
    %flat = tensor.reshape %br(%shape) : (tensor<?x?xi64>, tensor<1xi64>) -> tensor<?xi64>
    %v = tensor.extract %flat[%row] : tensor<?xi64>
    return %v : i64
  }

  // CHECK-LABEL: func.func @unit_width
  // CHECK-SAME: (%[[INPUT:[^:]+]]: tensor<?xi1>, %[[ROW:[^:]+]]: index,
  // CHECK-NOT: arith.divui
  // CHECK: tensor.extract %[[INPUT]][%[[ROW]]] : tensor<?xi1>
  func.func @unit_width(%input: tensor<?xi1>, %row: index, %n: index, %shape: tensor<1xi64>) -> i1 {
    %init = tensor.empty(%n) : tensor<?x1xi1>
    %br = linalg.broadcast ins(%input : tensor<?xi1>) outs(%init : tensor<?x1xi1>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<?x1xi1>, tensor<1xi64>) -> tensor<?xi1>
    %v = tensor.extract %flat[%row] : tensor<?xi1>
    return %v : i1
  }

  // The middle broadcast axis of a rank-three tensor has a different mapping.
  // CHECK-LABEL: func.func @middle_axis
  // CHECK: %[[FLAT:.*]] = tensor.reshape
  // CHECK: tensor.extract %[[FLAT]]
  func.func @middle_axis(%input: tensor<2x3xi32>, %row: index) -> i32 {
    %shape = arith.constant dense<30> : tensor<1xi64>
    %init = tensor.empty() : tensor<2x5x3xi32>
    %br = linalg.broadcast ins(%input : tensor<2x3xi32>) outs(%init : tensor<2x5x3xi32>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<2x5x3xi32>, tensor<1xi64>) -> tensor<30xi32>
    %v = tensor.extract %flat[%row] : tensor<30xi32>
    return %v : i32
  }

  // A zero-width tensor has no valid row to extract.
  // CHECK-LABEL: func.func @zero_width
  // CHECK-NOT: arith.divui
  // CHECK: return
  func.func @zero_width(%input: tensor<3xf32>, %row: index) -> f32 {
    %shape = arith.constant dense<0> : tensor<1xi64>
    %init = tensor.empty() : tensor<3x0xf32>
    %br = linalg.broadcast ins(%input : tensor<3xf32>) outs(%init : tensor<3x0xf32>) dimensions = [1]
    %flat = tensor.reshape %br(%shape) : (tensor<3x0xf32>, tensor<1xi64>) -> tensor<0xf32>
    %v = tensor.extract %flat[%row] : tensor<0xf32>
    return %v : f32
  }
}
