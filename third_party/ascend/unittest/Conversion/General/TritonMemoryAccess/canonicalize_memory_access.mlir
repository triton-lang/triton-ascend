// RUN: triton-opt %s --triton-to-annotation --triton-decompose-pointers --verify-each -o %t.decomp
// RUN: triton-opt %t.decomp --triton-optimize-memory-access --verify-each -o %t.opt
// RUN: FileCheck %s --check-prefix=OPT --input-file=%t.opt
// RUN: triton-opt %t.opt --triton-canonicalize-memory-access --verify-each -o %t.canonical
// RUN: FileCheck %s --check-prefix=CANON --input-file=%t.canonical
// RUN: triton-opt %t.canonical --triton-canonicalize-memory-access --verify-each -o %t.twice
// RUN: diff %t.canonical %t.twice
// RUN: triton-opt %t.canonical --triton-convert-memory-access --verify-each -o %t.converted
// RUN: FileCheck %s --check-prefix=MEM --implicit-check-not='!tt.ptr' --implicit-check-not=tt.atomic --implicit-check-not=tt.store --input-file=%t.converted
// RUN: triton-opt %s --triton-to-annotation --triton-memory-access --verify-each -o %t.combined
// RUN: diff %t.combined %t.converted
// RUN: not triton-opt %t.opt --triton-convert-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=RAW

// Keep the predicate on the store. A singleton tensor exposes the original
// scalar base and element offset separately to access analysis.
// RAW: error: 'tt.store' op requires triton-canonicalize-memory-access before conversion
// OPT-LABEL: tt.func public @masked_scalar_store
// OPT: %[[P:.*]] = tt.addptr %arg0, %arg1 : !tt.ptr<f32>, i32
// OPT: tt.store %[[P]], %arg2, %arg3 : !tt.ptr<f32>
// CANON-LABEL: tt.func public @masked_scalar_store
// CANON: scf.if %arg3 {
// CANON-DAG: %[[BASE:.*]] = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CANON-DAG: %[[OFFSET:.*]] = tt.splat %arg1 : i32 -> tensor<1xi32>
// CANON-DAG: %[[DATA:.*]] = tt.splat %arg2 : f32 -> tensor<1xf32>
// CANON: %[[ADDR:.*]] = tt.addptr %[[BASE]], %[[OFFSET]]
// CANON: tt.store %[[ADDR]], %[[DATA]] : tensor<1x!tt.ptr<f32>>
// MEM-LABEL: tt.func public @masked_scalar_store
// MEM: scf.if %arg3 {
// MEM: %[[DEST:.*]] = memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [1], strides: [1]
// MEM: bufferization.materialize_in_destination {{.*}} in writable %[[DEST]]
// MEM: tt.return
tt.func public @masked_scalar_store(%dst: !tt.ptr<f32>, %offset: i32, %value: f32, %mask: i1) {
  %ptr = tt.addptr %dst, %offset : !tt.ptr<f32>, i32
  tt.store %ptr, %value, %mask : !tt.ptr<f32>
  tt.return
}

// The two sign partitions have distinct integer comparisons. Preserve them
// when promoting scalar accesses to one lane.
// OPT-LABEL: tt.func public @float_max
// OPT: tt.atomic_rmw max, acq_rel, gpu, {{.*}} : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.atomic_rmw umin, acq_rel, gpu, {{.*}} : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.return
// CANON-LABEL: tt.func public @float_max
// CANON: tt.atomic_rmw max, acq_rel, gpu, {{.*}} : (tensor<1x!tt.ptr<i32>>, tensor<1xi32>, tensor<1xi1>) -> tensor<1xi32>
// CANON: tt.atomic_rmw umin, acq_rel, gpu, {{.*}} : (tensor<1x!tt.ptr<i32>>, tensor<1xi32>, tensor<1xi1>) -> tensor<1xi32>
// CANON: tt.return
// MEM-LABEL: tt.func public @float_max
// MEM: scf.while
// MEM: arith.maxsi
// MEM: hfusion.atomic_cas
// MEM: scf.while
// MEM: arith.minui
// MEM: hfusion.atomic_cas
// MEM: tt.return
tt.func public @float_max(%p: !tt.ptr<f32>, %value: f32) {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %a = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  %b = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}

// The old value still comes from the unique compare-and-swap operation.
// OPT-LABEL: tt.func public @scalar_cas
// OPT: %[[OLD:.*]] = tt.atomic_cas acq_rel, gpu, %arg0, %arg1, %arg2 : (!tt.ptr<i32>, i32, i32) -> i32
// OPT: tt.return %[[OLD]] : i32
// CANON-LABEL: tt.func public @scalar_cas
// CANON: %[[OLD:.*]] = tt.atomic_cas acq_rel, gpu, {{.*}} -> tensor<1xi32>
// CANON: %[[RESULT:.*]] = tensor.extract %[[OLD]][{{.*}}] : tensor<1xi32>
// CANON: tt.return %[[RESULT]] : i32
// MEM-LABEL: tt.func public @scalar_cas
// MEM-NOT: memref.copy
// MEM: %[[OLD:.*]] = hfusion.atomic_cas {{.*}} -> tensor<1xi32>
// MEM: %[[RESULT:.*]] = tensor.extract %[[OLD]][{{.*}}] : tensor<1xi32>
// MEM: tt.return %[[RESULT]] : i32
tt.func public @scalar_cas(%p: !tt.ptr<i32>, %expected: i32, %value: i32) -> i32 {
  %old = tt.atomic_cas acq_rel, gpu, %p, %expected, %value : (!tt.ptr<i32>, i32, i32) -> i32
  tt.return %old : i32
}

// Leaving a pointer extract for conversion would strand a tensor of pointers.
// CANON-LABEL: tt.func public @extract_pointer
// CANON-NOT: tensor.extract
// CANON: tt.load %arg0 : !tt.ptr<f32>
// MEM-LABEL: tt.func public @extract_pointer
// MEM: tt.return
tt.func public @extract_pointer(%p: !tt.ptr<f32>, %i: index) -> f32 {
  %s = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %q = tensor.extract %s[%i] : tensor<16x!tt.ptr<f32>>
  %x = tt.load %q : !tt.ptr<f32>
  tt.return %x : f32
}

// Folding the extract kills the last user of the old value. An inactive
// relaxed atomic must disappear even when it was live on entry.
// CANON-LABEL: tt.func public @inactive_after_extract(
// CANON-NOT: tt.atomic_rmw
// CANON-NOT: tensor.extract
// CANON: tt.load %arg1 : !tt.ptr<f32>
// MEM-LABEL: tt.func public @inactive_after_extract(
// MEM-NOT: atomic
// MEM: memref.load
// MEM: tt.return
tt.func public @inactive_after_extract(%p: !tt.ptr<i32>, %base: !tt.ptr<f32>, %v: i32) -> f32 {
  %none = arith.constant false
  %old = tt.atomic_rmw add, relaxed, gpu, %p, %v, %none : (!tt.ptr<i32>, i32, i1) -> i32
  %limit = arith.constant 15 : i32
  %lane = arith.andi %old, %limit : i32
  %i = arith.index_cast %lane : i32 to index
  %s = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %q = tensor.extract %s[%i] : tensor<16x!tt.ptr<f32>>
  %x = tt.load %q : !tt.ptr<f32>
  tt.return %x : f32
}
