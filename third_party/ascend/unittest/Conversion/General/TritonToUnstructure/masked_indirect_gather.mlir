// RUN: triton-opt %s --discrete-mask-access-conversion --triton-to-unstructure --verify-each | FileCheck %s --implicit-check-not=tensor.extract
// RUN: triton-opt %s --discrete-mask-access-conversion --triton-to-unstructure --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s --check-prefix=LOWER --implicit-check-not=tensor.extract
// RUN: echo 'module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {' > %t.a5.mlir
// RUN: cat %s >> %t.a5.mlir
// RUN: echo '}' >> %t.a5.mlir
// RUN: triton-opt %t.a5.mlir '--discrete-mask-access-conversion=compile-on-910-95=true compile-mode=simd' '--triton-to-unstructure=compile-on-910-95=true compile-mode=simd' '--bubble-up-operation=compile-on-910-95=true' '--triton-to-linalg=compile-on-910-95=true compile-mode=simd' --verify-each | FileCheck %s --check-prefix=LOWER --implicit-check-not=tensor.extract
// RUN: triton-opt %t.a5.mlir '--discrete-mask-access-conversion=compile-on-910-95=true compile-mode=simd_simt_template' '--triton-to-unstructure=compile-on-910-95=true compile-mode=simd_simt_template' '--bubble-up-operation=compile-on-910-95=true' '--triton-to-linalg=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefix=LOWER --implicit-check-not=tensor.extract
// RUN: sed 's/Ascend950PR_9579/Ascend910_9391/' %t.a5.mlir | triton-opt '--discrete-mask-access-conversion=compile-on-910-95=false compile-mode=simd_simt_template' '--triton-to-unstructure=compile-on-910-95=false compile-mode=simd_simt_template' '--bubble-up-operation=compile-on-910-95=false' '--triton-to-linalg=compile-on-910-95=false compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefix=LOWER --implicit-check-not=tensor.extract
//
// Both the indirect offset and the complete mask are sliced at the same row.
// Keep the source validity check on the block load even though the output
// store accepts every in-bounds output row.
// CHECK-LABEL: tt.func public @gather_rows(
// CHECK: %[[LOADID:.*]] = tt.load
// CHECK: %[[ID:.*]] = arith.extsi %[[LOADID]]
// CHECK: %[[LOW:.*]] = arith.cmpi sge, %[[ID]],
// CHECK: %[[HIGH:.*]] = arith.cmpi slt, %[[ID]],
// CHECK: %[[VALID:.*]] = arith.andi %[[LOW]], %[[HIGH]]
// CHECK: %[[EXPAND:.*]] = tt.expand_dims %[[VALID]]
// CHECK: %[[ROWS:.*]] = tt.broadcast %[[EXPAND]]
// CHECK: %[[STOREMASK:.*]] = arith.andi {{.*}} : tensor<4x128xi1>
// CHECK: %[[FULLMASK:.*]] = arith.andi %[[STOREMASK]], %[[ROWS]]
// CHECK: %[[RESULT:.*]] = scf.for %[[ROW:[a-zA-Z0-9_]+]] =
// CHECK: %[[OFF:.*]] = tensor.extract_slice %{{.*}}[%[[ROW]], 0] [1, 128] [1, 1]
// CHECK: %[[PTR:.*]] = tt.addptr %{{.*}}, %[[OFF]]
// CHECK: %[[MASK:.*]] = tensor.extract_slice %[[FULLMASK]][%[[ROW]], 0] [1, 128] [1, 1]
// CHECK: %[[VALUE:.*]] = tt.load %[[PTR]], %[[MASK]],
// CHECK: tensor.insert_slice %[[VALUE]] into
// CHECK: tt.store %{{[^,]+}}, %[[RESULT]], %[[STOREMASK]]
//
// A false source predicate makes the block copy zero rows. Only the existing
// row index and the output store's slice are extracted after lowering.
// LOWER: %[[LOADID:.*]] = tensor.extract %{{.*}}[%{{.*}}] {{.*}} : tensor<4xi32>
// LOWER: %[[ID:.*]] = arith.extsi %[[LOADID]] : i32 to i64
// LOWER: %[[LO:.*]] = arith.cmpi sge, %[[ID]],
// LOWER: %[[HI:.*]] = arith.cmpi slt, %[[ID]],
// LOWER: %[[VALID:.*]] = arith.andi %[[LO]], %[[HI]] : i1
// LOWER: %[[SIZE:.*]] = arith.index_castui %[[VALID]] : i1 to index
// LOWER: %[[LIMIT:.*]] = arith.minsi %{{.*}}, %[[SIZE]] : index
// LOWER: %[[ROWS:.*]] = arith.maxsi %[[LIMIT]], %{{.*}} : index
// LOWER: %[[SRC:.*]] = memref.subview %{{.*}}[0, 0] [%[[ROWS]], %{{.*}}] [1, 1] : memref<1x128xf16
// LOWER: memref.copy %[[SRC]],
// LOWER: tensor.extract_slice {{.*}} : tensor<4x128xf16> to tensor<?x?xf16>
tt.func public @gather_rows(%src: !tt.ptr<f16>, %ids: !tt.ptr<i32>, %dst: !tt.ptr<f16>, %num_src: i32, %num_out: i32, %width: i32) {
  %zero = arith.constant dense<0.0> : tensor<4x128xf16>
  %invalid = arith.constant dense<-1> : tensor<4xi32>
  %zeros = arith.constant dense<0> : tensor<4xi64>
  %step = arith.constant 128 : i32
  %begin = arith.constant 0 : i32
  %four = arith.constant 4 : i64
  %program = tt.get_program_id x : i32
  %pid = arith.extsi %program : i32 to i64
  %origin = arith.muli %pid, %four : i64
  %first = tt.splat %origin : i64 -> tensor<4xi64>
  %laner = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %rowlane = arith.extsi %laner : tensor<4xi32> to tensor<4xi64>
  %r = arith.addi %first, %rowlane : tensor<4xi64>
  %nout = arith.extsi %num_out : i32 to i64
  %n = tt.splat %nout : i64 -> tensor<4xi64>
  %inb = arith.cmpi slt, %r, %n : tensor<4xi64>
  %ibase = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %iptr = tt.addptr %ibase, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi64>
  %loaded = tt.load %iptr, %inb, %invalid : tensor<4x!tt.ptr<i32>>
  %idx = arith.extsi %loaded : tensor<4xi32> to tensor<4xi64>
  %nsrc = arith.extsi %num_src : i32 to i64
  %limit = tt.splat %nsrc : i64 -> tensor<4xi64>
  %lo = arith.cmpi sge, %idx, %zeros : tensor<4xi64>
  %hi = arith.cmpi slt, %idx, %limit : tensor<4xi64>
  %valid = arith.andi %lo, %hi : tensor<4xi1>
  %valid2 = tt.expand_dims %valid {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %valid_rows = tt.broadcast %valid2 : tensor<4x1xi1> -> tensor<4x128xi1>
  %inb2 = tt.expand_dims %inb {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
  %out_rows = tt.broadcast %inb2 : tensor<4x1xi1> -> tensor<4x128xi1>
  %wide = arith.extsi %width : i32 to i64
  %w = tt.splat %wide : i64 -> tensor<4x1xi64>
  %idx2 = tt.expand_dims %idx {axis = 1 : i32} : tensor<4xi64> -> tensor<4x1xi64>
  %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi64> -> tensor<4x1xi64>
  %soff = arith.muli %idx2, %w : tensor<4x1xi64>
  %doff = arith.muli %r2, %w : tensor<4x1xi64>
  %sbase = tt.splat %src : !tt.ptr<f16> -> tensor<4x1x!tt.ptr<f16>>
  %dbase = tt.splat %dst : !tt.ptr<f16> -> tensor<4x1x!tt.ptr<f16>>
  %src2 = tt.addptr %sbase, %soff : tensor<4x1x!tt.ptr<f16>>, tensor<4x1xi64>
  %dst2 = tt.addptr %dbase, %doff : tensor<4x1x!tt.ptr<f16>>, tensor<4x1xi64>
  %srcbase = tt.broadcast %src2 : tensor<4x1x!tt.ptr<f16>> -> tensor<4x128x!tt.ptr<f16>>
  %dstbase = tt.broadcast %dst2 : tensor<4x1x!tt.ptr<f16>> -> tensor<4x128x!tt.ptr<f16>>
  %lanes = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
  %bounds = tt.splat %width : i32 -> tensor<1x128xi32>
  scf.for %start = %begin to %width step %step : i32 {
    %colbase = tt.splat %start : i32 -> tensor<128xi32>
    %c = arith.addi %colbase, %lanes : tensor<128xi32>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %pred = arith.cmpi slt, %c2, %bounds : tensor<1x128xi32>
    %cmask = tt.broadcast %pred : tensor<1x128xi1> -> tensor<4x128xi1>
    %storemask = arith.andi %out_rows, %cmask : tensor<4x128xi1>
    %loadmask = arith.andi %storemask, %valid_rows : tensor<4x128xi1>
    %cols = tt.broadcast %c2 : tensor<1x128xi32> -> tensor<4x128xi32>
    %p = tt.addptr %srcbase, %cols : tensor<4x128x!tt.ptr<f16>>, tensor<4x128xi32>
    %data = tt.load %p, %loadmask, %zero : tensor<4x128x!tt.ptr<f16>>
    %out = tt.addptr %dstbase, %cols : tensor<4x128x!tt.ptr<f16>>, tensor<4x128xi32>
    tt.store %out, %data, %storemask : tensor<4x128x!tt.ptr<f16>>
  }
  tt.return
}
