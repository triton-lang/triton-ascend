// RUN: triton-opt %s --triton-to-linalg="compile-on-910-95=true" --verify-each --mlir-print-op-generic | triton-opt --verify-each | FileCheck %s --check-prefix=A5
// RUN: sed 's/Ascend950PR_9579/Ascend910B2/' %s | triton-opt --triton-to-linalg="compile-on-910-95=false" --verify-each | FileCheck %s --check-prefix=LEGACY

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // A5-LABEL: func.func @tensor_math
  // A5-DAG: arith.divf {{.*}} : tensor<128xf32>
  // A5-DAG: arithExt.divfhp {{.*}} : tensor<128xf32>
  // A5-DAG: math.sqrt {{.*}} : tensor<128xf32>
  // A5-DAG: mathExt.sqrtfhp {{.*}} : tensor<128xf32>
  // LEGACY-LABEL: func.func @tensor_math
  // LEGACY-NOT: fhp
  // LEGACY: return
  tt.func @tensor_math(%x: tensor<128xf32>, %y: tensor<128xf32>, %out: !tt.ptr<f32>) {
    %d = arith.divf %x, %y : tensor<128xf32>
    %dr = tt.precise_divf %x, %y : tensor<128xf32>
    %s = math.sqrt %x : tensor<128xf32>
    %sr = tt.precise_sqrt %x : tensor<128xf32>
    %dd = arith.subf %d, %dr : tensor<128xf32>
    %ds = arith.subf %s, %sr : tensor<128xf32>
    %diff = arith.addf %dd, %ds : tensor<128xf32>
    %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %base = tt.splat %out : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %p = tt.addptr %base, %i : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %p, %diff : tensor<128x!tt.ptr<f32>>
    tt.return
  }

  // A5-LABEL: func.func @dynamic_tensor_math
  // A5: %[[DIV:.*]] = arithExt.divfhp {{.*}} : tensor<?xf32>
  // A5: mathExt.sqrtfhp %[[DIV]] : tensor<?xf32>
  // LEGACY-LABEL: func.func @dynamic_tensor_math
  // LEGACY: arith.divf {{.*}} : tensor<?xf32>
  // LEGACY: math.sqrt {{.*}} : tensor<?xf32>
  tt.func @dynamic_tensor_math(%x: tensor<?xf32>, %y: tensor<?xf32>) -> tensor<?xf32> {
    %d = tt.precise_divf %x, %y : tensor<?xf32>
    %s = tt.precise_sqrt %d : tensor<?xf32>
    tt.return %s : tensor<?xf32>
  }

  // A5-LABEL: func.func @scalar_math
  // A5: %[[Q:.*]] = arithExt.divfhp {{.*}} : f32
  // A5: mathExt.sqrtfhp %[[Q]] : f32
  // LEGACY-LABEL: func.func @scalar_math
  // LEGACY: arith.divf {{.*}} : f32
  // LEGACY: math.sqrt
  tt.func @scalar_math(%x: f32, %y: f32) -> f32 {
    %d = tt.precise_divf %x, %y : f32
    %s = tt.precise_sqrt %d : f32
    tt.return %s : f32
  }

  // A5-LABEL: func.func @half_math
  // A5: arith.divf {{.*}} : tensor<64xf16>
  // A5: math.sqrt {{.*}} : tensor<64xf16>
  tt.func @half_math(%x: tensor<64xf16>, %y: tensor<64xf16>) -> tensor<64xf16> {
    %d = tt.precise_divf %x, %y : tensor<64xf16>
    %s = tt.precise_sqrt %d : tensor<64xf16>
    tt.return %s : tensor<64xf16>
  }
}
