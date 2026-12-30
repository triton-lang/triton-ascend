// RUN: triton-opt %s --triton-to-linalg -verify-each | FileCheck %s
// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=true' -verify-each | FileCheck %s

module {
  // CHECK-LABEL: func.func @test_load_evict_last
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<1024xbf16>
  // CHECK: memref.copy {{.*}}, %[[ALLOC]]
  // CHECK: annotation.mark %[[ALLOC]] {eviction_policy = "evict_last"} : memref<1024xbf16>
  tt.func public @test_load_evict_last(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %1 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %2 = tt.addptr %1, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %3 = tt.load %2 evictionPolicy = evict_last : tensor<1024x!tt.ptr<bf16>>
    %4 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    tt.store %5, %3 : tensor<1024x!tt.ptr<bf16>>
    tt.return
  }

  // CHECK-LABEL: func.func @test_load_evict_first
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<1024xbf16>
  // CHECK: memref.copy {{.*}}, %[[ALLOC]]
  // CHECK: annotation.mark %[[ALLOC]] {eviction_policy = "evict_first"} : memref<1024xbf16>
  tt.func public @test_load_evict_first(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %1 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %2 = tt.addptr %1, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %3 = tt.load %2 evictionPolicy = evict_first : tensor<1024x!tt.ptr<bf16>>
    %4 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    tt.store %5, %3 : tensor<1024x!tt.ptr<bf16>>
    tt.return
  }

  // CHECK-LABEL: func.func @test_load_evict_normal
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<1024xbf16>
  // CHECK: memref.copy {{.*}}, %[[ALLOC]]
  // CHECK-NOT: eviction_policy
  tt.func public @test_load_evict_normal(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %1 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %2 = tt.addptr %1, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %3 = tt.load %2 : tensor<1024x!tt.ptr<bf16>>
    %4 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    tt.store %5, %3 : tensor<1024x!tt.ptr<bf16>>
    tt.return
  }

  // CHECK-LABEL: func.func @test_masked_load_evict_last
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<1024xbf16>
  // CHECK: memref.copy
  // CHECK: annotation.mark %[[ALLOC]] {eviction_policy = "evict_last"} : memref<1024xbf16>
  tt.func public @test_masked_load_evict_last(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %n: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xbf16>
    %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %1 = tt.splat %n : i32 -> tensor<1024xi32>
    %mask = arith.cmpi slt, %0, %1 : tensor<1024xi32>
    %2 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %3 = tt.addptr %2, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    %4 = tt.load %3, %mask, %cst evictionPolicy = evict_last : tensor<1024x!tt.ptr<bf16>>
    %5 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>>
    %6 = tt.addptr %5, %0 : tensor<1024x!tt.ptr<bf16>>, tensor<1024xi32>
    tt.store %6, %4, %mask : tensor<1024x!tt.ptr<bf16>>
    tt.return
  }
}
