// RUN: triton-opt --clone-ops --allow-unregistered-dialect %s | FileCheck %s

// A surviving clone of a cross-core consumer memory_space_cast reading L1
// (cbuf) lost the sync handshake that lived with its original block, so
// CloneOps must request the no-DCV fallback.
// CHECK: module attributes {{.*}}triton_ascend.dynamic_cv_pipeline.rc = 2 : i32
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @clone_cbuf_access_falls_back() attributes {global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    scope.scope : () -> () {
      scf.for %iv = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
        %buf = memref.alloc() {ssbuffer.block_id = 10 : i32} : memref<32xf16, #hivm.address_space<cbuf>>
        %cast = memref.memory_space_cast %buf {ssbuffer.block_id = 10 : i32, ssbuffer.crossCoreDeps = [0 : i32, 0 : i32]} : memref<32xf16, #hivm.address_space<cbuf>> to memref<32xf16>
        %v = memref.load %cast[%c0] {ssbuffer.block_id = 11 : i32} : memref<32xf16>
      } {ssbuffer.block_id = 10 : i32, ssbuffer.main_loop = 0 : i32}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return
  }
}
