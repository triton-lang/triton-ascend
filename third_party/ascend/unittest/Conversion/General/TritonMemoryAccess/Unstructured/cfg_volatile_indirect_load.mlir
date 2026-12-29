// RUN: triton-opt %s --split-input-file --triton-control-flow-opt --triton-to-annotation '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s
// RUN: triton-opt %s --split-input-file '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s
// RUN: triton-opt %s --split-input-file '--triton-convert-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s

// With %take = true, lane 0 must observe %written. The residual mask
// excludes lane 1, so that the call exposes the inferred volatility.
// CHECK-LABEL: tt.func public @cfg_function_write(
// CHECK: func.call @triton_indirect_load{{[^(]*}}(%arg0, {{.*}}) {isVolatile = true}
tt.func public @cfg_function_write(%src: !tt.ptr<i32>, %take: i1, %written: i32) -> tensor<16xi32> {
  cf.cond_br %take, ^write, ^read
^write:
  %slot = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %data = tt.splat %written : i32 -> tensor<1xi32>
  tt.store %slot, %data : tensor<1x!tt.ptr<i32>>
  cf.br ^read
^read:
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %skip = arith.constant dense<1> : tensor<16xi32>
  %zero = arith.constant dense<0> : tensor<16xi32>
  %mask = arith.cmpi ne, %i, %skip : tensor<16xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
  %v = tt.load %ptr, %mask, %zero : tensor<16x!tt.ptr<i32>>
  tt.return %v : tensor<16xi32>
}

// -----

// The load is inside an scf.if. Climb to the enclosing CFG and look
// through the join to find the conditional write, even without CFG
// structuring. The extra branch is present at least in direct conversion.
// CHECK-LABEL: tt.func public @cfg_region_write(
// CHECK: func.call @triton_indirect_load{{[^(]*}}(%arg0, {{.*}}) {isVolatile = true}
tt.func public @cfg_region_write(%src: !tt.ptr<i32>, %take: i1, %read: i1, %written: i32) -> tensor<16xi32> {
  %v = scf.execute_region -> tensor<16xi32> no_inline {
    cf.cond_br %take, ^write, ^join
  ^write:
    %slot = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %data = tt.splat %written : i32 -> tensor<1xi32>
    tt.store %slot, %data : tensor<1x!tt.ptr<i32>>
    cf.br ^join
  ^join:
    cf.br ^load
  ^load:
    %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %skip = arith.constant dense<1> : tensor<16xi32>
    %zero = arith.constant dense<0> : tensor<16xi32>
    %mask = arith.cmpi ne, %i, %skip : tensor<16xi32>
    %base = tt.splat %src : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %i : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %val = scf.if %read -> tensor<16xi32> {
      %loaded = tt.load %ptr, %mask, %zero : tensor<16x!tt.ptr<i32>>
      scf.yield %loaded : tensor<16xi32>
    } else {
      scf.yield %zero : tensor<16xi32>
    }
    scf.yield %val : tensor<16xi32>
  }
  tt.return %v : tensor<16xi32>
}

// -----

// A write to another root can reach the load. A write to %src in a
// sibling branch and the store after the load cannot reach this load.
// CHECK-LABEL: tt.func public @cfg_no_prior_source_write(
// CHECK: func.call @triton_indirect_load{{[^(]*}}(%arg0, {{.*}}) {isVolatile = false}
tt.func public @cfg_no_prior_source_write(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %take: i1, %written: i32) -> tensor<16xi32> {
  %other = tt.splat %dst : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %slot = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %data = tt.splat %written : i32 -> tensor<1xi32>
  tt.store %other, %data : tensor<1x!tt.ptr<i32>>
  %zero = arith.constant dense<0> : tensor<16xi32>
  cf.cond_br %take, ^write, ^read
^write:
  tt.store %slot, %data : tensor<1x!tt.ptr<i32>>
  tt.return %zero : tensor<16xi32>
^read:
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %skip = arith.constant dense<1> : tensor<16xi32>
  %mask = arith.cmpi ne, %i, %skip : tensor<16xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
  %v = tt.load %ptr, %mask, %zero : tensor<16x!tt.ptr<i32>>
  tt.store %slot, %data : tensor<1x!tt.ptr<i32>>
  tt.return %v : tensor<16xi32>
}

// -----

// Revisit the load's block through a backedge. With %trip = 2,
// the second load must observe the first iteration's write.
// CHECK-LABEL: tt.func public @cfg_region_backedge(
// CHECK: func.call @triton_indirect_load{{[^(]*}}(%arg0, {{.*}}) {isVolatile = true}
tt.func public @cfg_region_backedge(%src: !tt.ptr<i32>, %trip: i32, %written: i32) -> tensor<16xi32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %v = scf.execute_region -> tensor<16xi32> no_inline {
    cf.br ^body(%c0 : i32)
  ^body(%it: i32):
    %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %skip = arith.constant dense<1> : tensor<16xi32>
    %zero = arith.constant dense<0> : tensor<16xi32>
    %mask = arith.cmpi ne, %i, %skip : tensor<16xi32>
    %base = tt.splat %src : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %i : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %val = tt.load %ptr, %mask, %zero : tensor<16x!tt.ptr<i32>>
    %slot = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %data = tt.splat %written : i32 -> tensor<1xi32>
    tt.store %slot, %data : tensor<1x!tt.ptr<i32>>
    %next = arith.addi %it, %c1 : i32
    %again = arith.cmpi slt, %next, %trip : i32
    cf.cond_br %again, ^body(%next : i32), ^exit
  ^exit:
    scf.yield %val : tensor<16xi32>
  }
  tt.return %v : tensor<16xi32>
}

// -----

// The cycle itself is read-only. A write in the exit block cannot
// reach another iteration, so the load stays non-volatile.
// CHECK-LABEL: tt.func public @cfg_write_only_on_exit(
// CHECK: func.call @triton_indirect_load{{[^(]*}}(%arg0, {{.*}}) {isVolatile = false}
tt.func public @cfg_write_only_on_exit(%src: !tt.ptr<i32>, %trip: i32, %written: i32) -> tensor<16xi32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %v = scf.execute_region -> tensor<16xi32> no_inline {
    cf.br ^body(%c0 : i32)
  ^body(%it: i32):
    %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %skip = arith.constant dense<1> : tensor<16xi32>
    %zero = arith.constant dense<0> : tensor<16xi32>
    %mask = arith.cmpi ne, %i, %skip : tensor<16xi32>
    %base = tt.splat %src : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %i : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %val = tt.load %ptr, %mask, %zero : tensor<16x!tt.ptr<i32>>
    %next = arith.addi %it, %c1 : i32
    %again = arith.cmpi slt, %next, %trip : i32
    cf.cond_br %again, ^body(%next : i32), ^exit
  ^exit:
    %slot = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %data = tt.splat %written : i32 -> tensor<1xi32>
    tt.store %slot, %data : tensor<1x!tt.ptr<i32>>
    scf.yield %val : tensor<16xi32>
  }
  tt.return %v : tensor<16xi32>
}

// -----

// CHECK-LABEL: tt.func public @cfg_memref_block_argument(
// CHECK: func.call @triton_indirect_load{{[^(]*}}(%arg0, {{.*}}) {isVolatile = true}
// With %take = true, lane 0 must observe the store. A non-entry block
// argument forwards the address of %src, so it cannot be a distinct root.
tt.func public @cfg_memref_block_argument(%src: !tt.ptr<i32>, %take: i1, %written: i32) -> tensor<16xi32> {
  %address = tt.ptr_to_int %src : !tt.ptr<i32> -> i64
  %alias = hivm.hir.pointer_cast(%address) : memref<16xi32>
  cf.cond_br %take, ^write(%alias : memref<16xi32>), ^read
^write(%slot: memref<16xi32>):
  %c0 = arith.constant 0 : index
  memref.store %written, %slot[%c0] : memref<16xi32>
  cf.br ^read
^read:
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %skip = arith.constant dense<1> : tensor<16xi32>
  %zero = arith.constant dense<0> : tensor<16xi32>
  %mask = arith.cmpi ne, %i, %skip : tensor<16xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
  %v = tt.load %ptr, %mask, %zero : tensor<16x!tt.ptr<i32>>
  tt.return %v : tensor<16xi32>
}

// -----

// The first iteration writes %other. In the next iteration the carried
// buffer is %src, so its root cannot be inferred from the init alone.
// CHECK-LABEL: tt.func public @changed_loop_root(
// CHECK: func.call @triton_indirect_load{{[^(]*}}(%arg0, {{.*}}) {isVolatile = true}
tt.func public @changed_loop_root(%src: !tt.ptr<i32>, %other: memref<16xi32>, %written: i32) -> tensor<16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %address = tt.ptr_to_int %src : !tt.ptr<i32> -> i64
  %alias = hivm.hir.pointer_cast(%address) : memref<16xi32>
  %unused = scf.for %iv = %c0 to %c2 step %c1 iter_args(%slot = %other) -> (memref<16xi32>) {
    memref.store %written, %slot[%c0] : memref<16xi32>
    scf.yield %alias : memref<16xi32>
  }
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %skip = arith.constant dense<1> : tensor<16xi32>
  %zero = arith.constant dense<0> : tensor<16xi32>
  %mask = arith.cmpi ne, %i, %skip : tensor<16xi32>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
  %ptr = tt.addptr %base, %i : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
  %v = tt.load %ptr, %mask, %zero : tensor<16x!tt.ptr<i32>>
  tt.return %v : tensor<16xi32>
}
