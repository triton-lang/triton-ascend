# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run the block-pointer base rewrite and print its result for FileCheck."""
import sys

from triton._C.libtriton import ascend, ir, passes

context = ir.context()
ir.load_dialects(context)
ascend.load_dialects(context, allow_unregistered_dialects=True)
module = ir.parse_mlir_module(sys.argv[1], context)
module.context = context

ascend.passes.ttir.rewrite_block_ptr_base_ops(module, "test.consume")
assert module.verify()
pm = ir.pass_manager(context)
passes.common.add_cse(pm)
pm.run(module, "block_ptr_base_ops")
print(module.str_nodebug())
