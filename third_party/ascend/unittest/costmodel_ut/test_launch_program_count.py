"""Source-grid specialization for native route selection."""
import os
import unittest
from unittest.mock import Mock, patch

from triton.backends.ascend.compiler import AscendBackend


class LaunchProgramCountTest(unittest.TestCase):

    def setUp(self):
        env = patch.dict(os.environ, TRITON_ASCEND_COMPILE_MODE="", TRITON_ASCEND_AUTO_SIMT_SCOPE="")
        env.start()
        self.addCleanup(env.stop)
        self.options = dict(compile_mode="simd_simt", auto_simt_scope_mode="auto")
        self.resolve = AscendBackend.get_launch_compile_options

    def test_source_grid(self):
        for grid, count in [((56, ), 56), ((8, 7), 56), ([2, 3, 5], 30)]:
            self.assertEqual(self.resolve(grid, self.options, None), (grid, {"logical_program_count_hint": count}))
        for grid in [None, (), (0, ), (-1, ), (True, ), (1.5, ), (1, 2, 3, 4)]:
            self.assertEqual(self.resolve(grid, self.options, None), (grid, {}))

    def test_callable_report(self):
        grid = Mock(side_effect=lambda meta: (meta["BLOCK"], 3))
        bind = Mock(return_value={"BLOCK": 7})
        options = dict(self.options, auto_simt_scope_mode="report", logical_program_count_hint=0)
        self.assertEqual(self.resolve(grid, options, bind), ((7, 3), {"logical_program_count_hint": 21}))
        bind.assert_called_once_with()
        grid.assert_called_once_with({"BLOCK": 7})

    def test_passthrough(self):
        grid = Mock()
        for override in [
                dict(compile_mode="simd"),
                dict(auto_simt_scope_mode="off"),
                dict(logical_program_count_hint=77)
        ]:
            self.assertEqual(self.resolve(grid, {**self.options, **override}, None), (grid, {}))
        grid.assert_not_called()

    def test_environment(self):
        with patch.dict(os.environ, TRITON_ASCEND_COMPILE_MODE="simd_simt", TRITON_ASCEND_AUTO_SIMT_SCOPE="auto"):
            self.assertEqual(self.resolve((9, ), {}, None), ((9, ), {"logical_program_count_hint": 9}))
