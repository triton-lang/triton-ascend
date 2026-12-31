# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TTIR scoring, isolated selection and bounded backend compilation; CPU-only."""
from block_batching_test_utils import assign_npu  # noqa: F401 - CPU-only fixture
from block_batching_test_utils import parse
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
import pytest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from triton._C.libtriton import ascend, ir
from triton.backends.ascend import block_batching as batching
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget


def test_data_only_scalar_through_generator_arithmetic(tmp_path):
    module = parse(
        tmp_path, '''module {
      tt.func public @gen(%out: !tt.ptr<i32>, %seed: i32) {
        %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
        %s = tt.splat %seed : i32 -> tensor<8xi32>
        %v = arith.addi %s, %r : tensor<8xi32>
        %bits = arith.muli %v, %v : tensor<8xi32>
        %keep = arith.cmpi ult, %bits, %v : tensor<8xi32>
        %data = arith.select %keep, %bits, %v : tensor<8xi1>, tensor<8xi32>
        %p = tt.splat %out : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
        %ptrs = tt.addptr %p, %r : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
        tt.store %ptrs, %data : tensor<8x!tt.ptr<i32>>
        tt.return
      }
    }''')
    assert list(ascend.block_data_only_arguments(module, 2)) == [1]
    assert list(ascend.block_data_only_arguments(module, 3)) == []


def test_address_mask_and_control_scalars_keep_their_values(tmp_path):
    module = parse(
        tmp_path, '''module {
      tt.func public @mixed(%direct: i32, %data: i32, %out: !tt.ptr<i32>,
                            %indirect: i32, %bound: i32, %count: index, %branch: i1,
                            %slot: !tt.ptr<!tt.ptr<i32>>, %escaped: i32) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %p = tt.addptr %out, %direct : !tt.ptr<i32>, i32
        %offset = arith.addi %indirect, %indirect : i32
        %q = tt.addptr %p, %offset : !tt.ptr<i32>, i32
        %mask = arith.cmpi slt, %direct, %bound : i32
        scf.for %i = %c0 to %count step %c1 {
          scf.if %branch {
            tt.store %q, %direct : !tt.ptr<i32>
          }
        }
        %stored_ptr = tt.addptr %p, %escaped : !tt.ptr<i32>, i32
        tt.store %slot, %stored_ptr : !tt.ptr<!tt.ptr<i32>>
        tt.store %p, %data, %mask : !tt.ptr<i32>
        tt.return
      }
    }''')
    assert list(ascend.block_data_only_arguments(module, 9)) == [1]


class TestTtirAnalysis(unittest.TestCase):

    def score(self, text, scalar_arguments=None, **options):
        context = ir.context()
        ir.load_dialects(context)
        AscendBackend(GPUTarget("npu", "Ascend950", 32)).load_dialects(context)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.mlir"
            source.write_text(text)
            module = ir.parse_mlir_module(str(source), context)
        request = dict(contract=dict(grid=[256, 1, 1]), factor=1, axis=-1, cv=False, arch="Ascend950", cores=56)
        request.update(options)
        if scalar_arguments is not None:
            request["scalar_arguments"] = scalar_arguments
        original = str(module)
        result = json.loads(ascend.score_block_ttir(module, json.dumps(request)))
        self.assertEqual(str(module), original)
        return result

    def test_dynamic_loop_declines_instead_of_assuming_one_iteration(self):
        result = self.score('''module {
          tt.func public @kernel(%n: index, %out: !tt.ptr<i32>) {
            %zero = arith.constant 0 : index
            %one = arith.constant 1 : index
            scf.for %i = %zero to %n step %one {
              %value = arith.addi %i, %one : index
              %stored = arith.index_cast %value : index to i32
              tt.store %out, %stored : !tt.ptr<i32>
              scf.yield
            }
            tt.return
          }
        }''')
        self.assertEqual(result["status"], "TTIR_MODEL_UNSUPPORTED")
        self.assertIn("dynamic loop", result["error"])

    def test_rejection_message_survives_exception_destruction(self):
        # Disable glibc's tcache so freed exception storage is overwritten.
        script = '''
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
tests = runpy.run_path(sys.argv[1])
case = tests['TestTtirAnalysis']()
for _ in range(20):
    case.test_dynamic_loop_declines_instead_of_assuming_one_iteration()
    case.test_missing_target_resources_cannot_use_a5_defaults()
'''
        env = dict(os.environ, GLIBC_TUNABLES="glibc.malloc.tcache_count=0", MALLOC_PERTURB_="165")
        result = subprocess.run([sys.executable, "-c", script, __file__], env=env, capture_output=True, text=True,
                                timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_launch_scalar_specializes_loop_without_changing_executable_ir(self):
        text = '''module {
          tt.func public @kernel(%n: index, %out: !tt.ptr<i32>) {
            %zero = arith.constant 0 : index
            %one = arith.constant 1 : index
            scf.for %i = %zero to %n step %one {
              %stored = arith.index_cast %i : index to i32
              tt.store %out, %stored : !tt.ptr<i32>
            }
            tt.return
          }
        }'''
        result = self.score(text, [7, None])
        self.assertEqual(result["status"], "TTIR_COST_ESTIMATED")
        self.assertEqual(result["memory_requests"], 7)
        self.assertFalse(result["loop_trip_upper_bound"])

    def test_persistent_loop_uses_grid_range_for_worst_core(self):
        result = self.score('''module {
          tt.func public @kernel(%out: !tt.ptr<i32>) {
            %pid = tt.get_program_id x : i32
            %grid = tt.get_num_programs x : i32
            %upper = arith.constant 1000 : i32
            scf.for %i = %pid to %upper step %grid : i32 {
              tt.store %out, %i : !tt.ptr<i32>
            }
            tt.return
          }
        }''')
        self.assertEqual(result["status"], "TTIR_COST_ESTIMATED")
        self.assertEqual(result["memory_requests"], 4)
        self.assertTrue(result["loop_trip_upper_bound"])

    def test_frontend_liveness_never_claims_final_ub_validation(self):
        result = self.score('''module {
          tt.func public @kernel(%x: tensor<128xf32>) {
            %v = arith.mulf %x, %x : tensor<128xf32>
            tt.return
          }
        }''')
        self.assertEqual(result["status"], "TTIR_COST_ESTIMATED")
        self.assertFalse(result["resource_checked"])

    def test_equivalent_duplicate_expressions_have_the_same_cost(self):
        template = '''module {
          tt.func public @kernel(%x: tensor<128xf32>, %out: tensor<128x!tt.ptr<f32>>) {
            %a = arith.mulf %x, %x : tensor<128xf32>
            DUPLICATE
            %sum = arith.addf %a, RHS : tensor<128xf32>
            tt.store %out, %sum : tensor<128x!tt.ptr<f32>>
            tt.return
          }
        }'''
        shared = self.score(template.replace("DUPLICATE", "").replace("RHS", "%a"))
        duplicate = self.score(
            template.replace("DUPLICATE", "%b = arith.mulf %x, %x : tensor<128xf32>").replace("RHS", "%b"))
        self.assertEqual(shared["status"], "TTIR_COST_ESTIMATED")
        self.assertEqual(shared["score"], duplicate["score"])
        self.assertEqual(shared["estimated_live_bytes"], duplicate["estimated_live_bytes"])

    def test_scan_cost_accounts_for_retaining_all_prefix_values(self):
        reduction = '''module {
          tt.func public @kernel(%x: tensor<512xf32>, %out: !tt.ptr<f32>) {
            %v = "tt.reduce"(%x) ({
            ^bb0(%a: f32, %b: f32):
              %c = arith.addf %a, %b : f32
              tt.reduce.return %c : f32
            }) {axis = 0 : i32} : (tensor<512xf32>) -> f32
            tt.store %out, %v : !tt.ptr<f32>
            tt.return
          }
        }'''
        scan = '''module {
          tt.func public @kernel(%x: tensor<512xf32>, %out: tensor<512x!tt.ptr<f32>>) {
            %v = "tt.scan"(%x) ({
            ^bb0(%a: f32, %b: f32):
              %c = arith.addf %a, %b : f32
              tt.scan.return %c : f32
            }) {axis = 0 : i32, reverse = false} : (tensor<512xf32>) -> tensor<512xf32>
            tt.store %out, %v : tensor<512x!tt.ptr<f32>>
            tt.return
          }
        }'''
        self.assertGreater(self.score(scan)["vector_work"], self.score(reduction)["vector_work"])

    def test_small_dma_batches_do_not_charge_bytes_for_idle_tail_cores(self):

        def candidate(factor):
            size = 512 * factor
            text = '''module {
              tt.func public @kernel(%ptr: !tt.ptr<f32>) {
                %r = tt.make_range {start = 0 : i32, end = SIZE : i32} : tensor<SIZExi32>
                %p = tt.splat %ptr : !tt.ptr<f32> -> tensor<SIZEx!tt.ptr<f32>>
                %q = tt.addptr %p, %r : tensor<SIZEx!tt.ptr<f32>>, tensor<SIZExi32>
                %x = tt.load %q : tensor<SIZEx!tt.ptr<f32>>
                %y = arith.mulf %x, %x : tensor<SIZExf32>
                tt.store %q, %y : tensor<SIZEx!tt.ptr<f32>>
                tt.return
              }
            }'''.replace("SIZE", str(size))
            return self.score(text, factor=factor, axis=0)

        original, merged = candidate(1), candidate(4)
        self.assertEqual(original["status"], "TTIR_COST_ESTIMATED")
        self.assertEqual(merged["status"], "TTIR_COST_ESTIMATED")
        self.assertEqual(original["blocks"] * original["bytes_per_program"],
                         merged["blocks"] * merged["bytes_per_program"])
        self.assertLess(merged["score"], original["score"])

    def test_batched_scans_retain_serial_helper_cost_per_row(self):

        def candidate(factor):
            shape = "512" if factor == 1 else f"{factor}x512"
            axis = 0 if factor == 1 else 1
            text = '''module {
              tt.func public @kernel(%p: tensor<SHAPEx!tt.ptr<f32>>) {
                %x = tt.load %p : tensor<SHAPEx!tt.ptr<f32>>
                %y = "tt.scan"(%x) ({
                ^bb0(%a: f32, %b: f32):
                  %c = arith.addf %a, %b : f32
                  tt.scan.return %c : f32
                }) {axis = AXIS : i32, reverse = false} :
                    (tensor<SHAPExf32>) -> tensor<SHAPExf32>
                tt.store %p, %y : tensor<SHAPEx!tt.ptr<f32>>
                tt.return
              }
            }'''.replace("SHAPE", shape).replace("AXIS", str(axis))
            return self.score(text, factor=factor, axis=0)

        original = candidate(1)
        self.assertEqual(original["status"], "TTIR_COST_ESTIMATED")
        for factor in (2, 4):
            merged = candidate(factor)
            self.assertEqual(merged["status"], "TTIR_COST_ESTIMATED")
            self.assertGreater(merged["score"], original["score"])

    def test_minimum_predicted_gain_threshold(self):
        for arch in ("Ascend910_9382", "Ascend910_9391", "Ascend910B2", "Ascend950PR_9579", "Ascend910_9589", ""):
            for factor in (2, 4):
                for kind in ("vv", "batch", "M", "N"):
                    for score in (49.99, 50, 50.01, 94.99, 95, 95.01):
                        with self.subTest(arch=arch, factor=factor, kind=kind, score=score):
                            allowed = score < 50 if arch.startswith("Ascend910_93") else score <= 95
                            rows = [
                                dict(factor=f, axis=-1 if f == 1 else 0, status="TTIR_COST_ESTIMATED",
                                     score=100 if f == 1 else score, cores=56, blocks=256 // f, cv=kind != "vv",
                                     merge_kind="unmerged" if f == 1 else kind) for f in (1, factor)
                            ]
                            request = dict(action="rank_ttir", arch=arch, contract=dict(grid=[256, 1, 1]),
                                           candidates=rows)
                            result = json.loads(ascend.select_block_candidates(json.dumps(request)))
                            self.assertEqual(result["factor"], factor if allowed else 1)
                            if not allowed:
                                self.assertEqual(result["ranked_candidates"], ["unmerged"])

    def test_minimum_predicted_gain_filters_before_short_batch_override(self):
        request = dict(
            action="rank_ttir", contract=dict(grid=[4, 1, 1]), candidates=[
                dict(factor=1, axis=-1, status="TTIR_COST_ESTIMATED", score=100, cores=56, blocks=4, cv=True,
                     merge_kind="unmerged"),
                dict(factor=2, axis=0, status="TTIR_COST_ESTIMATED", score=96, cores=56, blocks=2, cv=True,
                     merge_kind="batch"),
                dict(factor=4, axis=0, status="TTIR_COST_ESTIMATED", score=94.9, cores=56, blocks=1, cv=True,
                     merge_kind="batch")
            ])
        result = json.loads(ascend.select_block_candidates(json.dumps(request)))
        self.assertEqual(result["factor"], 4)
        self.assertEqual(result["ranked_candidates"], ["a0_f4", "unmerged"])
        for arch in ("Ascend910_9382", "Ascend910_9391"):
            request["arch"] = arch
            request["candidates"][1]["score"] = 50
            request["candidates"][2]["score"] = 49.99
            result = json.loads(ascend.select_block_candidates(json.dumps(request)))
            self.assertEqual(result["factor"], 4)
            self.assertEqual(result["ranked_candidates"], ["a0_f4", "unmerged"])

    def test_selection_worker_passes_target_to_ranking(self):
        from triton.backends.ascend import block_auto

        def lower(axis, factor):
            return object(), {"selected_axis": -1 if factor == 1 else 0}

        def score(module, request):
            factor = json.loads(request)["factor"]
            return json.dumps(
                dict(factor=factor, axis=-1 if factor == 1 else 0, status="TTIR_COST_ESTIMATED",
                     score={1: 100, 2: 75, 4: 60}[factor], cores=48, blocks=256 // factor))

        for arch, expected in (("Ascend910_9382", 1), ("Ascend910_9391", 1), ("Ascend910B2", 4), ("Ascend950", 4)):
            with self.subTest(arch=arch), patch.object(ascend, "score_block_ttir", side_effect=score):
                result = block_auto.select(dict(grid=[256, 1, 1]), [], arch, (False, 24, 48), -1, False, lower)
                self.assertEqual(result["selected_factor"], expected)

    def test_missing_baseline_cost_forces_f1(self):
        request = dict(
            action="rank_ttir", contract=dict(grid=[256, 1, 1]), candidates=[
                dict(factor=1, axis=-1, status="TTIR_MODEL_UNSUPPORTED"),
                dict(factor=2, axis=0, status="TTIR_COST_ESTIMATED", score=1, cores=56, blocks=128)
            ])
        result = json.loads(ascend.select_block_candidates(json.dumps(request)))
        self.assertEqual(result["factor"], 1)
        self.assertFalse(result["model_complete"])

    def test_dot_output_extent_excludes_reduction_and_batch_dimensions(self):
        for batch, m, n, k in ((1, 64, 32, 128), (128, 32, 64, 32), (2, 128, 32, 32), (2, 32, 128, 32)):
            with self.subTest(batch=batch, m=m, n=n, k=k):
                prefix = f"{batch}x" if batch > 1 else ""
                a, b, out = f"{prefix}{m}x{k}", f"{prefix}{k}x{n}", f"{prefix}{m}x{n}"
                result = self.score(
                    f'''module {{
                  tt.func public @kernel(%a: tensor<{a}xf16>, %b: tensor<{b}xf16>,
                                         %out: tensor<{out}x!tt.ptr<f32>>) {{
                    %zero = arith.constant dense<0.0> : tensor<{out}xf32>
                    %dot = tt.dot %a, %b, %zero : tensor<{a}xf16> * tensor<{b}xf16> -> tensor<{out}xf32>
                    tt.store %out, %dot : tensor<{out}x!tt.ptr<f32>>
                    tt.return
                  }}
                }}''', cv=True)
                self.assertEqual(result["status"], "TTIR_COST_ESTIMATED", result)
                self.assertEqual(result["max_dot_output_extent"], max(m, n))

    def test_large_batch_tiles_are_excluded_from_all_automatic_choices(self):
        for groups in (4, 256):
            for cv, kind, extent in ((True, "batch", 32), (True, "batch", 64), (True, "batch", 128), (True, "M", 128),
                                     (True, "N", 128), (False, "vv", 128)):
                with self.subTest(groups=groups, cv=cv, kind=kind, extent=extent):
                    rows = [
                        dict(factor=f, axis=-1 if f == 1 else 0, status="TTIR_COST_ESTIMATED", score=100 / f, cores=56,
                             blocks=groups // f, cv=cv, merge_kind="unmerged" if f == 1 else kind,
                             max_dot_output_extent=extent) for f in (1, 2, 4)
                    ]
                    result = json.loads(
                        ascend.select_block_candidates(
                            json.dumps(
                                dict(action="rank_ttir", contract=dict(grid=[groups, 1, 1], core_floor=0),
                                     candidates=rows))))
                    limited = cv and kind == "batch" and extent > 64
                    if limited:
                        self.assertEqual(result["factor"], 1)
                        self.assertEqual(result["reason"], "CV_BATCH_TILE_LIMIT_EXCEEDED")
                        self.assertEqual(result["ranked_candidates"], ["unmerged"])
                        for factor in (2, 4):
                            row = result["candidates"][f"a0_f{factor}"]
                            self.assertEqual(row["status"], "TTIR_COST_ESTIMATED")
                            self.assertEqual(row["selection_reason"], "CV_BATCH_TILE_LIMIT_EXCEEDED")
                    else:
                        self.assertGreater(result["factor"], 1)
                        self.assertEqual(set(result["ranked_candidates"]), {"unmerged", "a0_f2", "a0_f4"})

    def test_supported_targets_share_scores_with_explicit_core_counts(self):
        text = """module { tt.func public @kernel(%out: !tt.ptr<i32>) {
          %zero = arith.constant 0 : i32
          tt.store %out, %zero : !tt.ptr<i32>
          tt.return
        }}"""
        for cores in (20, 48, 56):
            expected = [self.score(text, cores=cores, factor=f, axis=-1 if f == 1 else 0) for f in (1, 2, 4)]
            for arch in ("Ascend950PR_9579", "Ascend910_9589", "Ascend910_9391", "Ascend910B1", "Ascend910B2",
                         "Ascend910B3", "Ascend910B4"):
                rows = [self.score(text, arch=arch, cores=cores, factor=f, axis=-1 if f == 1 else 0) for f in (1, 2, 4)]
                self.assertEqual(rows, expected, arch)
                self.assertTrue(all(row["status"] == "TTIR_COST_ESTIMATED" for row in rows), arch)
                self.assertTrue(all(row["model"] == "ttir-relative-v3" for row in rows), arch)
                result = json.loads(
                    ascend.select_block_candidates(
                        json.dumps(dict(action="rank_ttir", arch=arch, contract=dict(grid=[256, 1, 1]),
                                        candidates=rows))))
                self.assertEqual(result["factor"], 4, arch)
                self.assertEqual(result["candidates"]["a0_f4"]["cores"], cores, arch)

    def test_unmodeled_ceil_keeps_baseline_on_all_supported_targets(self):
        text = '''module { tt.func public @kernel(%out: tensor<13x!tt.ptr<f32>>, %x: tensor<13xf32>) {
          %v = math.ceil %x : tensor<13xf32>
          tt.store %out, %v : tensor<13x!tt.ptr<f32>>
          tt.return
        }}'''
        for arch in ("Ascend950", "Ascend910_9391", "Ascend910B2"):
            rows = [
                self.score(text, arch=arch, cores=48, factor=f, axis=-1 if f == 1 else 2,
                           contract=dict(grid=[1, 1, 256])) for f in (1, 2, 4)
            ]
            for row in rows:
                self.assertEqual(row["status"], "TTIR_MODEL_UNSUPPORTED", arch)
                self.assertIn("unsupported TTIR cost operation: math.ceil", row["error"], arch)
            result = json.loads(
                ascend.select_block_candidates(
                    json.dumps(dict(action="rank_ttir", contract=dict(grid=[1, 1, 256]), candidates=rows))))
            self.assertEqual(result["factor"], 1, arch)
            self.assertEqual(result["reason"], "TTIR_BASELINE_MODEL_UNSUPPORTED", arch)

    def test_missing_target_resources_cannot_use_a5_defaults(self):
        result = self.score("module { tt.func public @kernel() { tt.return } }", cores=0)
        self.assertEqual(result["status"], "TTIR_MODEL_UNSUPPORTED")


class TestCompileContextCache(unittest.TestCase):

    def setUp(self):
        from triton import knobs
        from triton.backends.ascend import compiler
        self.compiler, self.knobs = compiler, knobs
        self.backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950", 32))
        self.cache = {}
        self.options = dict(block_batching_factor="auto")
        stack = ExitStack()
        self.addCleanup(stack.close)
        for group in (knobs.compilation, knobs.ascend, knobs.cache):
            stack.enter_context(group.scope())
        knobs.compilation.always_compile = False
        knobs.ascend.compile_only = False
        stack.enter_context(patch.dict("os.environ", NPU_DEVICE_LIMIT="28,56"))
        self.cores = stack.enter_context(patch.object(compiler, "_graph_optimize_core_num", return_value=28))
        self.limit = stack.enter_context(patch.object(compiler, "_compile_device_limit", return_value=(False, 28, 56)))
        self.parse = stack.enter_context(patch.object(self.backend, "parse_options", wraps=self.backend.parse_options))

    def prepare(self, options=None, cache=None):
        return self.backend.prepare_block_compile_options(self.options if options is None else options,
                                                          cache=self.cache if cache is None else cache)

    def test_shapes_and_runtime_arguments_do_not_repeat_target_preparation(self):
        first = self.prepare()
        second = self.prepare(dict(self.options, size=512, block_auto_contract="new", block_batching_grid=(32, 1, 1)))
        self.assertEqual(first["block_compile_context"], second["block_compile_context"])
        self.assertEqual(second["size"], 512)
        self.parse.assert_called_once()
        self.limit.assert_called_once()

    def test_device_cache_clear_and_configuration_changes_refresh(self):
        self.prepare()
        self.prepare(cache={})
        self.cache.clear()
        self.prepare()
        with patch.dict("os.environ", NPU_DEVICE_LIMIT="14,28"):
            self.prepare()
        self.knobs.cache.dir += "-other"
        self.prepare()
        self.knobs.ascend.npu_compiler_path = "/other/compiler"
        # The real option parser validates this executable; substitute only
        # that parser while checking that the preparation cache misses.
        parsed = self.parse.return_value = SimpleNamespace(block_compile_context=None, enable_graph_optimize=True,
                                                           compile_on_910_95=True, is_pure_simt=False)
        self.parse.side_effect = lambda _: parsed
        self.prepare()
        self.prepare(dict(self.options, enable_graph_optimize=False))
        self.assertEqual(self.parse.call_count, 7)

    def test_explicit_context_and_compile_only_retain_validation(self):
        self.prepare()
        self.knobs.ascend.compile_only = True
        with self.assertRaisesRegex(ValueError, "explicit block_compile_context"):
            self.prepare()
        context = ("Ascend950", 14, (True, 14, 28), None)
        self.assertEqual(
            self.prepare(dict(self.options, block_compile_context=context))["block_compile_context"], context)
        with self.assertRaises(ValueError):
            self.prepare(dict(self.options, block_compile_context=("Ascend950", 14, None, None)))

    def test_failed_target_queries_remain_retryable(self):
        self.limit.side_effect = ValueError("bad limit")
        with self.assertRaisesRegex(ValueError, "bad limit"):
            self.prepare()
        self.assertEqual(self.cache, {})
        self.limit.side_effect = None
        self.cores.return_value = 0
        self.prepare()
        self.prepare()
        self.assertEqual(self.cache, {})
        self.cores.return_value = 28
        self.prepare()
        self.prepare()
        self.assertEqual(self.parse.call_count, 4)

    def test_forced_compilation_reuses_only_launch_target_preparation(self):
        self.knobs.compilation.always_compile = True
        first = self.prepare()
        self.assertEqual(self.prepare(), first)
        self.parse.assert_called_once()
        with patch.dict("os.environ", NPU_DEVICE_LIMIT="14,28"):
            self.prepare()
        self.assertEqual(self.parse.call_count, 2)
        # Actual compilation does not supply the per-device launch cache.
        self.backend.prepare_block_compile_options(self.options)
        self.backend.prepare_block_compile_options(self.options)
        self.assertEqual(self.parse.call_count, 4)
        self.cache.clear()
        self.prepare()
        self.assertEqual(self.parse.call_count, 5)

    def test_simt_keeps_refreshing_its_runtime_configuration(self):
        self.parse.side_effect = lambda _: SimpleNamespace(block_compile_context=None, enable_graph_optimize=True,
                                                           compile_on_910_95=True, is_pure_simt=True)
        with patch.object(self.compiler, "get_simt_stack_limit", side_effect=[1152, 2048]):
            self.assertEqual(self.prepare()["block_compile_context"][3], 1152)
            self.assertEqual(self.prepare()["block_compile_context"][3], 2048)
        self.assertEqual(self.cache, {})


class Tensor:
    dtype = "torch.float32"
    shape = (256, 512)

    def stride(self):
        return (512, 1)

    def storage_offset(self):
        return 0


class TestHostIntegration(unittest.TestCase):

    def setUp(self):
        self.calls = []
        self.batching = batching
        capture = patch.object(self.batching, "_capture_state", return_value=False)
        self.capture = capture.start()
        self.addCleanup(capture.stop)
        self.fn = SimpleNamespace(fn=lambda: None, arg_names=["x", "size", "BLOCK"])
        self.kwargs = dict(block_batching_factor="auto", BLOCK=512)

    def bind(self, *args, **kwargs):
        self.calls.append("bind")
        return dict(x=args[0], size=args[1], BLOCK=kwargs["BLOCK"]), [("*fp32", None), ("i32", None),
                                                                      ("constexpr", 512)], kwargs

    def request(self, options, grid=(256, )):
        from triton.runtime.autotuner import _in_autotune
        return self.batching._request(options, True, _in_autotune.get(), grid, self.fn.arg_names)

    def test_auto_contract_uses_bound_values_and_excludes_constexpr(self):
        args = (Tensor(), 131072)
        plain, request = self.request(self.kwargs)
        bound, spec, _ = self.bind(*args, **plain)
        options = self.batching._prepare_launch(request, (256, 1, 1), bound, spec, False)
        contract = options["block_auto_contract"]
        self.assertEqual(contract["argument_order"], ["x", "size"])
        self.assertEqual(contract["grid"], (256, 1, 1))
        self.assertEqual(contract["arguments"]["x"]["shape"], [256, 512])
        self.assertNotIn("block_auto_contract", self.kwargs)
        self.assertEqual(self.calls, ["bind"])
        self.assertEqual(self.request(dict(BLOCK=512)), (plain, request))

    def test_generalization_only_removes_proven_data_arguments(self):
        for value in (-1, 0, 1, 2, 64):
            arguments = {"data": {"value": value}, "bound": {"value": value}}
            self.batching._generalize_data_arguments(arguments, ("data", ))
            self.assertEqual(arguments["bound"], {"value": value})
            self.assertEqual(arguments["data"], {} if value > 1 else {"value": value})

    def test_generic_autotune_default_and_explicit_options(self):
        from contextlib import nullcontext
        from triton.runtime import autotuner

        def launch(*args, grid, **options):
            prepared, request = self.request(options, grid)
            seen.append(request)
            return prepared

        def bench(fn, quantiles):
            fn()
            return 1.0

        def hook(*args, **kwargs):
            self.assertIsNone(self.request(self.kwargs)[1])

        self.fn.run = self.fn.warmup = launch
        for source, factor in (("default", None), ("call", "auto"), ("config", "auto"), ("call", 2), ("config", 2),
                               ("call", 4), ("config", 4)):
            with self.subTest(source=source, factor=factor):
                seen = []
                self.calls.clear()
                self.capture.reset_mock()
                option = {} if factor is None else dict(block_batching_factor=factor)
                configs = [
                    autotuner.Config(dict(BLOCK=b, **(option if source == "config" else {})), pre_hook=hook)
                    for b in (256, 512)
                ]
                tuned = autotuner.Autotuner(self.fn, self.fn.arg_names, configs, ["size"], None, None, pre_hook=hook,
                                            post_hook=hook, do_bench=bench)
                options = dict(grid=(256, ), **(option if source == "call" else {}))
                with patch.object(autotuner, "_exact_request_scope", nullcontext):
                    tuned.warmup(Tensor(), 131072, **options)
                    tuned.run(Tensor(), 131072, **options)
                    tuned.run(Tensor(), 131072, **options)  # Cached best configuration.
                self.assertEqual(seen, [None] * 6)
                if factor is None:
                    self.assertEqual(self.calls, [])
                    self.capture.assert_not_called()
                self.assertFalse(autotuner._in_autotune.get())
                launch(Tensor(), 131072, grid=(256, ), BLOCK=512)
                self.assertEqual(seen[-1], "auto")

    def test_generic_autotune_scope_resets_on_failure(self):
        from contextlib import nullcontext
        from triton.runtime import autotuner

        def fail(*args, **kwargs):
            self.assertTrue(autotuner._in_autotune.get())
            raise RuntimeError("kernel failed")

        self.fn.run = self.fn.warmup = fail
        config = autotuner.Config(dict(BLOCK=512))
        tuned = autotuner.Autotuner(self.fn, self.fn.arg_names, [config], [], None, None, do_bench=lambda fn, **_: fn())
        tuned.nargs = {}
        with patch.object(autotuner, "_exact_request_scope", nullcontext):
            for invoke in (lambda: tuned._bench(config=config), tuned.run, tuned.warmup):
                with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                    invoke()
                self.assertFalse(autotuner._in_autotune.get())

    def test_generic_autotune_scope_covers_nested_launches_and_restores_context(self):
        from concurrent.futures import ThreadPoolExecutor
        from triton.runtime import autotuner

        self.kwargs.pop("block_batching_factor")

        @autotuner._autotune_scope
        def inner():
            self.assertIsNone(self.request(self.kwargs)[1])
            raise RuntimeError("inner failed")

        @autotuner._autotune_scope
        def outer(pool):
            self.assertEqual(pool.submit(self.request, self.kwargs).result()[1], "auto")
            with self.assertRaisesRegex(RuntimeError, "inner failed"):
                inner()
            self.assertIsNone(self.request(self.kwargs)[1])
            self.fn.arg_names.append("block_batching_factor")
            self.assertIs(self.request(self.kwargs)[0], self.kwargs)

        with ThreadPoolExecutor(max_workers=1) as pool:
            outer(pool)
        self.assertFalse(autotuner._in_autotune.get())

    def test_ubtuner_disables_batching_without_an_outer_autotuner(self):
        from triton.backends.ascend.runtime.ubtuner import UBConfig, UBTuner

        tuned = UBTuner(self.fn)
        self.fn.run = lambda **options: self.request(options)[1]
        self.assertIsNone(tuned.run(block_batching_factor=2))

        def find(**options):
            self.assertIsNone(self.request(self.kwargs)[1])
            return UBConfig()

        with patch.object(tuned, "_find_best_config", find):
            tuned.get_best_config()
        self.assertEqual(self.request({})[1], "auto")

    def test_incomplete_tensor_metadata_does_not_break_default_launch(self):
        self.assertEqual(self.batching._argument(object()), {"kind": "unsupported"})
        self.assertIsNone(self.batching._prepare_launch("auto", (256, 1, 1), {"x": object()}, [("*fp32", None)], True))

    def test_finite_scalars_only(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            self.assertEqual(self.batching._argument(value), {"kind": "unsupported"})
        self.assertEqual(self.batching._argument(1.25), {"kind": "scalar", "value": 1.25})

    def test_manual_options_do_not_split_baseline(self):
        for factor in (1, 2, 4):
            options = dict(self.kwargs, block_batching_factor=factor, block_batching_axis=1,
                           block_batching_layout="semantic_only")
            plain, request = self.request(options)
            self.assertEqual(plain, {"BLOCK": 512})
            self.assertEqual(request, (factor, 1, "semantic_only") if factor > 1 else None)
            self.assertEqual(options["block_batching_factor"], factor)

    def test_callable_grid_is_left_to_jit(self):
        grid = Mock(side_effect=AssertionError("premature evaluation"))
        for factor in ("auto", 1, 2, 4):
            plain, request = self.request(dict(self.kwargs, block_batching_factor=factor), grid)
            self.assertEqual(plain, {"BLOCK": 512})
            self.assertIsNone(request)
        grid.assert_not_called()

    def test_invalid_options_are_rejected_even_when_autotuning(self):
        for factor in (0, -1, True, False, "2", None):
            with self.assertRaises(ValueError):
                self.batching._request({"block_batching_factor": factor}, False, True, lambda: None, ())


@pytest.mark.parametrize("mode", ["simd", "simt_only"])
def test_ordinary_binding_reuses_rotating_specializations_and_current_arguments(mode):
    import inspect
    import weakref
    import torch
    from triton.runtime.jit import KernelParam, create_function_from_signature, compute_cache_key
    from triton.backends.ascend.utils import _InternalNPUOptionInt

    def kernel(x, n, out, alpha=2):
        pass

    sig = inspect.signature(kernel)
    params = [KernelParam(i, p, False, False) for i, p in enumerate(sig.parameters.values())]
    backend = AscendBackend(GPUTarget("npu", "Ascend950", 0))
    binder = create_function_from_signature(sig, params, backend)
    keys = batching.get_launch_handler().create_key_cache()

    def key(x, n, **options):
        out = torch.empty_like(x)
        bound, spec, opts = binder(x, n, out=out, compile_mode=mode, **options)
        assert bound["x"] is x and bound["out"] is out and bound["alpha"] == 2
        return compute_cache_key(keys, spec, opts)

    x = torch.empty(33)
    ref = weakref.ref(x)
    sizes = (32, 1, 1 << 40)
    expected = [key(x, n) for n in sizes]
    assert len(set(expected)) == 3
    del x
    assert ref() is None
    buf = torch.empty(33)
    assert [key(buf, n) for n in sizes * 3] == expected * 3
    assert key(buf, 48) == expected[0]
    assert (key(buf, 33) != expected[0]) == (mode == "simt_only")
    assert (key(buf[1:], 32) != expected[0]) == (mode == "simt_only")
    assert key(buf.half(), 32) != expected[0]
    assert key(buf, 32, debug=True) != expected[0]
    tiled = key(buf, 32, grid_num_tiles=_InternalNPUOptionInt(512))
    assert tiled != expected[0] and key(buf, 32, grid_num_tiles=_InternalNPUOptionInt(256)) != tiled
    assert key(buf, 32, grid_num_tiles=512) == expected[0]
    keys.clear()
    assert [key(buf, n) for n in sizes] == expected


@pytest.mark.parametrize("arch,blocks", [("Ascend910_9391", 256), ("Ascend950", 4)])
def test_warm_f1_reuses_binding_with_current_inputs(arch, blocks):
    import torch
    import triton
    from triton.runtime.jit import compute_cache_key, create_function_from_signature

    @triton.jit
    def kernel(x, n, out, alpha=2):
        pass

    backend = AscendBackend(GPUTarget("npu", arch, 0))
    entry = batching.get_launch_handler()
    cache = entry.create_key_cache()
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    binder = Mock(wraps=bind, __globals__=bind.__globals__)
    kernel.device_caches[0] = cache.kernel_cache, cache, backend.target, backend, binder
    launch = entry.bind(kernel, backend, lambda *args, bound, **kw: bound, cache)
    x, out = torch.empty(64), torch.empty(64)
    for n in (32, 1):
        _, spec, opts = bind(x, n, out=out, compile_mode="simd")
        cache.kernel_cache[compute_cache_key(cache, spec, opts)] = object()

    def run(value, n, dst):
        return launch((value, n), dict(out=dst, compile_mode="simd"), (blocks, ), False, 0, 0)

    run(x, 32, out)
    binder.reset_mock()
    # A new address and a new runtime scalar can share the same specialization.
    other, dst = torch.empty_like(x), torch.empty_like(out)
    result = run(other, 48, dst)
    binder.assert_not_called()
    assert result["x"] is other and result["out"] is dst
    assert result["n"] == 48 and result["alpha"] == 2
    # The integer 1 specializes to a constant and needs a fresh binding.
    assert run(other, 1, dst)["n"] == 1
    binder.assert_called_once()
