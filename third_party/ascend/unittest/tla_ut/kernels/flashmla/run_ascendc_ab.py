"""Validate and benchmark Ascend C-aligned TLA FlashMLA sparse prefill vs upstream Ascend C."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

from ascendc_prefill import forward


def check(kk, reference, actual):
    import torch

    limits = (
        dict(abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=1e-5, dtype_for_cos_diff_calc=torch.float),
        dict(abs_tol=1e-6, rel_tol=2.01 / 65536),
        dict(abs_tol=1e-6, rel_tol=2.01 / 65536),
    )
    matches = [
        kk.check_is_allclose(name, got.float(), want.float(), **tolerance)
        for name, got, want, tolerance in zip(("out", "max", "lse"), actual, reference, limits, strict=True)
    ]
    if not all(matches):
        raise AssertionError("failed upstream precision criteria")


def profile_pair(paired, output):
    import shutil
    import torch
    from torch_npu import profiler

    output.parent.mkdir(parents=True, exist_ok=True)
    trace = output.parent / (output.stem + "-trace")
    if trace.exists():
        shutil.rmtree(trace)
    config = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level2,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
    )
    with profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            experimental_config=config,
            on_trace_ready=profiler.tensorboard_trace_handler(str(trace)),
    ) as p:
        paired()
        torch.npu.synchronize()
        p.step()
    report, = trace.rglob("kernel_details.csv")
    with report.open() as source:
        rows = [
            r for r in csv.DictReader(source)
            if any(s in r.get("Name", "") for s in ("sparse_attn_fwd", "flashmla_ascendc_prefill"))
        ]
    if len(rows) != 2:
        raise RuntimeError(f"expected two kernel profiles, got {len(rows)}: {[r.get('Name') for r in rows]}")
    output.write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(
            f"[PIPE] {r['Name'][:40]:40s} dur={r.get('Duration(us)','?')}us "
            f"mac={r.get('aic_mac_time(us)','?')}({r.get('aic_mac_ratio','?')}) "
            f"mte1={r.get('aic_mte1_time(us)','?')} mte2={r.get('aic_mte2_time(us)','?')} "
            f"fix={r.get('aic_fixpipe_time(us)','?')} aic_s={r.get('aic_scalar_time(us)','?')} | "
            f"aiv_v={r.get('aiv_vec_time(us)','?')}({r.get('aiv_vec_ratio','?')}) "
            f"aiv_s={r.get('aiv_scalar_time(us)','?')}({r.get('aiv_scalar_ratio','?')}) "
            f"aiv_mte2={r.get('aiv_mte2_time(us)','?')}({r.get('aiv_mte2_ratio','?')}) "
            f"aiv_mte3={r.get('aiv_mte3_time(us)','?')}({r.get('aiv_mte3_ratio','?')})",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--sq", type=int, default=4096)
    parser.add_argument("--kv", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--topk", type=int, default=640)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--full-check", action="store_true")
    parser.add_argument("--mask-check", action="store_true")
    parser.add_argument("--skip-small-checks", action="store_true")
    parser.add_argument("--gather-unroll", type=int, default=16)
    parser.add_argument("--unit-flag", action="store_true")
    parser.add_argument("--no-paired-pack", action="store_true")
    parser.add_argument("--no-reorder-gather", action="store_true")
    parser.add_argument("--double-qk-l0c", action="store_true")
    parser.add_argument("--mmad-dir", action="store_true")
    parser.add_argument("--per-frag-o", action="store_true")
    parser.add_argument("--q-l2-hint", type=int, default=-1)
    parser.add_argument("--extra-options", type=str, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pipe-profile", type=Path, default=None)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ir_dir = args.output.parent / (args.output.stem + "-ir")

    import torch
    import torch_npu  # noqa: F401

    sys.path[:0] = [str(args.upstream / "tests"), str(args.upstream)]
    import kernelkit as kk
    import lib
    import ref

    cfg = dict(
        gather_unroll=args.gather_unroll,
        use_unit_flag=args.unit_flag,
        use_paired_pack=not args.no_paired_pack,
        use_reorder_gather=not args.no_reorder_gather,
        double_qk_l0c=args.double_qk_l0c,
        use_mmad_dir=args.mmad_dir,
        use_per_frag_o=args.per_frag_o,
        q_l2_hint=args.q_l2_hint,
        extra_options=args.extra_options,
    )

    with torch.inference_mode():
        torch.npu.set_device(0)
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device("npu:0")
        torch.set_float32_matmul_precision("high")

        def launch(t):
            return forward(t.q, t.kv, t.indices, t.sm_scale, t.attn_sink, **cfg)

        passed_checks = []
        if not args.skip_small_checks:
            checks = [(args.topk, "random"), (max(args.topk, 128), "rebase"), (64, "single")]
            if args.mask_check:
                checks.extend(((max(args.topk, 128), "mask"), (args.topk, "duplicate")))
            for topk, pattern in checks:
                sq = 65 if pattern == "single" else 35
                small = lib.TestParam(sq, max(592, topk), topk, h_q=args.heads, seed=123, have_attn_sink=True)
                data = lib.generate_testcase(small)
                if pattern == "rebase":
                    data.indices.copy_(torch.arange(topk, dtype=torch.int32).expand_as(data.indices))
                    for h in range(0, args.heads, 64):
                        data.q[:, h:h + 32].fill_(16)
                        data.q[:, h + 32:h + 64].fill_(-16)
                    data.kv[:64].fill_(-0.25)
                    data.kv[64:128].fill_(0.5)
                    data.kv[128:topk].fill_(0.75)
                elif pattern == "mask":
                    data.indices[..., ::5].fill_(-1)
                    data.indices[..., 3::7].fill_(small.s_kv + 1)
                    data.indices[0].fill_(-1)
                elif pattern == "duplicate":
                    data.indices[..., 1::2].copy_(data.indices[..., ::2].clone())
                _, out, maximum, lse = ref.ref_sparse_attn_fwd(small, data)
                check(kk, (out, maximum, lse), launch(data))
                torch.npu.synchronize()
                print(f"FP32 reference passed, TopK={topk}, pattern={pattern}", flush=True)
                passed_checks.append(f"fp32:{pattern}:topk{topk}")

        if not args.samples and not args.full_check:
            return

        case = lib.TestParam(args.sq, args.kv, args.topk, h_q=args.heads, seed=123, have_attn_sink=True)
        data = lib.generate_testcase(case)
        official = lambda: lib.run_flash_mla_sparse_fwd(case, data)
        candidate = lambda: launch(data)
        check(kk, official(), candidate())
        torch.npu.synchronize()
        print("full-size upstream precision passed", flush=True)
        passed_checks.append(f"upstream:sq{args.sq}:h{args.heads}:kv{args.kv}:topk{args.topk}")

        _, compiled = forward(data.q, data.kv, data.indices, data.sm_scale, data.attn_sink, return_kernel=True, **cfg)
        ir_dir.mkdir(parents=True, exist_ok=True)
        tt_after = ir_dir / "kernel.ttadapter"
        tt_after.write_text(compiled.asm["ttadapter"])
        tt_sha = hashlib.sha256(tt_after.read_bytes()).hexdigest()

        if not args.samples:
            raw = dict(config=cfg, sq=args.sq, heads=args.heads, kv=args.kv, topk=args.topk,
                       passed_checks=passed_checks, ttadapter_sha256=tt_sha)
            args.output.write_text(json.dumps(raw, indent=2) + "\n")
            return

        flush = torch.empty(2_000_000_000, dtype=torch.int32)
        turn = 0

        def paired():
            nonlocal turn
            calls = (official, candidate) if turn % 2 == 0 else (candidate, official)
            for call in calls:
                flush.zero_()
                call()
            turn += 1

        result = kk.bench(paired, num_tests=args.samples, flush_l2=False)
        flops = lib.count_flop_and_mem_vol(case, data).fwd_flop
        measurements = {}
        for tag, symbol in (("deepseek", "sparse_attn_fwd"), ("tla", "flashmla_ascendc_prefill")):
            names = [name for name in result.time_ranges if symbol in name]
            if len(names) != 1:
                raise RuntimeError(f"expected one {tag} symbol, got {names}")
            samples = [(end - start) * 1e6 for start, end in result.time_ranges[names[0]]]
            if len(samples) != args.samples:
                raise RuntimeError(f"expected {args.samples} samples for {tag}, got {len(samples)}")
            median = statistics.median(samples)
            measurements[tag] = dict(median_us=median, tflops=flops / median / 1e6, samples_us=samples)

        pct = 100.0 * measurements["tla"]["tflops"] / measurements["deepseek"]["tflops"]
        raw = dict(
            config=cfg,
            sq=args.sq,
            heads=args.heads,
            kv=args.kv,
            topk=args.topk,
            passed_checks=passed_checks,
            ttadapter_sha256=tt_sha,
            measurements=measurements,
            pct_of_baseline=pct,
        )
        args.output.write_text(json.dumps(raw, indent=2) + "\n")
        print(
            f"RESULT: AscendC={measurements['deepseek']['median_us']:.2f}us ({measurements['deepseek']['tflops']:.2f} TFLOPS) | "
            f"TLA={measurements['tla']['median_us']:.2f}us ({measurements['tla']['tflops']:.2f} TFLOPS) | "
            f"{pct:.1f}% of baseline",
            flush=True,
        )
        if args.pipe_profile is not None:
            profile_pair(paired, args.pipe_profile)


if __name__ == "__main__":
    main()
