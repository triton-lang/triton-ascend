"""Read-only launch workload discovery for the native Ascend route selector."""
from dataclasses import replace
import hashlib
import json
import math
import os

FACTS = "auto_simt_readonly_integer_workload"


def capture_safe(tensor):
    import torch
    if tensor.device.type not in {"npu", "privateuseone", "cuda"}:
        return False
    api = torch.cuda if tensor.device.type == "cuda" else getattr(torch, "npu", None)
    query = getattr(api, "is_current_stream_capturing", None)
    if query is None:
        return False
    with api.device(tensor.device):
        return not query()


def snapshot(indices, arguments):
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    tensors = []
    for index in indices:
        value = arguments[index]
        if (not isinstance(value, torch.Tensor) or isinstance(value, FakeTensor)
                or type(value) not in (torch.Tensor, torch.nn.Parameter)
                or value.dtype not in (torch.int32, torch.int64) or value.is_meta
                or not value.is_contiguous() or not 0 < value.numel() <= 4096
                or not capture_safe(value)):
            return ()
        tensors.append(value)
    if sum(t.numel() for t in tensors) > 4096:
        return ()
    # A different pointer formal can alias a writable argument.
    for index, tensor in zip(indices, tensors):
        for pos, other in enumerate(arguments):
            if (pos != index and isinstance(other, torch.Tensor) and other.device == tensor.device
                    and torch._C._is_alias_of(tensor, other)):
                return ()
    return tuple((index, tuple(t.detach().cpu().reshape(-1).tolist())) for index, t in zip(indices, tensors))


def neutral(src, backend, options):
    from triton._C.libtriton import ir
    from . import compiler as c
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    mod = src.make_ir(backend.target, options, backend.get_codegen_implementation(options),
                      backend.get_module_map(), context)
    return str(c.make_ttir(mod, {}, options))


def analyze(text, target, opt):
    from . import compiler as c
    mod = c._parse_ttir_text(text)
    meta = {"compile_mode": "simd_simt", "target": target}
    if opt.enable_ttir_layout_merge:
        c._run_ttir_layout_merge(mod, meta)
    c._resolve_auto_blockify_v1_policy(str(mod), meta, opt)
    c._publish_route_transform_capability(meta, opt)
    analysis = c._build_costmodel_analysis_ttir(mod, meta, opt)
    c._run_cpp_simd_simt_costmodel(mod, meta, opt, analysis)
    report = json.loads(meta["auto_simt_scope_report"])
    return report


def evaluate(node, pid, values, scalars):
    op = node["op"]
    if op == "const":
        return scalars[node["argument_index"]] if node.get("source")=="launch_scalar_binding" else node["value"]
    if op == "pid":
        return pid[node["axis"]]
    if op == "arg" and node.get("arg_type") == "pointer":
        return node["index"], 0
    args = node.get("args", ())
    if op == "select":
        return evaluate(args[1 if evaluate(args[0], pid, values, scalars) else 2], pid, values, scalars)
    operands = [evaluate(child, pid, values, scalars) for child in args]
    if op == "addptr":
        (index, offset), delta = operands
        return index, offset + delta
    if op == "load":
        index, offset = operands[0]
        if offset < 0:
            raise ValueError("negative offset")
        result = values[index][offset]
    elif op == "trip_count":
        lo, hi, step = operands
        if step <= 0:
            raise ValueError("nonpositive step")
        count=max(0, (hi-lo+step-1)//step)
        if count > 1 << 20:
            raise ValueError("outside native evaluator domain")
        return count
    elif op == "cmpi":
        a,b=operands
        pred=node["predicate"]
        if pred.startswith("u"):
            width=args[0]["bits"]
            a,b=a % (1<<width),b % (1<<width)
        return int({"eq":a==b,"ne":a!=b,"slt":a<b,"ult":a<b,"sle":a<=b,"ule":a<=b,
                    "sgt":a>b,"ugt":a>b,"sge":a>=b,"uge":a>=b}[pred])
    else:
        if len(operands) != 2:
            raise ValueError(op)
        a, b = operands
        if op == "arith.addi":
            result = a+b
        elif op == "arith.subi":
            result = a-b
        elif op == "arith.muli":
            result = a*b
        elif op == "arith.divsi" and b:
            result = (abs(a)//abs(b)) * (-1 if (a<0)!=(b<0) else 1)
        elif op == "arith.remsi" and b:
            result=a-((abs(a)//abs(b))*(-1 if (a<0)!=(b<0) else 1))*b
        elif op == "arith.ceildivsi" and b:
            result = -((-a)//b)
        elif op == "arith.minsi":
            result = min(a,b)
        elif op == "arith.maxsi":
            result = max(a,b)
        else:
            raise ValueError(op)
    bits=node["bits"]
    if not -(1 << (bits-1)) <= result < (1 << (bits-1)):
        raise ValueError("outside signed range")
    return result


def bucket(trips, slots):
    waves = math.ceil(len(trips)/slots)
    load = max(sum(trips[i::slots]) for i in range(slots))
    rounded = (load+waves-1)//waves
    return min(1024, 1 << (rounded-1).bit_length()) if rounded else 0


def nodes(expr):
    yield expr
    for child in expr.get("args", ()):
        yield from nodes(child)


def plan_token(report):
    route = report["effective_decision_kind"]
    factor = report["effective_runtime_factor"]
    plan = report["stage_model"]["routes"].get(route, {})
    stages = [s["implementation"] for s in plan.get("stages", ())]
    return hashlib.sha256(json.dumps([route, factor, stages], sort_keys=True).encode()).hexdigest()


def select(owner, backend, base, src, opt, arguments, grid, allow_read):
    # Per-JITFunction state has the lifetime of its compiled specializations.
    state = owner.__dict__.setdefault("_ascend_workload_plans", {})
    if base not in state:
        try:
            text = neutral(src, backend, opt)
            baseline = analyze(text, backend.target, replace(opt, auto_simt_readonly_integer_workload=()))
        except (RuntimeError, ValueError, NotImplementedError):
            return "", replace(opt, auto_simt_readonly_integer_workload=()), None
        loops=[l for l in baseline.get("loop_workload_expressions", ()) if l.get("requires_readonly_snapshot") or l["workload_count_kind"]=="exact_launch_bound"]
        slots=tuple(sorted({r["runtime_scheduling_slot_count"] for r in baseline.get("stage_model", {}).get("routes", {}).values()
                            if r.get("legal") and r["runtime_scheduling_slot_count"]>0}))
        read_indices=set()
        for loop in loops:
            needed={n["index"] for read in loop["memory_reads"] for n in nodes(read["address"]) if n.get("arg_type")=="pointer"}
            if needed <= set(loop["readonly_arguments"]):
                read_indices.update(needed)
        state[base]=(text, loops, slots, sorted(read_indices), {})
    text, loops, slots, read_indices, decisions = state[base]
    facts = opt.auto_simt_readonly_integer_workload
    if not loops:
        return "", replace(opt, auto_simt_readonly_integer_workload=()) if facts else opt, None
    if not facts and allow_read and read_indices and max(read_indices)<len(arguments):
        try:
            pairs=snapshot(read_indices, arguments)
        except (ValueError, RuntimeError, IndexError, TypeError):
            pairs=()
        if pairs:
            facts=(grid, pairs)
    if not facts and any(l["requires_readonly_snapshot"] for l in loops):
        return "", opt, None
    dims,pairs=facts or (grid, ())
    if dims!=grid:
        raise ValueError("readonly workload grid differs from launch grid")
    values=dict(pairs)
    scalars=dict(opt.auto_simt_runtime_scalar_values)
    try:
        bucket_key=tuple(tuple(bucket(counts,s) for s in slots) for counts in
                         ([evaluate(l["effective_trip_count"], (x,y,z), values, scalars)
                           for z in range(grid[2]) for y in range(grid[1]) for x in range(grid[0])]
                          for l in loops))
    except (KeyError,IndexError,TypeError,ValueError):
        bucket_key=None
    if bucket_key is not None:
        used = {n["argument_index"] for l in loops for n in nodes(l["effective_trip_count"])
                if n.get("source") == "launch_scalar_binding"}
        bucket_key = bucket_key, tuple((i,v) for i,v in scalars.items() if i not in used)
    decision=decisions.get(bucket_key) if bucket_key is not None else None
    if decision is None:
        chosen=replace(opt, auto_simt_readonly_integer_workload=facts)
        report=analyze(text, backend.target, chosen)
        token=plan_token(report)
        decision=token, chosen, report if report["effective_decision_kind"]=="all_simt_only" else None
        if bucket_key is not None:
            decisions[bucket_key]=decision
    token, chosen, feedback_input=decision
    return token, replace(chosen, auto_simt_workload_plan_identity=token), feedback_input

def refine_for_allocator(artifact, report, opt):
    """Recheck the ranking when two workloads share a pre-allocation SIMT plan."""
    resources = getattr(artifact.metadata, "backend_superblock_factor_resources", {})
    if not resources or not report:
        return None
    from . import compiler as c
    chosen, feedback, _ = c._select_backend_resource_aware_factor(
        report, {int(k):v for k,v in resources.items()}, report["effective_runtime_factor"],
        num_warps=opt.num_warps, private_load_group_cycles=c._private_stack_dependent_load_group_cycles(opt.arch))
    if not feedback:
        return None
    previous = getattr(artifact.metadata, "backend_resource_feedback", {})
    if not isinstance(previous, dict):
        return None
    route = feedback.get("post_backend_selected_candidate", "all_simt_only")
    prior_route = previous.get("post_backend_selected_candidate", "all_simt_only")
    prior_factor = previous.get("selected_factor", getattr(artifact.metadata, "auto_simt_superblock_factor", 1))
    if route == prior_route and (route != "all_simt_only" or chosen == prior_factor):
        return None
    token = hashlib.sha256(repr((opt.auto_simt_workload_plan_identity,route,chosen)).encode()).hexdigest()
    return replace(opt, auto_simt_workload_plan_identity=token)
