# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TTIR selection in a CPU worker; only F1 and the winner reach the backend."""
import json


class _NotApplicable(ValueError):
    """Frontend probe declined by the native rewriter."""


def _native(action, contract, **inputs):
    from triton._C.libtriton import ascend
    contract = dict(contract, argument_order=contract.get("argument_order", list(contract.get("arguments", {}))))
    return json.loads(
        ascend.select_block_candidates(json.dumps(dict(action=action, contract=contract, **inputs), allow_nan=False)))


def candidate_plan(contract, *, probe, axis=-1):
    requested = _native("plan", contract, axis=axis)["probes"]
    reports = []
    for item in requested:
        try:
            reports.append(dict(item, report=probe(item["axis"], item["factor"])))
        except _NotApplicable:
            continue
    return _native("plan", contract, axis=axis, reports=reports)


def _has_grouped_scalar_stores(report):
    if report.get("vv_lowering") != "vector_lanes_v1" or report["operations"].get("tt.store", 0) < 2:
        return False
    # jointScalarStoreEffects gives adjacent scalar fields one non-scalar write
    # domain. If the layout kept the stores separate, each lane writes a different record.
    effects = report["guard"]["accesses"]
    for layout in report["layout"]["accesses"]:
        effect = effects[layout["access_id"]]
        if effect["write"] and effect["shape"] and not layout["original_shape"] and not layout["rewritten"]:
            return True
    return False


def select(contract, scalar_arguments, arch, limit, axis, cv, lower):
    """Score the F1/F2/F4 frontends. The caller owns compilation and dispatch."""
    from triton._C.libtriton import ascend
    frontends, declines = {}, {}

    def frontend(axis, factor):
        key = axis, factor
        if key not in frontends and key not in declines:
            module, report = lower(axis, factor)
            if module is None:
                declines[key] = report
            else:
                frontends[key] = module, report
        if key in declines:
            raise _NotApplicable(declines[key]["reason"])
        return frontends[key][1]

    if cv:
        plan = candidate_plan(contract, axis=axis, probe=frontend)
    else:
        extents = contract["grid"] if axis == -1 else [contract["grid"][axis]]
        plan = dict(candidates=[dict(axis=axis, factor=f) for f in (2, 4) if max(extents) >= f],
                    reason="VV_F2_F4_AUTOMATIC_AXIS")
    cores = limit[1 if cv else 2]
    rows = []
    for spec in [dict(axis=-1, factor=1), *plan["candidates"]]:
        requested_axis, factor = spec["axis"], spec["factor"]
        try:
            report = frontend(requested_axis, factor)
        except _NotApplicable as error:
            rows.append(dict(factor=factor, axis=requested_axis, status="COMPILE_REJECTED", error=str(error)))
            continue
        module, _ = frontends[requested_axis, factor]
        selected_axis = report.get("selected_axis", -1)
        if _has_grouped_scalar_stores(report):
            rows.append(
                dict(factor=factor, axis=selected_axis, requested_axis=requested_axis, status="AUTO_POLICY_EXCLUDED",
                     reason="VV_GROUPED_SCALAR_STORES"))
            continue
        merge_kind = spec.get("merge_kind", "unmerged" if factor == 1 else "vv")
        config = dict(contract=contract, scalar_arguments=scalar_arguments, factor=factor, axis=selected_axis, cv=cv,
                      arch=arch, cores=cores, merge_kind=merge_kind,
                      preserve_grid=report.get("vv_lowering") == "sequential_iterations_v1")
        row = json.loads(ascend.score_block_ttir(module, json.dumps(config, allow_nan=False)))
        row.update(cv=cv, merge_kind=merge_kind, requested_axis=requested_axis)
        rows.append(row)
    selection = _native("rank_ttir", contract, candidates=rows, arch=arch)
    plan["declines"] = [dict(axis=a, factor=f, **reason) for (a, f), reason in declines.items()]
    selection.update(candidate_plan=plan, selected_factor=selection.pop("factor"), compile_rejections=[])
    return selection
