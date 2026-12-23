"""Advisory reduction/transfer scores; never selects or rejects an executable.

Compiler expressions retain their original integer width. Exact aggregation uses
piecewise affine segments, not a loop over logical programs. Unsupported domains
remain UNKNOWN. Programmed DMA bytes are not measured DDR/cache traffic or cycles.
"""
import math
from dataclasses import dataclass

I64_MAX = (1 << 63) - 1


class UnknownScore(ValueError):
    pass


def _require(ok, reason):
    if not ok:
        raise RuntimeError('invalid candidate L1 score: ' + reason)


def _number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x) and x >= 0
    except OverflowError:
        return False


def _validate_expr(e, seen=None):
    seen = set() if seen is None else seen
    if id(e) in seen:
        return
    seen.add(id(e))
    _require(isinstance(e, list) and len(e) >= 3, 'extent expression')
    op, bits = e[:2]
    _require(type(bits) is int and 2 <= bits <= 64, 'integer width')
    if op in ('const', 'arg', 'grid', 'pid'):
        _require(len(e) == 3 and type(e[2]) is int, 'integer source')
        if op == 'arg':
            _require(e[2] >= 2, 'public argument')
        if op in ('grid', 'pid'):
            _require(0 <= e[2] < 3, 'axis')
    else:
        _require(op in ('cast', 'add', 'sub', 'mul', 'min', 'max') and
                 len(e) == (3 if op == 'cast' else 4), 'integer operation')
        for child in e[2:]:
            _validate_expr(child, seen)


def validate_candidate_score(c):
    required = {'version', 'mode', 'threshold', 'work_reason', 'allocated_bytes',
                'geometry_reason', 'geometry', 'bf16_policy'}
    _require(isinstance(c, dict) and required <= c.keys() and
             set(c) <= required | {'work', 'reduction_score', 'conditional_bf16_work', 'conditional_bf16_reason', 'static_gm_l1_bytes_per_tile', 'static_transfer_score'}, 'fields')
    _require(c['version'] in (1, 2) and type(c['version']) is int and
             c['mode'] == 'advisory' and c['threshold'] == 40, 'version/policy')
    _require(c['bf16_policy'] == 'explicit_lowering_only', 'BF16 policy')
    _require(all(isinstance(c[k], str) for k in ('work_reason', 'geometry_reason')),
             'reasons')
    _require(_number(c['allocated_bytes']), 'allocation bytes')
    _require(('work' in c) == ('reduction_score' in c), 'work/score presence')
    if 'work' in c:
        _require(_number(c['work']) and _number(c['reduction_score']) and
                 c['allocated_bytes'] > 0, 'work')
        _require(math.isclose(c['reduction_score'], c['work'] * 1024 / c['allocated_bytes'],
                             rel_tol=1e-12, abs_tol=1e-12), 'work normalization')
    _require(('conditional_bf16_work' in c) == ('conditional_bf16_reason' in c), 'conditional BF16 fields')
    if 'conditional_bf16_work' in c:
        _require('work' not in c and _number(c['conditional_bf16_work']) and
                 c['conditional_bf16_reason'] == 'requires_verified_fp32_promotion_lowering', 'conditional BF16 evidence')
    if 'static_gm_l1_bytes_per_tile' in c:
        _require(type(c['static_gm_l1_bytes_per_tile']) is int and
                 0 < c['static_gm_l1_bytes_per_tile'] <= I64_MAX, 'static transfer bytes')
    if 'static_transfer_score' in c:
        _require('work' in c and 'static_gm_l1_bytes_per_tile' in c and
                 _number(c['static_transfer_score']) and
                 math.isclose(c['static_transfer_score'], c['work'] * 1024 /
                              c['static_gm_l1_bytes_per_tile'], rel_tol=1e-12, abs_tol=1e-12),
                 'static transfer score')
    g = c['geometry']
    _require(isinstance(g, dict), 'geometry')
    if not g:
        _require('static_gm_l1_bytes_per_tile' not in c and 'static_transfer_score' not in c, 'static geometry missing')
        _require(c['geometry_reason'] not in ('launch_partition', 'program_extent_expressions'),
                 'missing proved geometry')
        return
    _require({'kind', 'contract'} <= g.keys() and
             set(g) <= {'kind', 'contract', 'inputs', 'nodes', 'fixed_work_domain'}, 'geometry fields')
    # Reuse the established launch-contract validator at the decode boundary.
    from .l1_launch_contract import POINTER_BITS, validate_runtime_contract
    validate_runtime_contract(g['contract'])
    _require(g['kind'] == g['contract']['guard']['kind'], 'geometry kind')
    if 'fixed_work_domain' in g:
        domain = g['fixed_work_domain']
        _require(g['kind'] == 'fixed_programs' and isinstance(domain, dict) and
                 set(domain) == {'persistent_steps', 'row_tasks', 'stride'} and
                 all(type(v) is int and 0 < v <= (1 << 31) - 1 for v in domain.values()) and
                 domain['stride'] % g['contract']['guard']['tile']['cols'] == 0,
                 'fixed work domain')
    if c['geometry_reason'] == 'launch_partition':
        _require(g['kind'] in ('flat_tiles', 'tiles_2d'), 'partition kind')
    if c['geometry_reason'] == 'program_extent_expressions':
        _require(g['kind'] == 'program_tiles' and 'inputs' in g, 'program geometry')
    g = _decode_geometry(c)
    if 'inputs' in g:
        _require(isinstance(g['inputs'], list), 'inputs')
        for inp in g['inputs']:
            _require(isinstance(inp, dict) and set(inp) == {
                'rows', 'cols', 'row_limit', 'col_limit', 'element_bits'}, 'input fields')
            for key in ('row_limit', 'col_limit'):
                _require(type(inp[key]) is int and 0 < inp[key] <= I64_MAX, 'tile bound')
            _require(type(inp['element_bits']) is int and
                     inp['element_bits'] in (8, 16, 32, 64), 'element width')
            _validate_expr(inp['rows'])
            _validate_expr(inp['cols'])
        if c['geometry_reason'] == 'program_extent_expressions':
            _require(len(g['inputs']) == len(g['contract']['guard']['roles']['inputs']) > 0,
                     'input census')
            for inp, role in zip(g['inputs'], g['contract']['guard']['roles']['inputs']):
                _require(inp['element_bits'] == POINTER_BITS[role['type']], 'input element width')

    if 'static_gm_l1_bytes_per_tile' in c or 'static_transfer_score' in c:
        _require(c['geometry_reason'] == 'program_extent_expressions' and
                 g['kind'] == 'program_tiles' and bool(g.get('inputs')), 'static geometry')
        total = 0
        for inp in g['inputs']:
            for dim, limit in (('rows', 'row_limit'), ('cols', 'col_limit')):
                e = inp[dim]
                _require(e[0] == 'const' and 0 < e[2] <= inp[limit] and
                         e[2] < 1 << (e[1] - 1), 'static extent')
            total += inp['rows'][2] * ((inp['cols'][2] * (inp['element_bits'] // 8) + 31) // 32 * 32)
        _require(total <= I64_MAX and total == c['static_gm_l1_bytes_per_tile'], 'static geometry byte total')


def static_one_tile(candidate):
    """Prove depth without assuming a launch grid or inventing argument ranges."""
    g = candidate.get('geometry', {})
    if g.get('kind') == 'fixed_programs' and 'fixed_work_domain' in g:
        d = g['fixed_work_domain']; n = g['contract']['launch']['logical_programs']
        maximum = min(d['persistent_steps'], ((d['row_tasks'] + n - 1) // n) *
                      (d['stride'] // g['contract']['guard']['tile']['cols']))
        return maximum <= 1
    return False


def _decode_geometry(c):
    """Rebuild shared references once, never expand the serialized DAG to a tree."""
    g = c['geometry']
    if 'inputs' not in g or c['version'] == 1:
        _require('nodes' not in g, 'unexpected node table')
        return g
    nodes = g.get('nodes')
    _require(isinstance(nodes, list), 'extent node table')
    decoded = []
    leaves = ('const', 'arg', 'grid', 'pid')
    for node in nodes:
        _require(isinstance(node, list) and len(node) >= 3, 'extent node')
        op = node[0]
        if op in leaves:
            value = node
        else:
            _require(op in ('cast', 'add', 'sub', 'mul', 'min', 'max') and
                     len(node) == (3 if op == 'cast' else 4), 'extent node operation')
            _require(all(type(i) is int and 0 <= i < len(decoded) for i in node[2:]),
                     'extent operand must precede user')
            value = node[:2] + [decoded[i] for i in node[2:]]
        # Children were already validated; check this node without revisiting them.
        _validate_expr(value, {id(x) for x in value[2:] if isinstance(x, list)})
        decoded.append(value)
    inputs = []
    for inp in g['inputs']:
        _require(isinstance(inp, dict) and all(type(inp.get(k)) is int and
                 0 <= inp[k] < len(decoded) for k in ('rows', 'cols')), 'extent root')
        inputs.append(dict(inp, rows=decoded[inp['rows']], cols=decoded[inp['cols']]))
    return dict(g, inputs=inputs)


@dataclass
class _Extent:
    axis: object
    # Half-open integer ranges; each value is a * program_id + b.
    pieces: list


def _runtime_expression(e, memo=None):
    memo = {} if memo is None else memo
    if id(e) not in memo:
        memo[id(e)] = e[0] in ('arg', 'grid', 'pid') or any(
            _runtime_expression(child, memo) for child in e[2:] if isinstance(child, list))
    return memo[id(e)]


def _constant(value):
    return _Extent(None, [(0, 1, 0, value)])


def _ranges(value, length):
    return value.pieces if value.axis is not None else [(0, length, 0, value.pieces[0][3])]


def _bounds(e):
    values = [a * i + b for lo, hi, a, b in e.pieces for i in (lo, hi - 1)]
    return min(values), max(values)


def _checked(e, bits):
    lo, hi = _bounds(e)
    if lo < -(1 << (bits - 1)) or hi >= 1 << (bits - 1):
        raise UnknownScore('extent_integer_overflow')
    return e


def _merge(left, right, op, grid):
    axes = {e.axis for e in (left, right) if e.axis is not None}
    if len(axes) > 1:
        raise UnknownScore('nonseparable_extent_axes')
    axis = next(iter(axes), None)
    length = 1 if axis is None else grid[axis]
    result = []
    for l0, l1, a, b in _ranges(left, length):
        for r0, r1, c, d in _ranges(right, length):
            lo, hi = max(l0, r0), min(l1, r1)
            if lo >= hi:
                continue
            if op == 'add':
                result.append((lo, hi, a + c, b + d))
            elif op == 'sub':
                result.append((lo, hi, a - c, b - d))
            elif op == 'mul':
                if a and c:
                    raise UnknownScore('nonlinear_extent_product')
                result.append((lo, hi, a * d + c * b, b * d))
            else:
                # The ordering can change only at the affine intersection.
                cuts = [lo, hi]
                if a != c:
                    crossing = (d - b) // (a - c)
                    cuts += [x for x in (crossing, crossing + 1) if lo < x < hi]
                cuts = sorted(set(cuts))
                for start, end in zip(cuts, cuts[1:]):
                    choose_left = (a * start + b <= c * start + d)
                    if op == 'max':
                        choose_left = not choose_left
                    x, y = (a, b) if choose_left else (c, d)
                    result.append((start, end, x, y))
    return _Extent(axis, result)


def _expression(e, args, grid, memo=None):
    memo = {} if memo is None else memo
    if id(e) in memo:
        return memo[id(e)]
    op, bits = e[:2]
    if op == 'const':
        value = _constant(e[2])
    elif op == 'arg':
        if e[2] not in args or type(args[e[2]]) is not int:
            raise UnknownScore('missing_integer_launch_argument')
        value = _constant(args[e[2]])
    elif op == 'grid':
        value = _constant(grid[e[2]])
    elif op == 'pid':
        value = _Extent(e[2], [(0, grid[e[2]], 1, 0)])
    elif op == 'cast':
        value = _expression(e[2], args, grid, memo)
    else:
        value = _merge(_expression(e[2], args, grid, memo), _expression(e[3], args, grid, memo), op, grid)
    memo[id(e)] = _checked(value, bits)
    return memo[id(e)]


def _floor_sum(n, m, a, b):
    """sum(floor((a*i+b)/m), i=0..n-1), Euclidean O(log m)."""
    answer = 0
    while True:
        qa, a = divmod(a, m)
        qb, b = divmod(b, m)
        answer += qa * n * (n - 1) // 2 + qb * n
        y = a * n + b
        if y < m:
            return answer
        n, b = divmod(y, m)
        m, a = a, m


def _sum(e, element_bytes=None):
    total = 0
    for lo, hi, a, b in e.pieces:
        n = hi - lo
        if element_bytes is None:
            total += a * (lo + hi - 1) * n // 2 + b * n
        else:
            total += 32 * _floor_sum(n, 32, a * element_bytes,
                                    (a * lo + b) * element_bytes + 31)
    return total


def _input_total(inp, args, grid):
    rows, cols = (_expression(inp[k], args, grid) for k in ('rows', 'cols'))
    for e, limit in ((rows, inp['row_limit']), (cols, inp['col_limit'])):
        lo, hi = _bounds(e)
        if lo <= 0:
            raise UnknownScore('empty_program_payload_domain')
        if hi > limit:
            raise UnknownScore('extent_exceeds_allocation')
    if rows.axis is not None and rows.axis == cols.axis:
        raise UnknownScore('coupled_row_column_extent')
    axes = {v.axis for v in (rows, cols) if v.axis is not None}
    repeats = math.prod(grid[a] for a in range(3) if a not in axes)
    return _sum(rows) * _sum(cols, inp['element_bits'] // 8) * repeats


def _role(role, args, grid):
    if 'const' in role:
        value = role['const']
    elif 'grid' in role:
        value = grid['xyz'.index(role['grid'])]
    else:
        value = args.get(role['arg'])
    if type(value) is not int or value <= 0 or value > (1 << 31) - 1:
        raise UnknownScore('invalid_launch_extent')
    return value


def _ceil(n, d):
    return (n + d - 1) // d


def _partition_bytes(length, tile, element_bytes):
    full, tail = divmod(length, tile)
    return full * _ceil(tile * element_bytes, 32) * 32 + _ceil(tail * element_bytes, 32) * 32


def evaluate_candidate_score(candidate, arguments=None, logical_grid=None):
    """Evaluate advisory facts. arguments maps original ABI indices to scalars.

    No device access, kernel selection, launch rejection or timing modification.
    Missing runtime values return UNKNOWN. Malformed serialized facts raise.
    """
    validate_candidate_score(candidate)
    candidate = dict(candidate, geometry=_decode_geometry(candidate))
    result = {'version': 1, 'mode': 'advisory', 'reduction_score': candidate.get('reduction_score'),
              'transfer_score': None, 'decision': 'unknown', 'reason': candidate['geometry_reason'],
              'useful_tiles': None, 'tiles_per_aiv_max': None, 'one_tile_decision': 'unknown'}
    try:
        if candidate['geometry_reason'] not in ('launch_partition', 'program_extent_expressions'):
            return result
        args = arguments or {}
        if logical_grid is None:
            # Constant Program input extents have a constant average even before
            # launch. Using one point is valid only when no PID/grid occurs.
            g = candidate['geometry']
            if g['kind'] != 'program_tiles' or any(_runtime_expression(inp[key]) for inp in g['inputs'] for key in ('rows', 'cols')):
                raise UnknownScore('launch_dimensions_required')
            grid = [1, 1, 1]
        else:
            grid = list(logical_grid) + [1] * (3 - len(logical_grid))
            if len(grid) != 3 or any(type(x) is not int or x <= 0 or x > (1 << 31) - 1 for x in grid):
                raise UnknownScore('invalid_logical_grid')
        geometry = candidate['geometry']; contract = geometry['contract']
        kind = geometry['kind']; guard = contract['guard']; tile = guard['tile']; roles = guard['roles']
        count = len(roles['inputs']); size = tile['element_bits'] // 8
        if kind != 'program_tiles' and grid[1:] != [1, 1]:
            raise UnknownScore('non_program_grid_must_be_1d')
        if not contract['launch']['allow_odd_grid'] and grid[0] % 2:
            raise UnknownScore('paired_grid_must_be_even')
        if kind == 'program_tiles':
            tiles = math.prod(grid)
            total = sum(_input_total(inp, args, grid) for inp in geometry['inputs'])
        elif kind == 'flat_tiles':
            n = _role(roles['size'], args, grid); tiles = _ceil(n, tile['cols'])
            if math.prod(grid) != tiles:
                raise UnknownScore('flat_grid_mismatch')
            total = count * _partition_bytes(n, tile['cols'], size)
        elif kind == 'tiles_2d':
            rows = _role(roles['rows'], args, grid); cols = _role(roles['cols'], args, grid)
            tiles = _ceil(rows, tile['rows']) * _ceil(cols, tile['cols'])
            total = count * rows * _partition_bytes(cols, tile['cols'], size)
        else:
            raise UnknownScore('unsupported_payload_domain')
        if not 0 < total <= I64_MAX or not 0 < tiles <= I64_MAX:
            raise UnknownScore('transfer_total_overflow')
        result.update(programmed_gm_l1_bytes=total, useful_tiles=tiles,
                      average_gm_l1_bytes=total / tiles, reason=candidate['work_reason'])
        if 'conditional_bf16_work' in candidate:
            result['conditional_bf16_transfer_score'] = candidate['conditional_bf16_work'] * tiles * 1024 / total
            result['conditional_bf16_reason'] = candidate['conditional_bf16_reason']
        work = candidate.get('work')
        if work is not None:
            # Compare the transmitted numeric work exactly at the threshold;
            # a rounded display value must not flip an equality to 'filtered'.
            work_num, work_den = work.as_integer_ratio()
            numerator, denominator = work_num * tiles * 1024, work_den * total
            try:
                score = numerator / denominator
            except OverflowError as error:
                raise UnknownScore('score_overflow') from error
            if not math.isfinite(score):
                raise UnknownScore('score_overflow')
            below = numerator < candidate['threshold'] * denominator
            result.update(transfer_score=score, decision='filtered' if below else 'passed',
                          reason='candidate_score_below_threshold' if below else 'candidate_score_at_least_threshold')
        if logical_grid is not None:
            launch = contract['launch']
            workers = 2 * launch['resident_stride'] if 'resident_stride' in launch else grid[0]
            depth = _ceil(tiles, workers)
            # Rectangular schedules distribute row tiles; columns remain with
            # their row owner, so ceil(total/workers) would understate max depth.
            if kind == 'tiles_2d':
                depth = _ceil(_ceil(rows, tile['rows']), workers) * _ceil(cols, tile['cols'])
            result.update(tiles_per_aiv_max=depth, one_tile_decision='filtered' if depth <= 1 else 'passed')
    except UnknownScore as error:
        result.update(transfer_score=None, decision='unknown', reason=str(error))
    return result
