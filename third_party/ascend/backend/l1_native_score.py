"""Prepare one host evaluator shared by Python and the exported C dispatcher."""
import ctypes
import functools
import hashlib
import json
from pathlib import Path
import tempfile

from .l1_scoring import validate_candidate_score, _decode_geometry


class NativeResult(ctypes.Structure):
    _fields_ = [('variant', ctypes.c_int), ('reason', ctypes.c_char_p), ('score', ctypes.c_double)]


SELECT = ctypes.CFUNCTYPE(NativeResult, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
                          ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t)


def identity(candidate):
    header = Path(__file__).with_name('l1_score_runtime.h').read_text()
    return hashlib.sha256(
        (json.dumps(candidate, sort_keys=True) + header + Path(__file__).read_text()).encode()).hexdigest()


def _source(candidate, key):
    validate_candidate_score(candidate)
    geometry = _decode_geometry(candidate) or {}
    contract = geometry.get('contract', {})
    guard = contract.get('guard', {})
    tile = guard.get('tile', {'rows': 1, 'cols': 1, 'element_bits': 8})
    roles = guard.get('roles', {})
    nodes, ids = [], {}

    def integer(v):
        return 'INT64_MIN' if v == -(1 << 63) else str(v) + 'LL'

    def encode(e):
        if id(e) in ids:
            return ids[id(e)]
        op, width = e[:2]
        if op in ('const', 'arg', 'grid', 'pid'):
            node = '{%s,%d,%s}' % (op.upper(), width, integer(e[2]))
        else:
            children = [encode(child) for child in e[2:]]
            node = '{%s,%d,0,%d,%d}' % (op.upper(), width, children[0], children[-1])
        result = len(nodes)
        nodes.append(node)
        ids[id(e)] = result
        return result

    inputs = [
        '{%d,%d,%d,%d,%d}' %
        (encode(i['rows']), encode(i['cols']), i['row_limit'], i['col_limit'], i['element_bits'] // 8)
        for i in geometry.get('inputs', [])
    ]
    fixed = geometry.get('fixed_work_domain', {})

    def role(name):
        r = roles.get(name, {'const': fixed.get(name, 0)})
        if name == 'logical_programs' and geometry.get('kind') == 'fixed_programs':
            r = {'const': contract['launch']['logical_programs']}
        if 'const' in r: return '{0,%s}' % integer(r['const'])
        if 'grid' in r: return '{2,%d}' % 'xyz'.index(r['grid'])
        return '{1,%d}' % r['arg']

    work = candidate.get('work')
    numerator, denominator = work.as_integer_ratio() if work is not None else (0, 1)
    kind = {'program_tiles': 0, 'flat_tiles': 1, 'tiles_2d': 2, 'persistent_tiles': 3, 'fixed_programs':
            4}.get(geometry.get('kind'), -1)
    return Path(__file__).with_name('l1_score_runtime.h').read_text() + '''
using namespace l1score;
static const Candidate candidate = {%d,%s,%s,"%d","%d",%d,%d,%d,%d,%s,%s,%s,%d,%s,%s,%s,%s,{%s},{%s}};
extern "C" const char *l1_score_identity_v1() { return "%s"; }
extern "C" Result l1_score_v1(const int64_t *grid,const int64_t *values,const uint8_t *known,size_t count) {
  try { return select(candidate,grid,values,known,count); }
  catch (...) { return {-1,"native_score_evaluation_failure",0}; }
}
''' % (kind, str(contract.get('launch', {}).get('allow_odd_grid', False)).lower(),
       str(work is not None and candidate['geometry_reason'] in
           ('launch_partition', 'program_extent_expressions')).lower(), numerator, denominator, tile['rows'],
       tile['cols'], len(roles.get('inputs', [])), tile['element_bits'] // 8, role('rows'), role('cols'), role('size'),
       contract.get('launch', {}).get('resident_stride', 1), role('logical_programs'), role('persistent_steps'),
       role('row_tasks'), role('stride'), ','.join(nodes), ','.join(inputs), key)


class PreparedScore:

    def __init__(self, candidate):
        from triton.runtime.cache import get_cache_manager
        from triton.runtime.build import _build, platform_key
        self.identity = identity(candidate)
        source = _source(candidate, self.identity)
        cache = get_cache_manager(hashlib.sha256((source + platform_key()).encode()).hexdigest())
        self.path = cache.get_file('l1_score.so')
        if self.path is None:
            with tempfile.TemporaryDirectory() as directory:
                src = Path(directory) / 'l1_score.cpp'
                src.write_text(source)
                binary = _build('l1_score', str(src), directory, [], [], ['stdc++'], ['-std=c++17'])
                self.path = cache.put(Path(binary).read_bytes(), 'l1_score.so')
        self.library = ctypes.CDLL(self.path)
        self.function = SELECT(('l1_score_v1', self.library))
        self.library.l1_score_identity_v1.restype = ctypes.c_char_p
        if self.library.l1_score_identity_v1().decode() != self.identity:
            raise RuntimeError('inconsistent cached L1 staging scoring helper')

    def select(self, arguments, grid):
        grid = list(grid or [])
        if not 1 <= len(grid) <= 3 or any(type(x) is not int or not 0 < x <= (1 << 31) - 1 for x in grid):
            return dict(variant='l1', reason='invalid_logical_grid', score=None)
        grid += [1] * (3 - len(grid))
        size = max(arguments, default=-1) + 1
        values, known = (ctypes.c_int64 * size)(), (ctypes.c_uint8 * size)()
        for index, value in arguments.items():
            if type(value) is int and -(1 << 63) <= value < (1 << 63):
                values[index], known[index] = value, 1
        result = self.function((ctypes.c_int64 * 3)(*grid), values, known, size)
        if result.variant < 0:
            raise RuntimeError(result.reason.decode())
        score = result.score if result.score == result.score else None
        return dict(variant='ordinary' if result.variant == 0 else 'l1', reason=result.reason.decode(), score=score)


@functools.lru_cache(maxsize=None)
def _prepare(serialized):
    return PreparedScore(json.loads(serialized))


def prepare(candidate):
    return _prepare(json.dumps(candidate, sort_keys=True))
