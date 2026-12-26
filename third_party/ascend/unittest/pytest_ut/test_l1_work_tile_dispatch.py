"""Depth policy follows actual work domains; UNKNOWN is not a rejection."""
import copy
import importlib
import pytest
from test_l1_scoring import candidate, PACKAGE

native = importlib.import_module(PACKAGE + '.l1_native_score')
dispatch = importlib.import_module(PACKAGE + '.l1_dispatch')
scoring = importlib.import_module(PACKAGE + '.l1_scoring')
pytestmark = pytest.mark.backend('cpu')
ONE = 'at_most_one_work_tile_per_aiv'


def domain(kind):
    c = candidate(work=100000)
    del c['work']
    del c['reduction_score']
    c['work_reason'] = 'unknown_operation_cost'
    g = c['geometry']
    g['kind'] = kind
    guard = g['contract']['guard']
    guard['kind'] = kind
    roles = guard['roles']
    del roles['input_strides']
    g.pop('inputs')
    c['geometry_reason'] = 'unsupported_payload_domain'
    launch = g['contract']['launch']
    launch.pop('logical_grid')
    launch['allow_odd_grid'] = False
    if kind in ('tiles_2d', 'persistent_tiles'):
        launch['distribution'] = 'half_grid'
        launch.pop('resident_stride')
    if kind == 'tiles_2d':
        roles.update(rows={'arg': 4, 'type': 'i32'}, cols={'arg': 5, 'type': 'i32'},
                     stride={'const': 4096, 'type': 'i32'})
    elif kind == 'flat_tiles':
        launch['allow_odd_grid'] = True
        guard['tile']['rows'] = 1
        roles['size'] = {'arg': 4, 'type': 'i32'}
    elif kind == 'persistent_tiles':
        guard['tile_mode'] = 'full'
        roles.update(logical_programs={'grid': 'x', 'type': 'i32'}, persistent_steps={'arg': 4, 'type': 'i32'},
                     row_tasks={'arg': 5, 'type': 'i32'}, stride={'const': 2048, 'type': 'i32'})
    elif kind == 'fixed_programs':
        launch.clear()
        launch.update(distribution='fixed', allow_odd_grid=False, logical_programs=8)
        g['fixed_work_domain'] = dict(persistent_steps=99, row_tasks=8, stride=2048)
    elif kind == 'metadata_bounded_tiles':
        roles.update(input_stride={'const': 2048, 'type': 'i32'}, stride={'const': 2048, 'type': 'i32'},
                     matrix_stride={'const': 4096, 'type': 'i32'}, offsets={'arg': 4, 'type': '*i32'})
    return c


@pytest.mark.parametrize('grid,ordinary', [([0], False), ([1], True), ([55], True), ([56], True), ([57], False),
                                           ([112], False), ([3, 19], False), ([2, 28], True)])
def test_program_resident_work_not_average(grid, ordinary):
    c = candidate(work=100000)
    del c['work']
    del c['reduction_score']
    result = native.prepare(c).select({}, grid)
    assert (result['variant'] == 'ordinary') == ordinary
    if ordinary: assert result['reason'] == ONE
    assert dispatch.needs_companion(c)


@pytest.mark.parametrize('size,grid,ordinary', [(0, 1, False), (1, 1, True), (2048, 1, True), (2049, 2, True),
                                                (56 * 2048, 56, True), (56 * 2048 + 1, 57, False), (1, 2, False)])
def test_flat_exact_depth_and_grid(size, grid, ordinary):
    result = native.prepare(domain('flat_tiles')).select({4: size}, [grid])
    assert (result['variant'] == 'ordinary') == ordinary


@pytest.mark.parametrize('rows,cols,grid,ordinary', [(0, 2048, 8, False), (1, 1, 8, True), (64, 2048, 8, True),
                                                     (65, 2048, 8, False), (8, 2049, 8, False), (64, 2049, 8, False)])
def test_rectangular_row_ownership_not_total_tile_average(rows, cols, grid, ordinary):
    # Eight row owners; two column tiles belong to the same owner, not two AIVs.
    result = native.prepare(domain('tiles_2d')).select({4: rows, 5: cols}, [grid])
    assert (result['variant'] == 'ordinary') == ordinary


@pytest.mark.parametrize('steps,rows,stride,ordinary', [(0, 8, 2048, False), (1, 16, 4096, True), (99, 8, 2048, True),
                                                        (99, 9, 2048, False), (99, 8, 4096, False)])
def test_persistent_counts_active_work_not_padded_steps(steps, rows, stride, ordinary):
    c = domain('persistent_tiles')
    c['geometry']['contract']['guard']['roles']['stride']['const'] = stride
    result = native.prepare(c).select({4: steps, 5: rows}, [8])
    assert (result['variant'] == 'ordinary') == ordinary


def test_fixed_domain_proved_from_retained_facts():
    c = domain('fixed_programs')
    scoring.validate_candidate_score(c)
    assert scoring.static_one_tile(c)
    assert native.prepare(c).select({}, [8])['reason'] == ONE
    c['geometry']['fixed_work_domain']['row_tasks'] = 9
    assert not scoring.static_one_tile(c)
    assert native.prepare(c).select({}, [8])['variant'] == 'l1'
    c['geometry']['fixed_work_domain']['stride'] = 2049
    with pytest.raises(RuntimeError, match='fixed work domain'):
        scoring.validate_candidate_score(c)


def test_metadata_and_missing_arguments_stay_unknown():
    assert not dispatch.needs_companion(domain('metadata_bounded_tiles'))
    assert native.prepare(domain('metadata_bounded_tiles')).select({}, [8])['variant'] == 'l1'
    assert native.prepare(domain('persistent_tiles')).select({}, [8])['variant'] == 'l1'
    assert native.prepare(domain('tiles_2d')).select({}, [8])['variant'] == 'l1'


def test_static_high_score_still_needs_runtime_pair():
    c = candidate(work=4096)
    c.update(static_gm_l1_bytes_per_tile=65536, static_transfer_score=64.0)
    assert dispatch.needs_companion(c)
    a = native.PreparedScore(c)
    b = native.PreparedScore(copy.deepcopy(c))
    assert a.identity == b.identity and a.path == b.path
    for grid, variant in [(56, 'ordinary'), (57, 'l1'), (1, 'ordinary')]:
        assert a.select({}, [grid]) == b.select({}, [grid])
        assert a.select({}, [grid])['variant'] == variant


def test_unknown_geometry_can_filter_depth_but_never_partial_transfer_score():
    c = candidate(work=1)
    c['geometry_reason'] = 'incomplete_selected_extents'
    # The count proof comes from the launch domain, independent of the missing
    # extent proof. Above one tile this must not price a partial selected set.
    c['geometry']['inputs'] = []
    assert dispatch.needs_companion(c)
    evaluator = native.prepare(c)
    assert evaluator.select({}, [1])['reason'] == ONE
    assert evaluator.select({}, [128])['variant'] == 'l1'


def test_program_loop_trip_domain_is_not_inferred_from_grid():
    c = candidate(work=1)
    g = c['geometry']
    g.pop('inputs')
    g['kind'] = g['contract']['guard']['kind'] = 'program_loop_tiles'
    g['contract']['launch'].update(distribution='resident_adjacent', allow_odd_grid=False, ordinary_vector_stride=56,
                                   paired_domains=False, ancestor_domain=False)
    c['geometry_reason'] = 'unsupported_payload_domain'
    assert not dispatch.needs_companion(c)
    assert native.prepare(c).select({}, [2])['variant'] == 'l1'


def test_static_filter_record_revalidates_fixed_work_domain():
    contract = importlib.import_module(PACKAGE + '.l1_launch_contract')
    c = domain('fixed_programs')
    facts = dict(version=3, model='selected_allocation_v2', threshold=40, inputs=1, compute_score=80,
                 decision='filtered', reason=ONE, candidate=c)
    contract.validate_profitability(facts)
    c['geometry']['fixed_work_domain']['row_tasks'] = 9
    with pytest.raises(RuntimeError, match='unproved static one-tile'):
        contract.validate_profitability(facts)
