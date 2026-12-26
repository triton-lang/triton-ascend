// Host-only exact profitability evaluation. Both launch APIs call this code.
// Signed 128-bit representation overflow is UNKNOWN, never a filter decision.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace l1score {
using Int = __int128;
struct Unknown {
  const char *reason;
};
inline Int add(Int a, Int b) {
  Int r;
  if (__builtin_add_overflow(a, b, &r))
    throw Unknown{"native_score_integer_overflow"};
  return r;
}
inline Int sub(Int a, Int b) {
  Int r;
  if (__builtin_sub_overflow(a, b, &r))
    throw Unknown{"native_score_integer_overflow"};
  return r;
}
inline Int mul(Int a, Int b) {
  Int r;
  if (__builtin_mul_overflow(a, b, &r))
    throw Unknown{"native_score_integer_overflow"};
  return r;
}
inline Int floorDiv(Int a, Int b) {
  if (!b || (a == -((Int(1) << 126)) * 2 && b == -1))
    throw Unknown{"native_score_integer_overflow"};
  Int q = a / b, r = a % b;
  return r && ((r < 0) != (b < 0)) ? sub(q, 1) : q;
}
inline Int decimal(const char *s) {
  Int n = 0;
  for (; *s; ++s)
    n = add(mul(n, 10), *s - '0');
  return n;
}
struct Piece {
  Int lo, hi, a, b;
};
struct Extent {
  int axis = -1;
  std::vector<Piece> pieces;
};
inline Extent constant(Int n) { return {-1, {{0, 1, 0, n}}}; }
inline std::pair<Int, Int> bounds(const Extent &e) {
  if (e.pieces.empty())
    throw Unknown{"empty_program_payload_domain"};
  Int lo = 0, hi = 0;
  bool first = true;
  for (auto p : e.pieces)
    for (Int i : {p.lo, sub(p.hi, 1)}) {
      Int v = add(mul(p.a, i), p.b);
      if (first) {
        lo = hi = v;
        first = false;
      } else {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
      }
    }
  return {lo, hi};
}
inline Extent checked(Extent e, int bits) {
  auto b = bounds(e);
  Int limit = Int(1) << (bits - 1);
  if (b.first < -limit || b.second >= limit)
    throw Unknown{"extent_integer_overflow"};
  return e;
}
inline std::vector<Piece> ranges(const Extent &e, Int length) {
  return e.axis < 0 ? std::vector<Piece>{{0, length, 0, e.pieces[0].b}}
                    : e.pieces;
}
enum Op { CONST, ARG, GRID, PID, CAST, ADD, SUB, MUL, MIN, MAX };
struct Node {
  Op op;
  int bits;
  int64_t value;
  int lhs = -1, rhs = -1;
};
inline Extent merge(const Extent &l, const Extent &r, Op op,
                    const int64_t *grid) {
  if (l.axis >= 0 && r.axis >= 0 && l.axis != r.axis)
    throw Unknown{"nonseparable_extent_axes"};
  int axis = std::max(l.axis, r.axis);
  Int length = axis < 0 ? 1 : grid[axis];
  Extent result{axis, {}};
  for (auto x : ranges(l, length))
    for (auto y : ranges(r, length)) {
      Int lo = std::max(x.lo, y.lo), hi = std::min(x.hi, y.hi);
      if (lo >= hi)
        continue;
      if (op == ADD)
        result.pieces.push_back({lo, hi, add(x.a, y.a), add(x.b, y.b)});
      else if (op == SUB)
        result.pieces.push_back({lo, hi, sub(x.a, y.a), sub(x.b, y.b)});
      else if (op == MUL) {
        if (x.a && y.a)
          throw Unknown{"nonlinear_extent_product"};
        result.pieces.push_back(
            {lo, hi, add(mul(x.a, y.b), mul(y.a, x.b)), mul(x.b, y.b)});
      } else {
        std::vector<Int> cuts{lo, hi};
        if (x.a != y.a) {
          Int cross = floorDiv(sub(y.b, x.b), sub(x.a, y.a));
          for (Int p : {cross, add(cross, 1)})
            if (lo < p && p < hi)
              cuts.push_back(p);
        }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        for (size_t i = 1; i < cuts.size(); ++i) {
          bool left = add(mul(x.a, cuts[i - 1]), x.b) <=
                      add(mul(y.a, cuts[i - 1]), y.b);
          if (op == MAX)
            left = !left;
          auto p = left ? x : y;
          result.pieces.push_back({cuts[i - 1], cuts[i], p.a, p.b});
        }
      }
    }
  return result;
}
inline Int floorSum(Int n, Int m, Int a, Int b) {
  Int answer = 0;
  for (;;) {
    Int qa = floorDiv(a, m), qb = floorDiv(b, m);
    a = sub(a, mul(qa, m));
    b = sub(b, mul(qb, m));
    answer =
        add(answer, add(floorDiv(mul(mul(qa, n), sub(n, 1)), 2), mul(qb, n)));
    Int y = add(mul(a, n), b);
    if (y < m)
      return answer;
    n = y / m;
    b = y % m;
    std::swap(m, a);
  }
}
inline Int sum(const Extent &e, int bytes = 0) {
  Int total = 0;
  for (auto p : e.pieces) {
    Int n = sub(p.hi, p.lo), v;
    if (!bytes)
      v = add(floorDiv(mul(mul(p.a, sub(add(p.lo, p.hi), 1)), n), 2),
              mul(p.b, n));
    else
      v = mul(32, floorSum(n, 32, mul(p.a, bytes),
                           add(mul(add(mul(p.a, p.lo), p.b), bytes), 31)));
    total = add(total, v);
  }
  return total;
}
struct Role {
  int kind;
  int64_t value;
}; // 0 constant, 1 public ABI argument, 2 grid
struct Input {
  int rows, cols;
  int64_t rowLimit, colLimit;
  int bytes;
};
struct Candidate {
  int kind; // 0 Program, 1 Flat, 2 rectangular, 3 Persistent, 4 fixed, -1
            // unknown
  bool allowOdd, knownWork;
  const char *workNumerator, *workDenominator;
  int64_t tileRows, tileCols, inputCount, bytes;
  Role rows, cols, size;
  int64_t residentStride;
  Role programs, steps, rowTasks, stride;
  std::vector<Node> nodes;
  std::vector<Input> inputs;
};
struct Result {
  int variant;
  const char *reason;
  double score;
}; // 0 ordinary, 1 L1
inline Int scalar(int64_t index, const int64_t *values, const uint8_t *known,
                  size_t count) {
  if (index < 0 || size_t(index) >= count || !known[index])
    throw Unknown{"missing_integer_launch_argument"};
  return values[index];
}
inline Int role(Role r, const int64_t *values, const uint8_t *known,
                size_t count, const int64_t *grid) {
  Int v = r.kind == 0   ? r.value
          : r.kind == 2 ? grid[r.value]
                        : scalar(r.value, values, known, count);
  if (v <= 0 || v > INT32_MAX)
    throw Unknown{"invalid_launch_extent"};
  return v;
}
inline Int ceil(Int n, Int d) { return floorDiv(add(n, sub(d, 1)), d); }
inline Int partition(Int n, Int tile, Int bytes) {
  return add(mul(mul(n / tile, ceil(mul(tile, bytes), 32)), 32),
             mul(ceil(mul(n % tile, bytes), 32), 32));
}
// Maximum actual work tiles owned by one AIV, not padded resident rounds.
// Program is a sound upper bound: an empty logical program can only reduce it.
// Metadata-dependent domains deliberately have no host-side estimate.
inline Int maximumWorkTiles(const Candidate &c, const int64_t *grid,
                            const int64_t *values, const uint8_t *known,
                            size_t count) {
  auto get = [&](Role r) { return role(r, values, known, count, grid); };
  if (c.kind == 0)
    return ceil(mul(mul(grid[0], grid[1]), grid[2]), mul(2, c.residentStride));
  if (c.kind == 1) {
    Int tiles = ceil(get(c.size), c.tileCols);
    if (tiles != grid[0])
      throw Unknown{"flat_grid_mismatch"};
    return ceil(tiles, mul(2, c.residentStride));
  }
  if (c.kind == 2)
    return mul(ceil(ceil(get(c.rows), c.tileRows), grid[0]),
               ceil(get(c.cols), c.tileCols));
  if (c.kind == 3 || c.kind == 4) {
    Int n = get(c.programs), stride = get(c.stride);
    if (n != grid[0] || stride % c.tileCols)
      throw Unknown{"persistent_domain_mismatch"};
    return std::min(get(c.steps),
                    mul(ceil(get(c.rowTasks), n), stride / c.tileCols));
  }
  throw Unknown{"unknown_work_tile_domain"};
}
inline Result select(const Candidate &c, const int64_t *grid,
                     const int64_t *values, const uint8_t *known,
                     size_t count) {
  try {
    for (int i = 0; i < 3; ++i)
      if (grid[i] <= 0 || grid[i] > INT32_MAX)
        throw Unknown{"invalid_logical_grid"};
    if (!c.allowOdd && grid[0] % 2)
      throw Unknown{"paired_grid_must_be_even"};
    if (c.kind != 0 && (grid[1] != 1 || grid[2] != 1))
      throw Unknown{"non_program_grid_must_be_1d"};
    // Failure to establish depth is not rejection and does not preclude the
    // independent score decision. Safety is checked by the launcher first.
    try {
      if (maximumWorkTiles(c, grid, values, known, count) <= 1)
        return {0, "at_most_one_work_tile_per_aiv",
                std::numeric_limits<double>::quiet_NaN()};
    } catch (Unknown) {
    }
    if (!c.knownWork || c.kind < 0 || c.kind > 2)
      throw Unknown{"unknown_strict_score"};
    Int tiles = mul(mul(grid[0], grid[1]), grid[2]), total = 0;
    if (c.kind == 0) {
      std::vector<Extent> evaluated;
      for (auto n : c.nodes) {
        Extent e;
        switch (n.op) {
        case CONST:
          e = constant(n.value);
          break;
        case ARG:
          e = constant(scalar(n.value, values, known, count));
          break;
        case GRID:
          e = constant(grid[n.value]);
          break;
        case PID:
          e = {int(n.value), {{0, grid[n.value], 1, 0}}};
          break;
        case CAST:
          e = evaluated[n.lhs];
          break;
        default:
          e = merge(evaluated[n.lhs], evaluated[n.rhs], n.op, grid);
        }
        evaluated.push_back(checked(e, n.bits));
      }
      for (auto input : c.inputs) {
        const auto &r = evaluated[input.rows];
        const auto &col = evaluated[input.cols];
        auto rb = bounds(r), cb = bounds(col);
        if (rb.first <= 0 || cb.first <= 0)
          throw Unknown{"empty_program_payload_domain"};
        if (rb.second > input.rowLimit || cb.second > input.colLimit)
          throw Unknown{"extent_exceeds_allocation"};
        if (r.axis >= 0 && r.axis == col.axis)
          throw Unknown{"coupled_row_column_extent"};
        Int repeats = 1;
        for (int axis = 0; axis < 3; ++axis)
          if (axis != r.axis && axis != col.axis)
            repeats = mul(repeats, grid[axis]);
        total = add(total, mul(mul(sum(r), sum(col, input.bytes)), repeats));
      }
    } else if (c.kind == 1) {
      Int n = role(c.size, values, known, count, grid);
      tiles = ceil(n, c.tileCols);
      if (tiles != grid[0])
        throw Unknown{"flat_grid_mismatch"};
      total = mul(c.inputCount, partition(n, c.tileCols, c.bytes));
    } else {
      Int rows = role(c.rows, values, known, count, grid),
          cols = role(c.cols, values, known, count, grid);
      tiles = mul(ceil(rows, c.tileRows), ceil(cols, c.tileCols));
      total =
          mul(mul(c.inputCount, rows), partition(cols, c.tileCols, c.bytes));
    }
    if (total <= 0 || total > INT64_MAX || tiles <= 0 || tiles > INT64_MAX)
      throw Unknown{"transfer_total_overflow"};
    Int numerator = mul(mul(decimal(c.workNumerator), tiles), 1024),
        denominator = mul(decimal(c.workDenominator), total);
    bool filtered = numerator < mul(40, denominator);
    return {filtered ? 0 : 1,
            filtered ? "candidate_score_below_threshold"
                     : "candidate_score_at_least_threshold",
            double(numerator) / double(denominator)};
  } catch (Unknown e) {
    return {1, e.reason, std::numeric_limits<double>::quiet_NaN()};
  }
}
} // namespace l1score
