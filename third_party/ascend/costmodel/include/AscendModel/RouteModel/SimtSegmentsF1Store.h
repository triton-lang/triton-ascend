// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef ASCENDMODEL_ROUTEMODEL_SIMTSEGMENTSF1STORE_H
#define ASCENDMODEL_ROUTEMODEL_SIMTSEGMENTSF1STORE_H

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace mlir::ascend::simt_segments {

struct F1StoreShape {
  int64_t rows, columns, liveRows, liveColumns, pitch, bytes;
  // Active physical vector cores executing concurrently (1..56 on 950PR).
  // Defaults to 1 so single-core callers and existing tests keep exact P=1
  // predictions with zero regression.
  int64_t activeVectorCores = 1;
  // Fraction of random-access destination working set missing shared L2 and
  // hitting cold HBM, in [0.0, 1.0]. Defaults to 1.0 (cold HBM large-table
  // regime) and is only active when activeVectorCores > 1.
  double coldHbmRatio = 1.0;
};

namespace f1_store_detail {

struct Geometry {
  int r, c, h, k, pitch, bytes, warps;

  int threads() const { return 32 * warps; }
  int nominalGroups() const { return (r * c + threads() - 1) / threads(); }
  int lastGroup() const {
    return ((h - 1) * c + k + threads() - 1) / threads();
  }
  double warpScale() const { return std::log2(warps) / 6.; }
  double byteScale() const { return std::log2(bytes) / 3.; }
  double rowRatio() const { return double(h) / r; }
  double columnRatio() const { return double(k) / c; }
  bool waitsOnIndex() const { return bytes == 1 || c > threads(); }
};

struct Counts {
  int groups = 0;
  int slots = 0;
  int fragments = 0;
  int peakGroupLanes = 0;
  int peakRows = 0;
  int rowShares = 0;
  int partialSlots = 0;
  int peakPartialSlots = 0;
  int peakLiveSlotsPerWarp = 0;
  int peakLanesPerWarp = 0;
  int slotTransitions = 0;
  int rowInteriorBoundaries = 0;
};

// Row-major logical slots and issue groups under the frozen layout model.
inline Counts count(const Geometry &g) {
  constexpr int maxSlots = 8192 / 32;
  std::array<int, maxSlots> laneCounts{}, rowCounts{};
  const int nominalSlots = (g.r * g.c + 31) / 32;
  Counts result;
  for (int row = 0; row < g.h; ++row) {
    const int start = row * g.c;
    const int end = start + g.k;
    const int firstSlot = start / 32;
    const int lastSlot = (end - 1) / 32;
    result.rowInteriorBoundaries += lastSlot - firstSlot;
    for (int slot = firstSlot; slot <= lastSlot; ++slot) {
      laneCounts[slot] +=
          std::min(end, (slot + 1) * 32) - std::max(start, slot * 32);
      ++result.fragments;
    }
    for (int group = firstSlot / g.warps; group <= lastSlot / g.warps;
         ++group) {
      result.peakRows = std::max(result.peakRows, ++rowCounts[group]);
      ++result.rowShares;
    }
  }
  std::array<int, 64> livePerWarp{}, lanesPerWarp{};
  for (int group = 0; group < g.nominalGroups(); ++group) {
    int lanes = 0, partial = 0;
    for (int warp = 0; warp < g.warps; ++warp) {
      const int slot = group * g.warps + warp;
      const int live = slot < nominalSlots ? laneCounts[slot] : 0;
      lanes += live;
      livePerWarp[warp] += live > 0;
      lanesPerWarp[warp] += live;
      result.slots += live > 0;
      partial += live > 0 && live < 32;
      if (group)
        result.slotTransitions +=
            (live > 0) != (laneCounts[slot - g.warps] > 0);
    }
    result.groups += lanes > 0;
    result.peakGroupLanes = std::max(result.peakGroupLanes, lanes);
    result.partialSlots += partial;
    result.peakPartialSlots = std::max(result.peakPartialSlots, partial);
  }
  result.peakLiveSlotsPerWarp =
      *std::max_element(livePerWarp.begin(), livePerWarp.end());
  result.peakLanesPerWarp =
      *std::max_element(lanesPerWarp.begin(), lanesPerWarp.end());
  return result;
}

template <std::size_t N> struct Features {
  std::array<double, N> values{};
  std::size_t size = 0;

  void append(std::initializer_list<double> more) {
    assert(more.size() <= N - size);
    for (double item : more)
      values[size++] = item;
  }
};

inline double ramp(double x, double lo, double hi) {
  return std::clamp((x - lo) / (hi - lo), 0., 1.);
}

inline std::array<double, 3> hat(double x, double lo, double mid, double hi) {
  const double a = ramp(x, lo, mid);
  const double b = ramp(x, mid, hi);
  return {1. - a, a - b, b};
}

inline std::array<double, 3> pitchTerms(const Geometry &g) {
  if (g.c < g.threads())
    return {};
  const double x =
      std::clamp(std::log2(g.pitch * g.bytes / 8192.) / 3., -1., 1.);
  const double lowWarps = std::max(0., 1. - std::log2(g.warps) / 3.);
  const double depth = std::min(
      1., std::log2(std::max(1., double(g.r * g.c) / g.threads())) / 6.);
  return {depth * x, depth * x * lowWarps, depth * x * g.byteScale()};
}

inline std::array<double, 2> pressureTerms(const Geometry &g) {
  const int issue = g.nominalGroups();
  const int words = (g.bytes + 3) / 4;
  const int rowsPerWarp = std::max(1, g.warps / ((g.c + 31) / 32));
  const int rowFragments = (g.r + rowsPerWarp - 1) / rowsPerWarp;
  const double budget = std::min(120., 1024. / g.warps);
  const double pressure =
      (8 + issue * words + std::min(issue, rowFragments)) / budget / 0.6125;
  return {std::log1p(std::max(0., pressure - 1.)), double(pressure >= 1.)};
}

// Primary features describe the nominal tile. Tail features describe each
// prefix independently, followed by their joint interaction.
inline void appendPrimary(Features<157> &out, const Geometry &g,
                          const Counts &full) {
  const double w = g.warpScale();
  const double volume = std::log1p(g.r * g.c * g.bytes / 32.);
  const double depth = std::log1p(full.groups);
  const double row = std::log1p(full.peakRows);
  const double wait = g.waitsOnIndex();
  const double rowSpan = std::log1p(double(g.r) / g.warps);
  out.append(
      {1.,
       w,
       w * w,
       volume,
       depth,
       std::log1p(g.r),
       std::log1p(double(full.fragments) / full.slots),
       std::log1p(g.c / 32.),
       std::log1p(double(g.pitch) / g.c),
       double(full.groups == 1),
       w * depth,
       std::log1p(full.peakGroupLanes * g.bytes / 32.),
       row,
       row * w,
       row * (w - .5) * (w - .5),
       std::log1p(double(full.rowShares) / full.groups),
       std::log1p(32. / g.c) * row,
       std::log1p(g.r * g.c * g.bytes / (256. * g.warps)) * volume,
       wait,
       wait * w,
       wait * volume,
       wait * row,
       rowSpan,
       rowSpan * double(g.c < g.threads()),
       std::log((g.c + g.threads() - 1) / g.threads()) * w,
       std::log1p(double(std::max(0, g.threads() - g.r * g.c)) / (g.r * g.c))});
  const auto [pressure, crossed] = pressureTerms(g);
  const double p = std::log2(g.pitch / 8192.) / 5.;
  out.append({pressure, crossed, pressure * wait,
              std::min(1., std::log2(full.peakRows) / 5.) * p});

  const double u = std::log2(double(g.c) / g.threads());
  const double v = std::log2(double(g.r * g.c) / g.threads());
  const auto colHat = hat(u, -4., -1., 1.);
  const auto depthHat = hat(v, -1., 1., 4.);
  for (int i = 0; i < 8; ++i)
    out.append({colHat[i / 3] * depthHat[i % 3]});
  const double packed = 1. - ramp(u, -4., 0.);
  const double streamed = ramp(u, -1., 2.);
  const double serial = ramp(v, 0., 4.);
  const auto pitch = pitchTerms(g);
  out.append({packed * w, streamed * (1. - w) * g.byteScale(), packed * w * p,
              packed * serial * p, pitch[0], pitch[1], pitch[2]});
}

inline void appendTail(Features<157> &out, const Geometry &g,
                       const Counts &live, const Counts &full) {
  const double s = g.warpScale();
  const double dr = std::log(double(g.r) / g.h);
  const double dc = std::log(double(g.c) / g.k);
  const double dg = std::log(double(full.groups) / live.groups);
  const double df = std::log(double(full.fragments) / live.fragments);
  const double db = std::log(double(full.peakGroupLanes) / live.peakGroupLanes);
  const double row = 1. - g.rowRatio(), col = 1. - g.columnRatio();
  const double wait = g.waitsOnIndex();
  out.append({dr,
              dc,
              dg,
              df,
              db,
              (1. - s) * dr,
              (1. - s) * dc,
              double(full.groups == 1) * dr,
              double(full.groups == 1) * dc,
              dr * std::log1p(g.c / 32.),
              std::min(dr, dc),
              std::log(double(full.peakRows) / live.peakRows),
              std::log(double(full.rowShares) / live.rowShares),
              dc * std::log1p(full.peakRows),
              dr * std::log1p(full.peakGroupLanes * g.bytes / 32.),
              wait * dr,
              wait * dc,
              wait * dg,
              wait * df,
              row,
              row * wait,
              row * std::log1p(g.r),
              row * dr});
  const int alignment = std::max(1, std::min(32, g.c / 2));
  const double unaligned = g.k != g.c && g.k % alignment != 0;
  const double split = g.k % g.threads() != 0 && g.c > g.threads();
  const double padding =
      g.k == g.c ? 0. : double((alignment - g.k % alignment) % alignment) / g.k;
  const auto [pressure, crossed] = pressureTerms(g);
  out.append({unaligned, unaligned * split, padding,
              unaligned * std::log1p(live.groups), pressure * dr, pressure * dc,
              crossed * row * col});

  const double u = std::log2(double(g.c) / g.threads());
  const double v = std::log2(double(g.r * g.c) / g.threads());
  const double packed = 1. - ramp(u, -4., 0.);
  const double streamed = ramp(u, -1., 2.);
  const double serial = ramp(v, 0., 4.);
  const double trailing = std::log1p(g.nominalGroups() - g.lastGroup());
  const double interior = std::log1p(g.lastGroup() - live.groups);
  out.append({packed * dr * trailing, streamed * dr * trailing,
              serial * dr * trailing, serial * dr * s, packed * dc * s,
              streamed * dc * (1. - s), dr * dc * packed, dr * dc * streamed,
              interior / 4., trailing / 4.,
              col * std::log1p(live.peakPartialSlots) / 4.,
              col * std::log1p(double(live.partialSlots) / live.groups)});

  const double lowWarps = std::max(0., 1. - std::log2(g.warps) / 3.);
  const double frame =
      g.c < g.threads()
          ? 0.
          : std::min(1.,
                     std::log2(std::max(1., double(g.r * g.c) / g.threads())) /
                         6.) *
                row * std::log2(g.r) / 6.;
  const auto pitch = pitchTerms(g);
  out.append({frame, frame * g.byteScale(), frame * lowWarps,
              frame * g.byteScale() * lowWarps, pitch[0] * row, pitch[1] * row,
              pitch[2] * row});
}

inline Features<157> coreFeatures(const Geometry &g, const Counts &live) {
  Geometry full = g, row = g, col = g;
  full.h = col.h = g.r;
  full.k = row.k = g.c;
  const auto fullCounts = count(full);
  const auto rowCounts =
      g.h == g.r ? fullCounts : (g.k == g.c ? live : count(row));
  const auto colCounts =
      g.k == g.c ? fullCounts : (g.h == g.r ? live : count(col));
  Features<157> out;
  appendPrimary(out, g, fullCounts);
  appendTail(out, row, rowCounts, fullCounts);
  appendTail(out, col, colCounts, fullCounts);
  const double interaction =
      g.h == g.r || g.k == g.c
          ? 0.
          : std::log(double(std::min(rowCounts.groups, colCounts.groups)) /
                     live.groups);
  out.append({interaction, (1. - g.rowRatio()) * (1. - g.columnRatio())});
  return out;
}

template <std::size_t N, std::size_t Capacity>
inline double dot(const Features<Capacity> &features,
                  const std::array<double, N> &coef, std::size_t offset = 0) {
  double value = 0;
  for (std::size_t i = 0; i < features.size; ++i)
    value += features.values[i] * coef[offset + i];
  return value;
}

// Frozen DEV7 parameter blocks. B estimates the supply/control arm and D
// prices the Stage from observable geometry and that arm's estimate.
inline constexpr std::array<double, 148> baseArm = {
    5.929959095559131,       -0.003038860631828344,
    0.09320353574869328,     0.18926148362491357,
    0.39621407450816604,     0.01628967978013164,
    0.028567558199805984,    0.06668186739378194,
    0.01538179875308636,     0.13015994337295472,
    -0.0493690862361727,     -0.1497799890361639,
    -0.013689711454034012,   0.06622392883108853,
    0.2014216567187455,      -0.013689711454025033,
    -0.026273179961390572,   0.011780859541192727,
    0.04425560340729752,     0.034026057702208685,
    0.003854561095967046,    0.0225700258928353,
    0.10967193611338555,     -0.03316365731959882,
    -0.10666149579957934,    0.11345387581968837,
    0.13905005401309223,     0.19143976142490698,
    -0.05010440683379297,    0.019532311198824693,
    -0.009057452218636956,   0.0069778000735377654,
    -0.027559556265415543,   0.10152920235669702,
    0.11165260090949687,     0.06250031321506992,
    6.245004513516506e-17,   -0.09531132078477926,
    0.14589319942524448,     0.015482618343205107,
    -0.11120553759906487,    0.012429583115854924,
    -0.05633611465623661,    0.08731494151310207,
    -0.11178080134858068,    -0.014144449948525425,
    2.0816681711721685e-17,  -0.05825817744347763,
    -0.014144449948526261,   0.022733986177592015,
    -0.10239802469394481,    -2.7755575615628914e-17,
    0.022733986177591772,    -2.0816681711721685e-17,
    0.017930932880919487,    7.28583859910259e-17,
    0.02273398617759172,     -0.01414444994852599,
    1.3877787807814457e-16,  -0.012124074410111194,
    0.007802267180667307,    -6.938893903907228e-17,
    -0.018485878482071907,   0.0078022671806673004,
    -0.06430861501383055,    0.0037298624252719743,
    -0.0336031009064589,     0.04849928669361058,
    4.85722573273506e-17,    -2.7308342219478643e-18,
    -2.7755575615628914e-17, 6.938893903907228e-18,
    0.03849813416002479,     0.0,
    1.3877787807814457e-17,  0.17265969872151657,
    0.03192846892903681,     -0.02403898638224012,
    -0.030888788554320316,   0.0,
    3.469446951953614e-17,   -2.7755575615628914e-17,
    -2.7755575615628914e-17, -6.938893903907228e-18,
    -0.019726681787242448,   6.938893903907228e-17,
    1.3877787807814457e-17,  -0.02256691017443755,
    -0.10973629009449266,    -0.0185509088218417,
    -0.051578855013117944,   -0.05033270151618299,
    0.017582570778659358,    -0.07036559296313602,
    -2.889205805001077e-18,  -0.006484472136502609,
    -0.0627977766421399,     -0.020208842866970413,
    0.04899242459574262,     1.3805065841367707e-30,
    -0.024709912367854876,   -1.1832913578315177e-30,
    -0.005979100733094851,   -9.860761315262648e-32,
    3.944304526105059e-31,   9.860761315262648e-31,
    -0.06279777664213995,    0.01620758462079021,
    -5.9164567891575885e-31, 2.465190328815662e-31,
    -0.011767403153928088,   -0.06279777664213983,
    -0.013445542017880535,   7.913504851399041e-19,
    7.913504851395097e-19,   1.5827009702787236e-18,
    1.5827009702787236e-18,  -0.007255178406210976,
    -0.008827326708612408,   0.004049299086386153,
    0.003234662221135609,    3.9567524256965624e-19,
    -7.122060006802683e-05,  3.956752425693481e-19,
    3.9567524257093814e-19,  3.1654019405576937e-18,
    3.1654019405583346e-18,  9.860761315262648e-31,
    0.027377425428457315,    -0.023474576332816077,
    4.437342591868191e-31,   9.860761315262648e-32,
    -0.027927847970432115,   -0.011817883678273917,
    -0.004212492716843915,   -0.019550760834801898,
    1.9721522630525295e-31,  3.944304526105059e-31,
    -9.860761315262648e-32,  9.860761315262648e-32,
    2.9582283945787943e-31,  -2.0954117794933126e-31,
    1.7872629883913549e-31,  0.05286493641631943,
    0.0025164152447976693,   -0.04952750275441345,
    0.09235933924636323,     0.01831784905319591,
};

inline constexpr std::array<double, 163> basePrice = {
    5.502589538781961,       0.006268923917872062,    0.01406264003348023,
    -0.435749620259044,      -0.09710808662073367,    0.3486532761861911,
    0.20433129712221243,     0.36972997119889517,     0.01258578137605715,
    -0.02481966777158114,    0.12244443943439112,     0.07209256899585319,
    -0.008179216932782623,   -0.01247500490396637,    0.006265356661300027,
    -0.008179216932782776,   0.016476807075462625,    0.09216655300095754,
    -0.30785886843472465,    0.015595728247614531,    0.012764883615453483,
    0.014969179957274212,    0.005462613967295495,    -0.10704175132283936,
    0.0029968446898794984,   -0.30243724947117795,    0.7715337807886598,
    -0.08951135049158042,    -0.02138040601792424,    -0.15182496250959454,
    0.16857677001858049,     -0.034969299950857284,   0.005601945335170937,
    0.014137878494342268,    0.009142073377411067,    0.31215490058527945,
    -3.2694562547357966e-18, -0.01055858537290871,    0.27224310091282194,
    -0.39776840357537635,    -0.007596647392055069,   -0.017103667633433465,
    0.06277667720532462,     -0.13610992571360214,    -0.0014497070864050241,
    -0.010992114843970243,   -4.316509169450023e-18,  -0.6323290218289792,
    -0.010992114843970462,   0.0008313219342719828,   -0.3553421939555203,
    5.091194688110252e-18,   0.0008313219342719866,   -2.416330717885175e-18,
    0.01366502094381402,     5.917055987845384e-19,   0.0008313219342719772,
    -0.010992114843970481,   -2.525315148402214e-18,  -0.0442964490734073,
    -0.0869207307997025,     -2.515313741514991e-18,  -0.09874348211220016,
    -0.08692073079969669,    0.008618767331973637,    0.0010717728087905486,
    0.03248825647370946,     -0.04277468483404366,    -6.996659417084617e-18,
    4.5208764214701844e-18,  -1.4137118961094034e-19, 5.151229068135203e-19,
    -0.044791478320735996,   -1.0412816085325878e-18, -2.0769213475460892e-18,
    0.4730975505939484,      -0.0012169197306401785,  0.0501120330670599,
    -0.5003383912501271,     5.720203942277194e-19,   -4.643072568504764e-19,
    -2.198749016624516e-18,  2.16411967663928e-18,    3.6422656301206672e-19,
    0.3791140155144891,      -1.054842437094545e-18,  -1.5931790633177718e-18,
    0.4999479785671846,      0.01163404544701957,     0.008249961804147896,
    -0.0011781544601437062,  0.00751273963648968,     0.04550750842077215,
    0.0017686435544813025,   2.66566885627181e-19,    0.020049593837414188,
    0.0007192991516839647,   -0.22015125582300285,    0.10797361800198144,
    5.245398317840296e-19,   0.004037294490547926,    2.4941852396873724e-19,
    0.0006045849506435834,   1.1780928984931322e-18,  -5.210789278853057e-19,
    -1.6873484637631531e-19, 0.0007192991516840335,   -0.06305821505046554,
    -3.7300028604300423e-19, -7.902211272133537e-20,  -0.04626070248160496,
    0.0007192991516840155,   -0.000936385941140474,   2.8203002017643914e-19,
    5.309688240830486e-19,   4.2707995296354497e-19,  -5.868354524532588e-20,
    0.03463745694601697,     0.19584600435819338,     -0.010193442649576643,
    0.08198416844577903,     2.3840970243965983e-19,  -0.502455151108806,
    -5.569141273991565e-19,  5.816516434145447e-20,   -1.111389009768513e-19,
    1.6497484757551836e-19,  -1.0105696449107929e-19, 0.02088183736345513,
    -0.14302248365902,       2.928373061431922e-19,   -2.7728382864708704e-19,
    -0.06066906454253691,    -0.019777269551987286,   0.004283326455155688,
    0.1716718702269465,      -1.6733185275202548e-19, 2.0764920219118729e-19,
    1.87136985418551e-19,    1.5628460622557514e-19,  1.0201739402518894e-19,
    2.1522913600624402e-19,  -6.075371776916542e-19,  -0.332149448628824,
    0.0026175943805107397,   -0.20880033012384053,    0.20321919461894075,
    -0.014986853372394885,   -0.0030568927262692247,  0.10544743773490871,
    -0.0006011105135883463,  0.0016545096686822918,   0.1841482318321707,
    0.025949811338628934,    0.4320156910952486,      0.5581619938635595,
    0.001062895760524719,    0.013053481455086485,    3.266341415650356,
    -0.010476612120262118,   -0.18979803047291285,    -0.034555560061808877,
    0.004022556536142155,
};

inline constexpr std::array<double, 148> columnTailArm = {
    5.929959095559131,       -0.003038860631828344,
    0.09320353574869328,     0.18926148362491357,
    0.39621407450816604,     0.01628967978013164,
    0.028567558199805984,    0.06668186739378194,
    0.01538179875308636,     0.13015994337295472,
    -0.0493690862361727,     -0.1497799890361639,
    -0.013689711454034012,   0.06622392883108853,
    0.2014216567187455,      -0.013689711454025033,
    -0.026273179961390572,   0.011780859541192727,
    0.04425560340729752,     0.034026057702208685,
    0.003854561095967046,    0.0225700258928353,
    0.10967193611338555,     -0.03316365731959882,
    -0.10666149579957934,    0.11345387581968837,
    0.13905005401309223,     0.19143976142490698,
    -0.05010440683379297,    0.019532311198824693,
    -0.009057452218636956,   0.0069778000735377654,
    -0.027559556265415543,   0.10152920235669702,
    0.11165260090949687,     0.06250031321506992,
    6.245004513516506e-17,   -0.09531132078477926,
    0.14589319942524448,     0.015482618343205107,
    -0.11120553759906487,    0.012429583115854924,
    -0.05633611465623661,    0.08731494151310207,
    -0.11178080134858068,    -0.014144449948525425,
    2.0816681711721685e-17,  -0.05825817744347763,
    -0.014144449948526261,   0.022733986177592015,
    -0.10239802469394481,    -2.7755575615628914e-17,
    0.022733986177591772,    -2.0816681711721685e-17,
    0.017930932880919487,    7.28583859910259e-17,
    0.02273398617759172,     -0.01414444994852599,
    1.3877787807814457e-16,  -0.012124074410111194,
    0.007802267180667307,    -6.938893903907228e-17,
    -0.018485878482071907,   0.0078022671806673004,
    -0.06430861501383055,    0.0037298624252719743,
    -0.0336031009064589,     0.04849928669361058,
    4.85722573273506e-17,    -2.7308342219478643e-18,
    -2.7755575615628914e-17, 6.938893903907228e-18,
    0.03849813416002479,     0.0,
    1.3877787807814457e-17,  0.17265969872151657,
    0.03192846892903681,     -0.02403898638224012,
    -0.030888788554320316,   0.0,
    3.469446951953614e-17,   -2.7755575615628914e-17,
    -2.7755575615628914e-17, -6.938893903907228e-18,
    -0.019726681787242448,   6.938893903907228e-17,
    1.3877787807814457e-17,  -0.02256691017443755,
    -0.10973629009449266,    -0.0185509088218417,
    -0.051578855013117944,   -0.05033270151618299,
    0.017582570778659358,    -0.07036559296313602,
    -2.889205805001077e-18,  -0.006484472136502609,
    -0.0627977766421399,     -0.020208842866970413,
    0.04899242459574262,     1.3805065841367707e-30,
    -0.024709912367854876,   -1.1832913578315177e-30,
    -0.005979100733094851,   -9.860761315262648e-32,
    3.944304526105059e-31,   9.860761315262648e-31,
    -0.06279777664213995,    0.01620758462079021,
    -5.9164567891575885e-31, 2.465190328815662e-31,
    -0.011767403153928088,   -0.06279777664213983,
    -0.013445542017880535,   7.913504851399041e-19,
    7.913504851395097e-19,   1.5827009702787236e-18,
    1.5827009702787236e-18,  -0.007255178406210976,
    -0.008827326708612408,   0.004049299086386153,
    0.003234662221135609,    3.9567524256965624e-19,
    -7.122060006802683e-05,  3.956752425693481e-19,
    3.9567524257093814e-19,  3.1654019405576937e-18,
    3.1654019405583346e-18,  9.860761315262648e-31,
    0.027377425428457315,    -0.023474576332816077,
    4.437342591868191e-31,   9.860761315262648e-32,
    -0.027927847970432115,   -0.011817883678273917,
    -0.004212492716843915,   -0.019550760834801898,
    1.9721522630525295e-31,  3.944304526105059e-31,
    -9.860761315262648e-32,  9.860761315262648e-32,
    2.9582283945787943e-31,  -2.0954117794933126e-31,
    1.7872629883913549e-31,  0.05286493641631943,
    0.0025164152447976693,   -0.04952750275441345,
    0.09235933924636323,     0.01831784905319591,
};

inline constexpr std::array<double, 167> columnTailPrice = {
    5.469971406808852,       0.008466808572847215,    0.01037456605615642,
    -0.465194421362054,      -0.05924240384545302,    0.3505247450632075,
    0.22093724391476235,     0.3599654816372883,      0.012941717491736348,
    -0.026065682078971968,   0.1422057910965927,      0.101782703936927,
    -0.005577913672898217,   -0.00597439967296411,    0.0040359662651778885,
    -0.005577913672897923,   0.009033985519207931,    0.09200696049160004,
    -0.3113905739007671,     0.01695586881138214,     0.012857883421569476,
    0.016380795802135903,    -0.004175869742753818,   -0.11545484497653201,
    0.001759094485160381,    -0.29794370334478704,    0.771342472204315,
    -0.09538630038865649,    -0.0151604058016609,     -0.16244233454474602,
    0.17730199290993728,     -0.032920757746212094,   0.004894951922667359,
    0.010734924877601042,    0.008916769845823473,    0.30980473896270483,
    3.1205586956494025e-18,  -0.007167070075002407,   0.2340982465554942,
    -0.3793899560707979,     -0.005022974035117792,   -0.019172139349922804,
    0.056796072109990915,    -0.12816927805052428,    -0.003550340307205122,
    -0.012050509073246294,   3.8142978871873427e-19,  -0.59591138173505,
    -0.01205050907324674,    0.00039847173150211286,  -0.3654173777251827,
    -3.5820694951199014e-19, 0.00039847173150210017,  -1.1605023948297028e-18,
    0.004751827089749576,    2.0487358537166997e-18,  0.0003984717315020822,
    -0.012050509073246856,   4.389162014617785e-18,   -0.04398413974772061,
    -0.09417063149880749,    -5.184374916804574e-19,  -0.07102622934817666,
    -0.09417063149879036,    0.00820442572694002,     0.001111933988136045,
    0.044549667664277794,    -0.0518131773190271,     -3.686065140476427e-18,
    1.0376747500408465e-20,  2.0057915682009272e-18,  5.923231172417987e-19,
    -0.05583811940205036,    1.2126232856078819e-18,  2.1530432216030297e-18,
    0.43378001825623563,     -0.005690848378686076,   0.047878316576473505,
    -0.47098585581940006,    -6.702101854396964e-20,  3.0155602142244347e-18,
    -2.066261859857663e-18,  -2.4442357791651513e-18, 1.1555898035926933e-19,
    0.4213141393480618,      1.0110314019864633e-18,  -4.0784106060650343e-19,
    0.4378461787634683,      0.013793327721554244,    0.009487611241595745,
    -0.0003299597464138299,  0.009417487406173488,    0.046258848935916363,
    0.002869206381391214,    2.356408193720783e-19,   -0.0030500050767649015,
    -0.007829261011313381,   -0.04545555292844098,    -0.0038565921628281575,
    1.7458868593023984e-19,  -0.04365809904321374,    -5.295899609518475e-19,
    0.006089245677115083,    -4.930447302930105e-19,  4.1858500364313707e-19,
    -8.732154159921642e-19,  -0.007829261011313454,   -0.08129785412324123,
    7.229658533648999e-19,   -1.4819269148444328e-19, -0.05926886383476959,
    -0.007829261011313466,   -0.0002543931998397832,  -5.719599364250785e-20,
    -1.1124031809005102e-19, 3.37940474291177e-19,    2.5249282083072827e-19,
    0.0866260719807095,      0.18369165662819398,     0.013664672889793781,
    -0.006771602506159143,   1.75788060991446e-19,    -0.49758282324755265,
    -6.415154846377135e-20,  -2.753804873974828e-19,  7.345669824289962e-20,
    -1.765630767012021e-19,  -2.2523509268865407e-19, 0.1289769541106404,
    -0.15577509200961953,    3.845133936312614e-20,   8.510964435470405e-21,
    -0.013929737453987352,   -0.01873889356806092,    0.0047126818247405925,
    0.1671610395446828,      -2.5951964426536477e-19, 3.908432636298392e-19,
    -1.9890046936438934e-19, 1.2596056012018219e-19,  -2.1955791362997433e-19,
    4.4182555376047405e-20,  -1.5931743336072839e-19, -0.3799773126876764,
    0.0020320737211071724,   -0.2070244626725596,     0.18777728182227332,
    -0.012573454357886722,   -0.0015858605267458747,  -0.005617010805822796,
    -0.02299519572260418,    0.11452831632031915,     -0.0037429853088513185,
    0.10806770320802964,     -0.0005760787392568133,  0.0015883276061674824,
    0.174242071576025,       0.029180409150844043,    0.5388975602174944,
    0.5595392309373787,      0.0002028752327139959,   0.011115407932710769,
    3.28659860038811,        -0.005697447313374897,   -0.17756696709616102,
    -0.045523202555085254,   0.008692587478883176,
};

inline constexpr std::array<double, 4> wide64Bit = {
    111.90812431843165,
    286.85568267528885,
    2.4829545921007215e-09,
    3.0770052571216593,
};

inline constexpr std::array<double, 3> wide32Bit = {
    175.1103585764083,
    37.17970419622539,
    179.44980870928197,
};

inline constexpr std::array<double, 6> narrowFull16Bit = {
    184.3348892234786,  4.277238251134568,  62.53035805947146,
    30.827430268836057, -172.4442315727285, 3.1813366358789444e-20,
};

inline double supply(const Geometry &g, const Counts &live,
                     const std::array<double, 148> &coef) {
  auto features = coreFeatures(g, live);
  const int active = (g.h * g.c + g.threads() - 1) / g.threads();
  const double cut = 1. - double(g.h * g.k) / (g.r * g.c);
  features.append({std::log1p(g.nominalGroups() - active) * cut,
                   std::log1p(g.r * g.c / 2048.) * g.warpScale(),
                   std::log1p(g.h * g.k * g.bytes / 2048.) * g.warpScale()});
  return dot(features, coef);
}

template <std::size_t N>
inline double broadPrice(const Geometry &g, const Counts &live,
                         const std::array<double, 148> &arm,
                         const std::array<double, N> &coef) {
  auto features = coreFeatures(g, live);
  if (g.bytes == 1 && (g.warps == 2 || g.warps == 4 || g.warps == 8)) {
    const int active = (g.h * g.k + g.threads() - 1) / g.threads();
    const double sat = std::max(0., std::log2(active / 8.));
    features.append({sat, sat * std::max(0., std::log2(g.c / 128.)),
                     std::log2(1 + g.nominalGroups() - g.lastGroup()) *
                         std::log2(double(g.c) / g.threads())});
  } else {
    features.append({0., 0., 0.});
  }
  if (N == 167) {
    const double avgSlots = double(live.slots) / g.warps;
    const double avgLanes = double(g.h * g.k) / g.threads();
    features.append({std::log1p(live.peakLiveSlotsPerWarp - avgSlots),
                     std::log1p(live.peakLanesPerWarp / 32. - avgLanes),
                     std::log1p(double(live.slotTransitions) / g.warps),
                     std::log1p(double(live.partialSlots) / g.warps)});
  }
  const int idle = g.nominalGroups() - g.lastGroup();
  double gap = idle;
  if (g.warps <= 4) {
    const double armLog = supply(g, live, arm);
    const double duration = std::tanh((armLog - std::log(1200.)) / 2.);
    const double pressure = std::clamp(
        (armLog - std::log1p(g.h * g.k * g.bytes / 16.) - std::log(100.)) / 2.,
        -2., 2.);
    const double fraction = double(idle) / g.nominalGroups();
    const double col = 1. - g.columnRatio();
    features.append({duration * col, pressure * fraction,
                     duration * fraction * g.warpScale(),
                     duration * (1. - g.rowRatio()) * col,
                     pressure * g.byteScale()});
    if (idle && g.warps <= 2 && g.h < g.r) {
      Geometry shortTile = g;
      shortTile.r = 1;
      while (shortTile.r < g.h)
        shortTile.r *= 2;
      if (shortTile.r < g.r) {
        const double difference =
            std::exp(armLog) -
            std::exp(supply(shortTile, count(shortTile), arm));
        if (difference > 0.)
          gap = .5 * idle + .5 * difference / 64.;
      }
    }
  } else {
    features.append({0., 0., 0., 0., 0.});
  }

  Features<5> split, pace;
  split.append({1., g.warpScale(), g.byteScale(), g.columnRatio(),
                g.byteScale() * g.columnRatio()});
  pace.append({1., g.warpScale(), g.byteScale(),
               std::log2(double(g.c) / g.threads()) / 6.,
               1. - g.columnRatio()});
  const double price = std::exp(dot(features, coef));
  const double fraction = 1. / (1. + std::exp(-dot(split, coef, N - 10)));
  const double drain = price * fraction;
  if (gap == 0. || drain == 0.)
    return price;
  const double cover = gap * std::exp(dot(pace, coef, N - 5));
  constexpr double softness = 0.14;
  const double z = (1. - cover / drain) / softness;
  const double remaining =
      std::log1p(std::exp(z)) / std::log1p(std::exp(1. / softness));
  return price - drain + drain * remaining;
}

inline bool isLegalMultiCoreStoreWF(unsigned warps, int64_t factor) {
  if (factor < 1 || (factor & (factor - 1)) != 0)
    return false;
  if (warps != 4 && warps != 8 && warps != 16 && warps != 32)
    return false;
  return factor <= 64 / static_cast<int64_t>(warps);
}

// Unified full-chip P=56 SIMT Rank-2 Segments Store per-logical-tile cycles
// (SYS1000) across W in {4, 8, 16, 32}, F with W * F <= 64, totalBytes <=
// 64 KiB, eb in {2, 4, 8}, and coldHbmRatio in [0.0, 1.0].
inline double p56UnifiedStorePerTileCycles(int64_t rows, int64_t rowBytes,
                                           unsigned warps, int64_t factor,
                                           double coldHbmRatio) {
  const double cold = std::clamp(coldHbmRatio, 0.0, 1.0);
  const double fD = static_cast<double>(std::max<int64_t>(1, factor));
  const double invF = 1.0 / fD;
  const double weff = static_cast<double>(warps) * fD;
  const double invWeff16 = std::max(0.0, 1.0 / weff - 1.0 / 16.0);
  const double rowsD = static_cast<double>(rows);
  const double kb = static_cast<double>(rows * rowBytes) / 1024.0;
  const double first64 =
      static_cast<double>(rows * std::min<int64_t>(rowBytes, 64)) / 1024.0;
  const double tail64 =
      static_cast<double>(rows * std::max<int64_t>(0, rowBytes - 64)) / 1024.0;
  const double wide128 =
      static_cast<double>(rows * std::max<int64_t>(0, rowBytes - 128)) / 1024.0;
  const double fKb = fD * kb;
  const double spill64 = std::max(0.0, std::min(fKb, 128.0) - 64.0) * invF;
  const double spill128 = std::max(0.0, fKb - 128.0) * invF;
  const double np2 = ((rowBytes & (rowBytes - 1)) != 0) ? 1.0 : 0.0;
  const double cl128 = static_cast<double>(rows * ((rowBytes + 127) / 128));
  const double frSpill = ((warps <= 8 && factor >= 4) ? 1.0 : 0.0) *
                         std::max(0.0, fD * rowsD - 512.0) * invF;
  const double wideOver32 =
      ((static_cast<int64_t>(warps) * factor > 32 && rowBytes >= 1024) ? 1.0
                                                                       : 0.0) *
      kb;
  const double f16Pen = ((factor >= 16) ? 1.0 : 0.0) * kb;
  const double w4HighF =
      ((warps <= 4 && factor >= 8 && rowBytes >= 2048) ? 1.0 : 0.0) * kb;
  return 80.0 * invF + 420.0 * invWeff16 + 13.5868 * cold * rowsD +
         147.9346 * first64 + 42.7725 * cold * first64 + 33.2954 * tail64 +
         820.0 * invWeff16 * wide128 + 28.7370 * spill64 + 131.8067 * spill128 +
         3.3769 * np2 * cl128 + 5.6409 * frSpill + 12.0 * wideOver32 +
         8.3135 * f16Pen + 12.0 * w4HighF;
}

} // namespace f1_store_detail

// Calibrated pure-SIMD Rank-2 Segments full-tile Store formula at multi-core
// HBM saturation (EXP-05 P=56 @ 1650 MHz: >=32B MAPE = 2.74%, 16B MAPE =
// 0.28%; <=64 KiB P0-1/P0-2 MAPE = 5.87%). Returns SYS1000 profile cycles.
inline double fittedSimdRank2SegmentsStoreSystemCycles(const F1StoreShape &s) {
  if ((s.bytes != 2 && s.bytes != 4 && s.bytes != 8) || s.rows <= 0 ||
      s.columns <= 0 || s.liveRows != s.rows || s.liveColumns != s.columns ||
      s.pitch < s.columns || s.activeVectorCores <= 1)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t elems = s.rows * s.columns;
  const int64_t totalBytes = elems * s.bytes;
  if (elems < 32 || totalBytes > 65536)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t rowBytes = s.columns * s.bytes;
  if (rowBytes < 32)
    return std::max(1.0, 72.4229 * static_cast<double>(s.rows) +
                             116.2412 * static_cast<double>(elems));
  const double totKB = static_cast<double>(totalBytes) / 1024.0;
  const double isSub128 = (rowBytes < 128) ? 1.0 : 0.0;
  const double nonPow2 = ((rowBytes & (rowBytes - 1)) != 0) ? 1.0 : 0.0;
  const double rD = static_cast<double>(s.rows);
  return std::max(1.0, 129.7493 * rD + 48.6797 * totKB +
                           50.6475 * isSub128 * rD + 16.2939 * nonPow2 * rD);
}

// SYS1000 cycles (one tick per ns) for one live F1 program.
inline double fittedF1StoreSystemCycles(const F1StoreShape &shape,
                                        unsigned warps) {
  using namespace f1_store_detail;
  const int64_t r = shape.rows;
  const int64_t c = shape.columns;
  const int64_t h = shape.liveRows;
  const int64_t k = shape.liveColumns;
  const int64_t pitch = shape.pitch;
  const int64_t bytes = shape.bytes;
  const double alpha =
      shape.activeVectorCores <= 1
          ? 0.0
          : std::clamp(static_cast<double>(shape.activeVectorCores - 1) / 55.0,
                       0.0, 1.0);
  if (!warps || warps > 64 || (warps & (warps - 1)) || h < 1 || h > r ||
      k < 1 || k > c || c > 4096 || c > pitch ||
      (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8))
    return std::numeric_limits<double>::quiet_NaN();

  const bool p1Legal = (r <= 64 && r * c <= 8192);
  const bool multiCoreSatLegal =
      (alpha > 0.0 && isLegalMultiCoreStoreWF(warps, 1) && h == r && k == c &&
       r <= 1024 && r * c >= 32 && r * c * bytes <= 65536);
  if (!p1Legal && !multiCoreSatLegal)
    return std::numeric_limits<double>::quiet_NaN();

  double p1Price = std::numeric_limits<double>::quiet_NaN();
  if (p1Legal) {
    const Geometry g{int(r),     int(c),     int(h),    int(k),
                     int(pitch), int(bytes), int(warps)};
    if (warps == 64 && bytes == 8) {
      const double mass = h * k / 2048.;
      const auto &a = wide64Bit;
      p1Price = a[0] * std::exp(-a[3] * (g.nominalGroups() - g.lastGroup())) +
                a[1] * mass +
                a[2] * mass * std::max(0., std::log2(c / 128.)) / 4.;
    } else if (warps == 64 && bytes == 4 && c >= 32 && c % 32 == 0 &&
               r * c <= 2048) {
      const auto &a = wide32Bit;
      p1Price =
          a[0] + a[1] * h * k / 1024. + a[2] * double(k < c && k % 32 != 0);
    } else {
      const auto live = count(g);
      if (warps == 1 && bytes == 2 && h == r && k == c) {
        const double mass = h * k / 32.;
        Features<6> terms;
        terms.append({1., mass, h / 8., live.slots - mass,
                      (g.nominalGroups() - live.slots) / 8.,
                      live.rowInteriorBoundaries / 8.});
        p1Price = std::max(1., dot(terms, narrowFull16Bit));
      } else if (h == r && k < c) {
        p1Price = broadPrice(g, live, columnTailArm, columnTailPrice);
      } else {
        p1Price = broadPrice(g, live, baseArm, basePrice);
      }
    }
  }
  if (!multiCoreSatLegal)
    return p1Price;

  const int64_t rowBytes = c * bytes;
  const double p56Store =
      p56UnifiedStorePerTileCycles(r, rowBytes, warps, 1, shape.coldHbmRatio);
  if (std::isfinite(p1Price))
    return std::max(1.0, (1.0 - alpha) * p1Price + alpha * p56Store);
  return std::max(1.0, alpha * p56Store);
}

// Unified multi-core HBM-saturated Rank-2 Segments Store formula across
// W in {4, 8, 16, 32} and power-of-2 F with W * F <= 64, totalBytes <= 64 KiB,
// eb in {2, 4, 8}, and coldHbmRatio in [0.0, 1.0]. Returns SYS1000 profile
// cycles per full F-group (= F * per-logical-tile cycles).
inline double fittedMultiCoreStoreGroupSystemCycles(const F1StoreShape &s,
                                                    unsigned warps,
                                                    int64_t factor) {
  if (!f1_store_detail::isLegalMultiCoreStoreWF(warps, factor) ||
      s.activeVectorCores <= 1 ||
      (s.bytes != 2 && s.bytes != 4 && s.bytes != 8) || s.rows <= 0 ||
      s.columns <= 0 || s.liveRows != s.rows || s.liveColumns != s.columns ||
      s.pitch < s.columns || s.rows > 1024)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t elems = s.rows * s.columns;
  const int64_t totalBytes = elems * s.bytes;
  if (elems < 32 || totalBytes > 65536)
    return std::numeric_limits<double>::quiet_NaN();

  const int64_t rowB = s.columns * s.bytes;
  const double fD = static_cast<double>(factor);
  const double perTile = f1_store_detail::p56UnifiedStorePerTileCycles(
      s.rows, rowB, warps, factor, s.coldHbmRatio);
  const double alpha =
      std::clamp(static_cast<double>(s.activeVectorCores - 1) / 55.0, 0.0, 1.0);
  return std::max(1.0, fD * std::max(1.0, alpha * perTile));
}

} // namespace mlir::ascend::simt_segments

#endif
