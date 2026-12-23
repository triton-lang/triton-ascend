#include "Driver/GPU/CannApi.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

namespace proton::cann {

Device getDevice(uint64_t index) {
  nb::gil_scoped_acquire gil;
  auto utils = nb::module_::import_("triton.runtime")
                   .attr("driver")
                   .attr("active")
                   .attr("utils");
  auto arch = nb::cast<std::string>(utils.attr("get_arch")());
  auto vectorCoreCount =
      nb::cast<uint64_t>(utils.attr("get_aivector_core_num")());
  auto vectorClockRate =
      nb::cast<uint64_t>(utils.attr("get_vector_clock_rate")(index));
  auto hbmClockRate =
      nb::cast<uint64_t>(utils.attr("get_hbm_clock_rate")(index));
  return Device(DeviceType::NPU, index, vectorClockRate, hbmClockRate,
                /*busWidth=*/0, vectorCoreCount, arch);
}

} // namespace proton::cann
