#include "AscendModel/RouteModel/Transpose/TransposeProfile.h"
#include "llvm/Support/MemoryBuffer.h"

namespace mlir::ascend::transpose {

llvm::Error loadRates(llvm::StringRef path, llvm::json::Object &root) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return llvm::errorCodeToError(buffer.getError());
  auto doc = llvm::json::parse((*buffer)->getBuffer());
  if (!doc)
    return doc.takeError();
  auto *obj = doc->getAsObject();
  if (!obj || obj->getInteger("schema_version") != 1 ||
      obj->getString("target") != "Ascend950PR")
    return llvm::createStringError(std::errc::invalid_argument, "invalid transpose profile");
  for (llvm::StringRef mode : {"simd", "simt"}) {
    auto *model = root.getObject(mode);
    auto *ops = model ? model->getObject("ops") : nullptr;
    auto *rates = obj->getObject(mode);
    if (!ops || !rates)
      return llvm::createStringError(std::errc::invalid_argument, "missing transpose rates");
    const auto prefix = ("transpose." + mode + ".").str();
    for (auto &entry : *rates) {
      if (!llvm::StringRef(entry.first).starts_with(prefix) ||
          !entry.second.getAsObject() || ops->get(entry.first))
        return llvm::createStringError(std::errc::invalid_argument, "invalid or duplicate transpose rate");
      (*ops)[entry.first] = std::move(entry.second);
    }
  }
  return llvm::Error::success();
}

} // namespace mlir::ascend::transpose
