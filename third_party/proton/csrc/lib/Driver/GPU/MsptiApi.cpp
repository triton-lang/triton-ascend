#include "Driver/GPU/MsptiApi.h"
#include "Device.h"
#include "Driver/Dispatch.h"

namespace proton {

namespace mspti {

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)

struct ExternLibMspti : public ExternLibBase {
  using RetType = msptiResult;
#ifdef MSPTI_LIB_DIR
  // Dispatch loads ExternLib::name. A full path is required when libmspti.so
  // is not already on the dynamic linker search path.
  static constexpr const char *name =
      TOSTRING(MSPTI_LIB_DIR) "/libmspti.so";
#else
  static constexpr const char *name = "libmspti.so";
#endif
  static constexpr RetType success = MSPTI_SUCCESS;
  static void *lib;
};

// MSPTI registers its runtime hooks at process startup. Prefer the preloaded
// instance (including a user-selected version) over a different build-time
// CANN path. Two copies would split subscription and activity delivery.
void *ExternLibMspti::lib = dlopen("libmspti.so", RTLD_NOLOAD | RTLD_LAZY);

DEFINE_DISPATCH(ExternLibMspti, subscribe, msptiSubscribe,
                msptiSubscriberHandle *, msptiCallbackFunc, void *)

DEFINE_DISPATCH(ExternLibMspti, unsubscribe, msptiUnsubscribe,
                msptiSubscriberHandle)

DEFINE_DISPATCH(ExternLibMspti, enableCallback, msptiEnableCallback, uint32_t,
                msptiSubscriberHandle, msptiCallbackDomain, msptiCallbackId)

DEFINE_DISPATCH(ExternLibMspti, activityRegisterCallbacks,
                msptiActivityRegisterCallbacks, msptiBuffersCallbackRequestFunc,
                msptiBuffersCallbackCompleteFunc)

DEFINE_DISPATCH(ExternLibMspti, activityEnable, msptiActivityEnable,
                msptiActivityKind)

DEFINE_DISPATCH(ExternLibMspti, activityDisable, msptiActivityDisable,
                msptiActivityKind)

DEFINE_DISPATCH(ExternLibMspti, activityFlushAll, msptiActivityFlushAll,
                uint32_t)

DEFINE_DISPATCH(ExternLibMspti, getTimestamp, msptiGetTimestamp, uint64_t *)

DEFINE_DISPATCH(ExternLibMspti, activityGetNextRecord,
                msptiActivityGetNextRecord, uint8_t *, size_t, msptiActivity **)

DEFINE_DISPATCH(ExternLibMspti, activityPushExternalCorrelationId,
                msptiActivityPushExternalCorrelationId,
                msptiExternalCorrelationKind, uint64_t)

DEFINE_DISPATCH(ExternLibMspti, activityPopExternalCorrelationId,
                msptiActivityPopExternalCorrelationId,
                msptiExternalCorrelationKind, uint64_t *)

} // namespace mspti

} // namespace proton
