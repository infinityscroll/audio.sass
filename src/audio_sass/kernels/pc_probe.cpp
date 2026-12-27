// Diagnostic bridge, CUDA Toolkit 13.2; never loaded by production or timing.
// Observe the loader's image and independently sample PCs in a bounded graph run.
#include <cuda.h>
#include <cupti.h>
#include <cupti_pcsampling.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {
std::string error;
CUpti_SubscriberHandle subscriber{};
CUcontext context{};
std::vector<char> expected;
std::atomic<unsigned> matched{0};
uint64_t crc = 0;
constexpr size_t Capacity = 16384;
struct Buffer {
    std::vector<CUpti_PCSamplingPCData> pcs;
    std::vector<CUpti_PCSamplingStallReason> reasons;
    CUpti_PCSamplingData data{};
    void init(size_t n) {
        pcs.resize(Capacity);
        reasons.resize(Capacity * n);
        data.size = sizeof(data);
        data.collectNumPcs = Capacity;
        data.pPcData = pcs.data();
        for (size_t i = 0; i < pcs.size(); ++i) {
            pcs[i].size = sizeof(CUpti_PCSamplingPCData);
            pcs[i].stallReason = reasons.data() + i * n;
        }
    }
} config_buffer, result;

void CUPTIAPI on_module(void *, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void *data) {
    if (domain != CUPTI_CB_DOMAIN_RESOURCE || id != CUPTI_CBID_RESOURCE_MODULE_LOADED) return;
    const auto *resource = static_cast<const CUpti_ResourceData *>(data);
    if (resource->context != context || !resource->resourceDescriptor) return;
    const auto *module = static_cast<const CUpti_ModuleResourceData *>(resource->resourceDescriptor);
    if (module->pCubin && module->cubinSize == expected.size() &&
        !std::memcmp(module->pCubin, expected.data(), expected.size())) ++matched;
}

#define CHECK(call) do { CUptiResult rc = (call); if (rc != CUPTI_SUCCESS) { \
    const char *why = nullptr; cuptiGetResultString(rc, &why); \
    error = std::string(#call) + ": " + (why ? why : "CUPTI failure"); \
    return error.c_str(); } } while (0)
} // namespace

extern "C" const char *watch(const char *data, size_t n) {
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) return "no current CUDA context";
    expected.assign(data, data + n);
    CHECK(cuptiSubscribe(&subscriber, on_module, nullptr));
    CHECK(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED));
    return nullptr;
}

extern "C" const char *seal(uint64_t *out) {
    CHECK(cuptiUnsubscribe(subscriber));
    if (matched != 1) return "expected exactly one byte-identical loaded cubin in this context";
    CUpti_GetCubinCrcParams hash{};
    hash.size = CUpti_GetCubinCrcParamsSize;
    hash.cubin = expected.data();
    hash.cubinSize = expected.size();
    CHECK(cuptiGetCubinCrc(&hash));
    *out = crc = hash.cubinCrc;
    return crc ? nullptr : "no CUPTI cubin CRC";
}

extern "C" const char *begin_range() {
    CUpti_PCSamplingEnableParams enable{CUpti_PCSamplingEnableParamsSize, nullptr, context};
    CHECK(cuptiPCSamplingEnable(&enable));
    size_t n = 0;
    CUpti_PCSamplingGetNumStallReasonsParams query{CUpti_PCSamplingGetNumStallReasonsParamsSize,
                                                  nullptr, context, &n};
    CHECK(cuptiPCSamplingGetNumStallReasons(&query));
    if (!n || n > 256) return "invalid stall reason count";
    config_buffer.init(n);
    result.init(n);
    CUpti_PCSamplingConfigurationInfo attrs[3]{};
    attrs[0].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
    attrs[0].attributeData.enableStartStopControlData.enableStartStopControl = 1;
    attrs[1].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
    attrs[1].attributeData.collectionModeData.collectionMode = CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS;
    attrs[2].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
    attrs[2].attributeData.samplingDataBufferData.samplingDataBuffer = &config_buffer.data;
    CUpti_PCSamplingConfigurationInfoParams cfg{CUpti_PCSamplingConfigurationInfoParamsSize,
                                               nullptr, context, 3, attrs};
    CHECK(cuptiPCSamplingSetConfigurationAttribute(&cfg));
    for (const auto &a : attrs) if (a.attributeStatus != CUPTI_SUCCESS) return "PC attribute error";
    CUpti_PCSamplingStartParams begin{CUpti_PCSamplingStartParamsSize, nullptr, context};
    CHECK(cuptiPCSamplingStart(&begin));
    return nullptr;
}

extern "C" const char *end_range(const char *symbol, size_t words, uint64_t *samples) {
    CUpti_PCSamplingStopParams stop{CUpti_PCSamplingStopParamsSize, nullptr, context};
    CHECK(cuptiPCSamplingStop(&stop));
    auto &data = result.data;
    CUpti_PCSamplingGetDataParams get{CUpti_PCSamplingGetDataParamsSize, nullptr, context, &data};
    CHECK(cuptiPCSamplingGetData(&get));
    if (data.droppedSamples || data.remainingNumPcs || data.hardwareBufferFull ||
        !data.totalSamples || data.totalNumPcs > Capacity) return "lost, truncated or absent samples";
    uint64_t found = 0;
    for (size_t j = 0; j < data.totalNumPcs; ++j) {
        const auto &pc = data.pPcData[j];
        if (!pc.functionName || std::strcmp(pc.functionName, symbol)) continue;
        if (pc.cubinCrc != crc || pc.pcOffset % 16 || pc.pcOffset / 16 >= words)
            return "foreign image or PC outside the verified text";
        for (size_t i = 0; i < pc.stallReasonCount; ++i) {
            const auto count = pc.stallReason[i].samples;
            samples[pc.pcOffset / 16] += count;
            found += count;
        }
    }
    CUpti_PCSamplingDisableParams disable{CUpti_PCSamplingDisableParamsSize, nullptr, context};
    CHECK(cuptiPCSamplingDisable(&disable));
    if (config_buffer.data.droppedSamples || config_buffer.data.hardwareBufferFull ||
        config_buffer.data.remainingNumPcs) return "PC teardown lost samples";
    // This one-shot diagnostic exits now; CUPTI's shared name strings are
    // deliberately retained until process exit rather than double-freed.
    return found ? nullptr : "target function was not sampled";
}
