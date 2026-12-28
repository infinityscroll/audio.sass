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
bool subscribed = false, enabled = false, started = false;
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

static const char *configure() {
    CUpti_PCSamplingEnableParams enable{CUpti_PCSamplingEnableParamsSize, nullptr, context};
    CHECK(cuptiPCSamplingEnable(&enable));
    enabled = true;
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
    return nullptr;
}

extern "C" const char *watch(const char *data, size_t n) {
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) return "no current CUDA context";
    expected.assign(data, data + n);
    CHECK(cuptiSubscribe(&subscriber, on_module, nullptr));
    subscribed = true;
    CHECK(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED));
    // Enable while tracking module loads, before the target cubin is loaded.
    // Starting later can count samples without any resolvable target PCs.
    // Start/stop control still excludes setup and validation from the range.
    return configure();
}

extern "C" const char *seal(uint64_t *out) {
    CHECK(cuptiUnsubscribe(subscriber));
    subscribed = false;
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
    CUpti_PCSamplingStartParams begin{CUpti_PCSamplingStartParamsSize, nullptr, context};
    CHECK(cuptiPCSamplingStart(&begin));
    started = true;
    return nullptr;
}

extern "C" const char *end_range(const char *symbol, size_t words, uint64_t *samples) {
    CUpti_PCSamplingStopParams stop{CUpti_PCSamplingStopParamsSize, nullptr, context};
    CHECK(cuptiPCSamplingStop(&stop));
    started = false;
    auto &data = result.data;
    CUpti_PCSamplingGetDataParams get{CUpti_PCSamplingGetDataParamsSize, nullptr, context, &data};
    CHECK(cuptiPCSamplingGetData(&get));
    if (data.droppedSamples || data.remainingNumPcs || data.hardwareBufferFull ||
        !data.totalSamples || data.totalNumPcs > Capacity) return "lost, truncated or absent samples";
    if (!samples || !data.pPcData) return "missing PC sample storage";
    const size_t reasons_per_pc = result.reasons.size() / Capacity;
    uint64_t found = 0;
    for (size_t j = 0; j < data.totalNumPcs; ++j) {
        const auto &pc = data.pPcData[j];
        if (!pc.stallReason || pc.stallReasonCount > reasons_per_pc)
            return "invalid PC stall reason storage";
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
    enabled = false;
    // Disable can flush more PCs to the configuration buffer. Fail closed on
    // any nonempty tail: only the GetData records above were checked and counted.
    if (config_buffer.data.droppedSamples || config_buffer.data.hardwareBufferFull ||
        config_buffer.data.remainingNumPcs || config_buffer.data.totalNumPcs)
        return "lost or unprocessed teardown PCs";
    // This one-shot diagnostic exits now; CUPTI's shared name strings are
    // deliberately retained until process exit rather than double-freed.
    return found ? nullptr : "target function was not sampled";
}

// One-shot bridge. Called even when Python replay/synchronization or a CHECK fails.
extern "C" const char *close_probe() {
    if (subscribed) {
        CHECK(cuptiUnsubscribe(subscriber));
        subscribed = false;
    }
    if (enabled) {
        if (started) {
            CUpti_PCSamplingStopParams stop{CUpti_PCSamplingStopParamsSize, nullptr, context};
            (void)cuptiPCSamplingStop(&stop); // Cleanup must still attempt Disable.
            started = false;
        }
        CUpti_PCSamplingDisableParams disable{CUpti_PCSamplingDisableParamsSize, nullptr, context};
        CHECK(cuptiPCSamplingDisable(&disable));
        enabled = false;
    }
    return nullptr;
}
