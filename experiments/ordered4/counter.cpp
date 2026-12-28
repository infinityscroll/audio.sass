// Independent direct CUPTI check. No Nsight library, CPU time ranges, or profiling
// in timing processes. api==1 denotes cudaGraphLaunch, 2 kernel, 3 copy, 4 set.
#include <cupti.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <array>
#include <mutex>

namespace {
struct Event {
    uint64_t api, correlation, begin, end, device, context, stream, graph, node, kind, x, y;
};
std::array<Event,4096> events;
size_t count = 0, lost = 0;
int error = 0;
bool collect = false;
std::mutex mutex;

void CUPTIAPI allocate(uint8_t **buf,size_t *bytes,size_t *max) {
    *bytes=4<<20; *max=0;
    *buf=static_cast<uint8_t *>(std::malloc(*bytes));
    if(!*buf) std::abort();
}
void CUPTIAPI records(CUcontext ctx,uint32_t stream,uint8_t *buf,size_t,size_t valid) {
    std::lock_guard<std::mutex> lock(mutex);
    CUpti_Activity *item=nullptr;
    while(collect && valid) {
        CUptiResult rc=cuptiActivityGetNextRecord(buf,valid,&item);
        if(rc==CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if(rc!=CUPTI_SUCCESS){error=1;break;}
        if(count==events.size()){error=2;break;}
        Event out{};
        if(item->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || item->kind==CUPTI_ACTIVITY_KIND_KERNEL){
            auto k=reinterpret_cast<CUpti_ActivityKernel11 *>(item);
            uint64_t type=!k->name?9:!std::strcmp(k->name,"score8")?1:!std::strcmp(k->name,"value8")?2:0;
            if(k->isDeviceLaunched) type=8;
            out={2,k->correlationId,k->start,k->end,k->deviceId,k->contextId,k->streamId,k->graphId,k->graphNodeId,type,uint64_t(k->gridX),uint64_t(k->blockX)};
        }else if(item->kind==CUPTI_ACTIVITY_KIND_RUNTIME){
            auto a=reinterpret_cast<CUpti_ActivityAPI *>(item);
            if(a->cbid!=CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000 &&
               a->cbid!=CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000) continue;
            out={1,a->correlationId,a->start,a->end,0,0,0,0,0,a->returnValue,0,0};
        }else if(item->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
            auto m=reinterpret_cast<CUpti_ActivityMemcpy6 *>(item);
            out={3,m->correlationId,m->start,m->end,m->deviceId,m->contextId,m->streamId,m->graphId,m->graphNodeId,m->copyKind,m->bytes,0};
        }else if(item->kind==CUPTI_ACTIVITY_KIND_MEMSET){out.api=4;}
        else{error=3;break;}
        events[count++]=out;
    }
    size_t dropped=0;
    if(cuptiActivityGetNumDroppedRecords(ctx,stream,&dropped)!=CUPTI_SUCCESS) error=4;
    if(collect) lost+=dropped;
    std::free(buf);
}
}
extern "C" int initialize() {
    auto rc=cuptiActivityRegisterCallbacks(allocate,records);
    if(rc) return rc;
    for(auto kind:{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_RUNTIME,
                   CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET}){
        if((rc=cuptiActivityEnable(kind))) return rc;
    }
    return 0;
}
extern "C" int mark() {
    if(auto rc=cuptiActivityFlushAll(0)) return rc;
    std::lock_guard<std::mutex> lock(mutex);
    if(collect || error) return -1;
    count=lost=0;collect=true;
    return 0;
}
extern "C" int read_events(Event *dst, size_t capacity, size_t *size, size_t *drops) {
    if(auto rc=cuptiActivityFlushAll(0)) return rc;
    std::lock_guard<std::mutex> lock(mutex);
    if(!collect || count>capacity || error) return -100-error;
    collect=false;
    std::memcpy(dst,events.data(),count*sizeof(Event));
    *size=count;*drops=lost;
    return 0;
}
