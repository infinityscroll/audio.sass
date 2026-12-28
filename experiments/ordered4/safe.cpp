// Standalone driver check of a trusted Ordered4 cubin. Use *no* sanitizer filters.
// Zero queries/keys give uniform weights. Verify every output against the exact
// causal-window mean, every written KV pair and all untouched ring slots.
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>
#define OK(call) do { CUresult r=(call); if (r!=CUDA_SUCCESS) { \
    std::fprintf(stderr,"CUDA error %d at line %d\n",int(r),__LINE__);return 2;} }while(0)
using B=std::uint16_t;
constexpr int H=32,D=64,R=1024,N=4*H*D,Plane=H*R*D;
static B bf(float x) { std::uint32_t u;std::memcpy(&u,&x,4);return B((u+0x7fffu+((u>>16)&1))>>16); }
static int value(int row,int h,int d) { return 1+(row+3*h+5*d)%7; }
int main(int argc,char**argv) {
    if (argc!=3) return 1;
    int policy=!std::strcmp(argv[2],"v1") ? 1 : !std::strcmp(argv[2],"v2") ? 2 :
        !std::strcmp(argv[2],"v3") ? 3 : 0;
    if(!policy) return 1;
    OK(cuInit(0)); CUdevice dev;CUcontext ctx;CUmodule module;
    OK(cuDeviceGet(&dev,0));OK(cuDevicePrimaryCtxRetain(&ctx,dev));OK(cuCtxSetCurrent(ctx));
    OK(cuModuleLoad(&module,argv[1]));
    CUdeviceptr q,k,v,y,cache,pos;
    for(auto p:{&q,&k,&v,&y}) { OK(cuMemAlloc(p,N*sizeof(B))); }
    OK(cuMemAlloc(&cache,2*Plane*sizeof(B))); OK(cuMemAlloc(&pos,4*sizeof(std::int64_t)));
    OK(cuMemsetD16(q,0,N)); OK(cuMemsetD16(k,0,N));
    std::vector<B> fresh(N), got(N), ring(2*Plane), device_ring(2*Plane);
    int cases=0;
    {
        CUfunction stage,merge; CUdeviceptr scratch;
        OK(cuModuleGetFunction(&stage,module,policy==1 ? "score8" : "score16"));
        OK(cuModuleGetFunction(&merge,module,policy==1 ? "value8" : policy==2 ? "value16" : "pipe16"));
        OK(cuMemAlloc(&scratch,12*H*64*4*sizeof(float)));
        for(int n:{0,1,27,28,29,31,59,60,61,62,63,64,156,732,733,748,749,752,1022,1024,45000,524284}) {
            std::int64_t clock[4]={n,n+1,n+2,n+3};
            OK(cuMemcpyHtoD(pos,clock,sizeof(clock)));
            std::fill(ring.begin(),ring.end(),B(0x7fc1));
            for(int j=n>749?n-749:0;j<n+4;j++)for(int h=0;h<H;h++)for(int d=0;d<D;d++) {
                B z=bf(float(value(j,h,d)));
                if(j<n) {int ix=(h*R+j%R)*D+d;ring[ix]=0;ring[Plane+ix]=z;}
                else fresh[((j-n)*H+h)*D+d]=z;
            }
            OK(cuMemcpyHtoD(cache,ring.data(),ring.size()*sizeof(B)));
            OK(cuMemcpyHtoD(v,fresh.data(),N*sizeof(B)));
            void *a[]={&scratch,&q,&k,&v,&cache,&pos}, *b[]={&y,&scratch,&cache,&pos};
            OK(cuLaunchKernel(stage,H*12,1,1,128,1,1,0,nullptr,a,nullptr));
            OK(cuLaunchKernel(merge,H*4,1,1,384,1,1,0,nullptr,b,nullptr));
            OK(cuCtxSynchronize());OK(cuMemcpyDtoH(got.data(),y,N*sizeof(B)));
            OK(cuMemcpyDtoH(device_ring.data(),cache,ring.size()*sizeof(B)));
            for(int i=0;i<4;i++)for(int h=0;h<H;h++)for(int d=0;d<D;d++) {
                int first=(n+i>749)?n+i-749:0;int sum=0;
                for(int j=first;j<=n+i;j++)sum+=value(j,h,d);
                int ix=(i*H+h)*D+d;
                if(got[ix]!=bf(float(sum)*(1.0f/float(n+i-first+1)))) {std::fprintf(stderr,"mean mismatch policy=%d n=%d i=%d h=%d d=%d\n",policy,n,i,h,d);return 3;}
                int off=(h*R+(n+i)%R)*D+d;ring[off]=0;ring[off+Plane]=fresh[ix];
            }
            if(device_ring!=ring) return 4;
            cases++;
        }
        OK(cuMemFree(scratch));
    }
    for(auto ptr:{q,k,v,y,cache,pos}) { OK(cuMemFree(ptr)); }
    OK(cuModuleUnload(module));OK(cuDevicePrimaryCtxRelease(dev));
    std::printf("PASS: %d cases; exact uniform means, complete KV incl untouched slots\n",cases);
    return cases==22?0:5;
}
