// SM120, BF16, four post-RoPE queries, chronological 64-key softmax tiles.
// Two launches on one stream. Both read (but never increment) the shared clock.
// The producer writes all current K and V; no CTA reads another CTA's writes.
// The consumer sees the appended ring after the producer kernel completes.
// Q/K/V/output: [4,32,64]. KV: [2,32,1024,64]. All vectors 16-byte aligned.
// Scores: [32,12,4,32,2] FP32. Ignore tiles beyond ceil((min(n,749)+4)/64).
namespace ordered4 {
using U = unsigned;
using BF = unsigned short;
constexpr int H=32, R=1024, D=64, T=12;
constexpr U Mask=0xffffffffu;
struct Fragment { U x,y,z,w; };
struct Acc { float x,y,z,w; };

__device__ __forceinline__ void copy(uint4 *dst, const uint4 *src, int bytes=16) {
    U p=static_cast<U>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(p), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
template<bool Transpose> __device__ __forceinline__ Fragment matrix(const uint4 *src) {
    Fragment a;
    U p=static_cast<U>(__cvta_generic_to_shared(src));
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" :
            "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(p) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :
            "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(p) : "memory");
    return a;
}
__device__ __forceinline__ void step8(Acc &c, U a, U b, U p) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" :
        "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w) : "r"(a),"r"(b),"r"(p));
}
template<bool Wide> __device__ __forceinline__ void step(Acc &c, Fragment a, U p, U q) {
    if constexpr (Wide)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" :
            "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w) :
            "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(p),"r"(q));
    else {step8(c,a.x,a.y,p);step8(c,a.z,a.w,q);}
}
__device__ __forceinline__ U pair(float x, float y) {
    U result;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(result) : "f"(x),"f"(y));
    return result;
}
__device__ __forceinline__ BF narrow(float x) {
    BF y;asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(y) : "f"(x));return y;
}
__device__ __forceinline__ float score(float x, int column, int last) {
    if(unsigned(last-column)>749u) return __int_as_float(0xff800000);
    return __fmul_rn(__fmul_rn(x,0.125f),0x1.715476p+0f);
}

// Four warps own disjoint columns of one 64-key tile. Lane 4*g+t consumes
// Q[t]. Its adjacent keys are (32*(g/4) + 2*(g%4) + 8*warp) + {0,1}.
// Duplicate each of the four queries in N=8 to leave just one query per lane.
template<bool Wide> __device__ __forceinline__ void scores(
    float2 *logits, const uint4 *q, const uint4 *k, const uint4 *v,
    uint4 *kv, const long long *clock) {
    __shared__ uint4 panel[4][16][9];
    int lane=threadIdx.x&31, w=threadIdx.x>>5, g=lane>>2, t=lane&3;
    int h=blockIdx.x%H, b=blockIdx.x/H, n=int(clock[0]);
    int past=min(n,749), first=n-past, start=64*b;
    if(start>=past+4) return;
    auto &keys=panel[w];
    const int seg=lane&7, row=lane>>3;
    // Each half-warp group loads one whole row. The shared permutation puts
    // the keys for a single MMA onto consecutive matrix rows, bank-skewed.
    #pragma unroll
    for(int j=0;j<4;++j) {
        int r=4*j+row;
        int col=start+8*w+32*(r>>3)+(r&7);
        int dest=((r>>3)*4+((r>>1)&3))+8*(r&1);
        int i=(h*R+((first+col)&(R-1)))*8+seg;
        if(unsigned(col-past)<4u) {
            int src=((col-past)*H+h)*8+seg;
            uint4 a=k[src];
            keys[dest][seg]=a;
            kv[i]=a;kv[i+H*R*8]=v[src];
        } else {
            copy(&keys[dest][seg],kv+i,col<past?16:0);
        }
    }
    commit();
    const U *query=reinterpret_cast<const U*>(q)+((g>>1)*H+h)*32+t;
    U qb[8];
    #pragma unroll
    for(int j=0;j<8;++j) qb[j]=query[4*j];
    wait();__syncwarp();
    Acc s{};
    #pragma unroll
    for(int j=0;j<8;j+=2) {
        Fragment a=matrix<false>(&keys[lane&15][j+(lane>>4)]);
        step<Wide>(s,a,qb[j],qb[j+1]);
    }
    int col=start+8*w+32*(g>>2)+2*(g&3);
    logits[((h*T+b)*4+w)*32+lane]=make_float2(score(s.x,col,past+t),score(s.z,col+1,past+t));
}

// One 16-channel slice of a head. Parallelize the 12 independent row maxima
// and prefix-max search, NOT the rounded running denominator or value sum.
struct Shared {
    uint4 value[T][8][2][8]; // [tile][k/8][channel/8][k%8]
    U prob[T][4][32];        // BF16 pairs in the score-producer layout
    float peak[T][4];
    float factor[T][4];
    float half[T][2][4];
};

template<bool Wide,int Unroll> __device__ __forceinline__ void accumulate(
    const Shared &a,BF *z,int blocks,int len,int lane,int t,int g) {
    float sum=0.f;
    Acc c{};
    #pragma unroll Unroll
    for(int b=0;b<(Unroll==T ? T : blocks);b++) {
        float f=a.factor[b][t];
        sum=__fmul_rn(sum,f);
        sum=__fadd_rn(sum,a.half[b][0][t]);
        sum=__fadd_rn(sum,a.half[b][1][t]);
        c.x=__fmul_rn(c.x,f);c.z=__fmul_rn(c.z,f);
        // Four k8 steps per physical 32-row stage. At the tail, the
        // final 32-row stage may be absent. This is not a per-query bound.
        #pragma unroll
        for(int j=0;j<8;j+=2) {
            if(Unroll==T || j<4 || b*64+32<len) {
                int col=16*(j>>2)+4*t+(g>>1);
                U p0=a.prob[b][j&3][col], p1=a.prob[b][(j&3)+1][col];
                Fragment v=matrix<true>(&a.value[b][j+(lane>>4)][(lane>>3)&1][lane&7]);
                step<Wide>(c,v,p0,p1);
            }
        }
    }
    float inv=__frcp_rn(sum);
    z[0]=narrow(__fmul_rn(c.x,inv));z[8]=narrow(__fmul_rn(c.z,inv));
}

template<bool Wide,bool Pipeline=false> __device__ __forceinline__ void values(
    BF *out, const float2 *logits, const uint4 *kv, const long long *clock) {
    __shared__ Shared a;
    const int lane=threadIdx.x&31, w=threadIdx.x>>5, g=lane>>2, t=lane&3;
    const int h=blockIdx.x/4, d=blockIdx.x%4, n=int(clock[0]);
    const int m=min(n,749), first=n-m, len=m+4;
    const int blocks=(len+63)>>6;
    const float neg=__int_as_float(0xff800000);
    float peak=neg;
    float2 p[4];
    if(w<blocks) {
        #pragma unroll
        for(int i=0;i<4;i++) {
            int col=64*w+i*16+(lane>>1);
            int slot=(first+col)&(R-1);
            copy(&a.value[w][i*2+(lane>>4)][lane&1][(lane>>1)&7],
                 kv+((H+h)*R+slot)*8+2*d+(lane&1),col<len?16:0);
        }
        commit();
        #pragma unroll
        for(int j=0;j<4;++j) {
            p[j]=logits[((h*T+w)*4+j)*32+lane];
            peak=fmaxf(peak,fmaxf(p[j].x,p[j].y));
        }
        #pragma unroll
        for(int i=4;i<=16;i*=2) peak=fmaxf(peak,__shfl_xor_sync(Mask,peak,i));
    }
    if(g==0) a.peak[w][t]=peak;
    __syncthreads();
    if(w<blocks) {
        // Every warp can independently recover both maxima of its update.
        float old=neg;
        #pragma unroll
        for(int j=0;j<T-1;j++) old=fmaxf(old,(j<w)?a.peak[j][t]:neg);
        peak=fmaxf(peak,old);
        if(g==0) a.factor[w][t]=(w && old<peak)?exp2f(old-peak):1.f;
        // The 32-column half is summed in the original lane order. Pack only
        // the PV operand; the mass and the previous-tile rescale stay FP32.
        float s=0.f;
        #pragma unroll
        for(int j=0;j<4;j++) {
            float x=exp2f(p[j].x-peak), y=exp2f(p[j].y-peak);
            s=__fadd_rn(__fadd_rn(s,x),y);
            a.prob[w][j][lane]=pair(x,y);
        }
        s=__fadd_rn(s,__shfl_xor_sync(Mask,s,4));
        s=__fadd_rn(s,__shfl_xor_sync(Mask,s,8));
        if((g&3)==0) a.half[w][g>>2][t]=s;
        wait();
    }
    __syncthreads();
    if(w!=0) return;
    // One warp carries the actual FP32 accumulators through all tiles. The
    // transposed product V^T @ P^T feeds C into each MMA (not a split sum).
    BF *dst=out+(t*H+h)*D+d*16+g;
    if constexpr (Pipeline) {
        // Specialize the saturated case: all 12 physical tiles include a
        // second V half. Expose independent shared loads to the scheduler.
        if(len>736) {
            accumulate<Wide,T>(a,dst,blocks,len,lane,t,g);
            return;
        }
    }
    accumulate<Wide,1>(a,dst,blocks,len,lane,t,g);
}
} // namespace ordered4

#define EMIT(N,WIDE) \
extern "C" __global__ __launch_bounds__(128) void score##N( \
    float2 *s,const uint4 *q,const uint4 *k,const uint4 *v,uint4 *kv,const long long *p){ \
    ordered4::scores<WIDE>(s,q,k,v,kv,p); \
} \
extern "C" __global__ __launch_bounds__(384) void value##N( \
    unsigned short *out,const float2 *s,const uint4 *kv,const long long *p){ \
    ordered4::values<WIDE>(out,s,kv,p); \
}
EMIT(8,false)
EMIT(16,true)
extern "C" __global__ __launch_bounds__(384) void pipe16(
    unsigned short *out,const float2 *s,const uint4 *kv,const long long *p){
    ordered4::values<true,true>(out,s,kv,p);
}
