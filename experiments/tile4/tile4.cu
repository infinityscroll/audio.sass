// Experimental post-RoPE BF16 attention for four new rows; independent of FA code.
// One warp processes 16 keys *for all four queries*. Adjacent warps cover history,
// not different queries rereading it. No Python lengths or per-tick allocation.
// Stage 1: part<4|8>, grid=(32*parts), block=32*W; Stage 2: finish, 128 x 64.
// The head-major ring is [2,32,1024,64], not the paged external-control layout.
// All vector addresses must be 16-byte aligned. The caller advances positions once
// after all layers and must initialize KV and supply valid absolute positions.

namespace tile4 {
using U = unsigned;
constexpr int H=32, D=64, R=1024, Q=4, Rows=753, Stride=9;
constexpr float Neg=-3.4028234663852886e38f;
constexpr float Log2Scale=0x1.715476p-3f;
struct alignas(16) WarpTile {
    uint4 k[16][Stride];
    uint4 v[16][Stride];
    uint4 q[4][Stride];
};
struct Quad { U x,y,z,w; };
struct Dots { float x,y,z,w; };

__device__ __forceinline__ U sm(void *p) {
    return static_cast<U>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void stage(uint4 *dst, const uint4 *src, int bytes=16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
        "r"(sm(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ Quad matrix(void *p, bool transpose) {
    Quad a;
    if (transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" :
            "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(sm(p)) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :
            "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(sm(p)) : "memory");
    }
    return a;
}
__device__ __forceinline__ void mma(Dots &c, Quad a, U b0, U b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" :
        "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w) :
        "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ U pair(float a,float b) {
    U w;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(w) : "f"(a),"f"(b));
    return w;
}
__device__ __forceinline__ unsigned short narrow(float x) {
    unsigned short r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ bool visible(int newest, int age, int q) {
    return age <= newest && age >= 3-q && age <= 752-q;
}
// Two scores of one query per thread, reduced over the eight lane groups.
__device__ __forceinline__ float2 weights(int newest, int age, int col, float &a, float &b) {
    const bool va=visible(newest,age,col), vb=visible(newest,age+8,col);
    a = va ? a*Log2Scale : Neg;
    b = vb ? b*Log2Scale : Neg;
    float peak=fmaxf(a,b);
    #pragma unroll
    for(int delta=4;delta<=16;delta*=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,delta));
    a=va ? exp2f(a-peak) : 0.f;
    b=vb ? exp2f(b-peak) : 0.f;
    float sum=a+b;
    #pragma unroll
    for(int delta=4;delta<=16;delta*=2) sum+=__shfl_xor_sync(0xffffffffu,sum,delta);
    return make_float2(peak,sum);
}

template<int W> __device__ __forceinline__ void part(
    float *scratch, const uint4 *q, const uint4 *k, const uint4 *v, uint4 *kv, const long long *pos) {
    constexpr int Parts=48/W, Count=H*Parts*Q;
    static_assert(W==4 || W==8, "one warp per sixteen keys");
    __shared__ WarpTile tiles[W];
    __shared__ float2 stats[W][Q];
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, group=lane>>2, t=lane&3;
    const int h=blockIdx.x%H, split=blockIdx.x/H, newest=int(pos[0])+3;
    const int base=(split*W+warp)*16, segment=lane&7, row=lane>>3;
    WarpTile &tile=tiles[warp];
    stage(&tile.q[row][segment], q+(row*H+h)*8+segment);
    #pragma unroll
    for(int j=0;j<16;j+=4) {
        const int r=row+j, age=base+r;
        const U slot=U(newest-age)&(R-1);
        const int dst=(h*R+slot)*8+segment;
        uint4 *kc=kv+dst, *vc=kc+H*R*8;
        // The four current rows come directly from the input, never another
        // CTA's store. No retained historical row aliases a fresh write.
        if (age<4) {
            const int src=((3-age)*H+h)*8+segment;
            const uint4 kk=k[src], vv=v[src];
            tile.k[r][segment]=kk; tile.v[r][segment]=vv;
            *kc=kk; *vc=vv;
        } else {
            const int bytes=(age<=newest && age<Rows) ? 16 : 0;
            stage(&tile.k[r][segment],kc,bytes);
            stage(&tile.v[r][segment],vc,bytes);
        }
    }
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    // K[16,64] @ Q^T[64,8]. Columns 4..7 repeat the real four columns:
    // the smallest BF16 instruction has n=8. No padded key enters softmax.
    Dots s{};
    #pragma unroll
    for(int j=0;j<4;j+=2) {
        Quad b=matrix(&tile.q[lane&3][2*j+(lane>>3)],false);
        Quad a0=matrix(&tile.k[lane&15][2*j+(lane>>4)],false);
        Quad a1=matrix(&tile.k[lane&15][2*j+2+(lane>>4)],false);
        mma(s,a0,b.x,b.y); mma(s,a1,b.z,b.w);
    }
    const int c=2*(t&1);
    float2 lo=weights(newest,base+group,c,s.x,s.z);
    float2 hi=weights(newest,base+group,c+1,s.y,s.w);
    if(group==0 && t<2) {stats[warp][c]=lo;stats[warp][c+1]=hi;}
    // K is dead. Transpose the probability fragment with one LDSM, not a
    // global write. Like FA2 we round the MMA probability operand to BF16;
    // dot products, max, mass, value accumulators and both merges are FP32.
    __syncwarp();
    U *p=reinterpret_cast<U*>(&tile.k[0][0]);
    p[group*4+t]=pair(s.x,s.y); p[(group+8)*4+t]=pair(s.z,s.w);
    __syncwarp();
    U p0,p1;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" :
        "=r"(p0),"=r"(p1) : "r"(sm(p+(lane&15)*4)) : "memory");
    __syncwarp();
    float *partial=reinterpret_cast<float*>(&tile.k[0][0]);
    #pragma unroll
    for(int j=0;j<4;j++) {
        // V^T[16,16] @ P[16,8]. Transpose and exchange the two middle 8x8 tiles.
        Quad a=matrix(&tile.v[(lane&7)+8*(lane>>4)][2*j+((lane>>3)&1)],true);
        Dots z{};mma(z,a,p0,p1);
        if(t<2) {
            const int idx=c*D+16*j+group;
            partial[idx]=z.x; partial[idx+D]=z.y;
            partial[idx+8]=z.z;partial[idx+8+D]=z.w;
        }
    }
    __syncthreads();
    // One partial for each chunk, query, head and channel; no spinning or atomics.
    #pragma unroll
    for (int index=tid;index<Q*D;index+=32*W) {
        const int query=index/D, d=index%D, key=(split*H+h)*Q+query;
        float peak=Neg;
        #pragma unroll
        for (int w=0;w<W;w++) peak=fmaxf(peak,stats[w][query].x);
        float num=0.f, mass=0.f;
        #pragma unroll
        for (int w=0;w<W;w++) {
            const float2 st=stats[w][query];
            const float factor=exp2f(st.x-peak);
            num=fmaf(reinterpret_cast<float*>(&tiles[w].k[0][0])[index],factor,num);
            mass=fmaf(st.y,factor,mass);
        }
        scratch[key*D+d]=num;
        if(!d) reinterpret_cast<float2*>(scratch+Count*D)[key]=make_float2(peak,mass);
    }
}

template<int W> __device__ __forceinline__ void finish(unsigned short *out, const float *scratch) {
    constexpr int Parts=48/W, Count=H*Parts*Q;
    const int h=blockIdx.x%H, i=blockIdx.x/H, d=threadIdx.x;
    const auto *stats=reinterpret_cast<const float2*>(scratch+Count*D);
    float peak=Neg, num=0.f,mass=0.f;
    #pragma unroll
    for (int j=0;j<Parts;j++) peak=fmaxf(peak,stats[(j*H+h)*Q+i].x);
    #pragma unroll
    for (int j=0;j<Parts;j++) {
        const int key=(j*H+h)*Q+i;
        const float2 st=stats[key];const float factor=exp2f(st.x-peak);
        num=fmaf(scratch[key*D+d],factor,num);mass=fmaf(st.y,factor,mass);
    }
    out[(i*H+h)*D+d]=narrow(num*__frcp_rn(mass));
}
} // namespace tile4

#define ENTRY(W) \
extern "C" __global__ __launch_bounds__(32*W) void part##W( \
float *scratch,const uint4 *q,const uint4 *k,const uint4 *v,uint4 *kv,const long long *pos){ \
    tile4::part<W>(scratch,q,k,v,kv,pos); \
} \
extern "C" __global__ __launch_bounds__(64) void finish##W(unsigned short *y,const float *scratch){ \
    tile4::finish<W>(y,scratch); \
}
ENTRY(4)
ENTRY(8)
