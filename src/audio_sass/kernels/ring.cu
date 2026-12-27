// Single-layer fused direct circular attention. This TU has no host half or PTX.
// nvcc -O3 -std=c++17 --cubin -arch=sm_120 ring.cu -o ring.cubin
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

namespace {
using B = __nv_bfloat16;
constexpr unsigned Heads = 32, Dim = 64, Rows = 4, Ring = 1024, Window = 750;
constexpr unsigned Tile = 32, Width = 8, Warps = 8, Threads = Tile * Width;
constexpr unsigned Pitch = Tile * Width + 4; // skew four banks per lane panel
constexpr unsigned Mask = 0xffffffffu;
static_assert(Ring >= Window + Rows - 1 && !(Ring & (Ring - 1)));

// One aligned, vectorized 128-bit transaction per subwarp lane.
struct alignas(16) Pack { B x[Width]; };
static_assert(sizeof(Pack) == 16);

__device__ __forceinline__ float dot(const float (&q)[Width], Pack k) {
    float p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float lo = __fmul_rn(q[j], __bfloat162float(k.x[j]));
        p[j] = fmaf(q[j+4], __bfloat162float(k.x[j+4]), lo);
    }
    float x = (p[0] + p[1]) + (p[2] + p[3]);
#pragma unroll
    for (int d = 4; d; d >>= 1) x += __shfl_xor_sync(Mask, x, d);
    // 1/sqrt(64) * log2(e). All streaming state is FP32 in base 2.
    return x * 0x1.715476p-3f;
}

template<int Unroll>
__device__ __forceinline__ void direct(Pack *out, const Pack *q, const Pack *k,
                                       const Pack *v, Pack *kv, const int64_t *positions) {
    // Adjacent CTAs work on the same head. A CTA owns one query and one head;
    // each eight-lane group owns ages g, g+32, ... across all 64 dimensions.
    const unsigned t = threadIdx.x, lane = t & 7, g = t >> 3;
    const unsigned h = blockIdx.x >> 2, i = blockIdx.x & 3;
    const unsigned pos = static_cast<unsigned>(positions[0]) + i;
    const unsigned query = (i * Heads + h) * 8 + lane;
    Pack *const keys = kv + (h * Ring) * 8 + lane;
    Pack *const vals = keys + Heads * Ring * 8;
    const Pack qv = q[query];
    float qf[Width], a[Width] = {};
#pragma unroll
    for (int j = 0; j < Width; ++j) qf[j] = __bfloat162float(qv.x[j]);
    float m = -FLT_MAX, l = 0.f;
    // All 32 lanes execute each shuffle. Only valid rows participate in the
    // merge, including when fewer than 32 rows of history exist.
#pragma unroll Unroll
    for (unsigned base = 0; base < Window && base <= pos; base += Tile) {
        const unsigned age = g + base;
        const bool valid = age < Window && age <= pos;
        const unsigned slot = (pos - age) & (Ring-1);
        Pack pk = qv, pv = qv; // inactive groups still execute vector arithmetic
        if (age <= i) {
            // Never read a row that another CTA is writing. All fresh keys
            // and values come from input; age zero is its sole slot writer.
            const unsigned fresh = ((i - age) * Heads + h) * 8 + lane;
            pk = k[fresh]; pv = v[fresh];
            if (!age) { keys[slot * 8] = pk; vals[slot * 8] = pv; }
        } else if (valid) {
            pk = keys[slot * 8]; pv = vals[slot * 8];
        }
        float s = dot(qf, pk);
        if (!valid) s = -FLT_MAX;
        const float next = fmaxf(m, s);
        const float alpha = exp2f(m - next);
        const float beta = valid ? exp2f(s - next) : 0.f;
        l = fmaf(l, alpha, beta);
#pragma unroll
        for (int j = 0; j < Width; ++j) {
            a[j] = fmaf(__bfloat162float(pv.x[j]), beta, __fmul_rn(a[j], alpha));
        }
        m = next;
    }
    // Transpose 32 subwarp summaries. The skew gives 32 distinct banks on
    // both the eight-lane write and the full-warp read of each component.
    __shared__ float smem[8 * Pitch + 2 * Tile];
    float *const peaks = smem + 8 * Pitch;
    float *const sums = peaks + Tile;
    if (!lane) { peaks[g] = m; sums[g] = l; }
#pragma unroll
    for (int j = 0; j < Width; ++j) smem[lane * Pitch + j * Tile + g] = a[j];
    __syncthreads();
    const unsigned warp = t / 32, r = t % 32;
    const float peak = peaks[r];
    float maximum = peak;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(Mask, maximum, d));
    const float weight = exp2f(peak - maximum);
    float total = sums[r] * weight;
#pragma unroll
    for (int j = 0; j < Width; ++j) a[j] = smem[warp * Pitch + j * Tile + r] * weight;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        total += __shfl_xor_sync(Mask, total, d);
#pragma unroll
        for (int j = 0; j < Width; ++j) a[j] += __shfl_xor_sync(Mask, a[j], d);
    }
    if (!r) {
        Pack z;
        const float inv = __fdividef(1.f, total);
#pragma unroll
        for (int j = 0; j < Width; ++j) z.x[j] = __float2bfloat16_rn(a[j] * inv);
        out[(i * Heads + h) * 8 + warp] = z;
    }
}
} // namespace

// Common driver ABI for the C++ and the independently assembled SM120 entries.
extern "C" __global__ __launch_bounds__(Threads)
void audio_sass_cuda(Pack *y, const Pack *q, const Pack *k, const Pack *v, Pack *kv,
                     const int64_t *positions) {
    direct<1>(y, q, k, v, kv, positions);
}
extern "C" __global__ __launch_bounds__(Threads)
void audio_sass_cuda2(Pack *y, const Pack *q, const Pack *k, const Pack *v, Pack *kv,
                      const int64_t *positions) {
    direct<2>(y, q, k, v, kv, positions);
}
