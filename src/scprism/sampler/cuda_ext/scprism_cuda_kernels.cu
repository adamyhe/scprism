// Single-launch warp-parallel CUDA kernels for scprism (Gibbs + InstaPrism).
//
// Supports both float32 (full FP32 throughput on consumer GPUs) and float64
// (exact IEEE-754 parity on Volta/Ampere/Hopper/Blackwell or environments where
// Triton is unavailable). Compiles either as a PyTorch C++ extension
// (-DSCPRISM_WITH_TORCH via torch.utils.cpp_extension) or as a standalone
// shared library loaded via ctypes with raw torch.Tensor.data_ptr() pointers.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#ifdef SCPRISM_WITH_TORCH
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#endif

namespace scprism_cuda {

constexpr int BLOCK_SIZE = 256;
constexpr double INV_2_53 = 1.0 / 9007199254740992.0;
constexpr float INV_2_32_F = 2.3283064365386963e-10f;

__device__ __forceinline__ double warp_reduce_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t* state) {
    *state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct Xoshiro256PP {
    uint64_t s0, s1, s2, s3;
    bool has_spare;
    double spare;

    __device__ __forceinline__ void seed(uint64_t seed_val) {
        uint64_t sm = seed_val;
        s0 = splitmix64(&sm);
        s1 = splitmix64(&sm);
        s2 = splitmix64(&sm);
        s3 = splitmix64(&sm);
        has_spare = false;
        spare = 0.0;
    }

    __device__ __forceinline__ uint64_t next_u64() {
        const uint64_t res = rotl64(s0 + s3, 23) + s0;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = rotl64(s3, 45);
        return res;
    }

    __device__ __forceinline__ double u01() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * INV_2_53;
    }

    __device__ __forceinline__ float u01_f32() {
        // 32-bit uniform strictly in (0, 1) with ~2^-32 resolution near 0.
        uint32_t hi = static_cast<uint32_t>(next_u64() >> 32);
        return (static_cast<float>(hi) + 0.5f) * INV_2_32_F;
    }

    __device__ __forceinline__ double next_normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = u01();
        double u2 = u01();
        double r = sqrt(-2.0 * log(u1));
        double theta = 6.283185307179586476925286766559 * u2;
        spare = r * sin(theta);
        has_spare = true;
        return r * cos(theta);
    }

    __device__ double next_log_gamma(double shape) {
        if (shape <= 0.0) return -INFINITY;
        bool small_a = shape < 1.0;
        double aa = small_a ? (shape + 1.0) : shape;
        double d = aa - (1.0 / 3.0);
        double c = 1.0 / sqrt(9.0 * d);
        double out = 0.0;
        for (;;) {
            double x = next_normal();
            double y = c * x;
            double one_plus_y = 1.0 + y;
            if (one_plus_y <= 0.0) continue;
            double v = one_plus_y * one_plus_y * one_plus_y;
            double u = u01();
            double x2 = x * x;
            if (u < 1.0 - 0.0331 * x2 * x2) {
                out = d * v;
                break;
            }
            double rhs;
            if (fabs(y) < 0.05) {
                double y2 = y * y;
                rhs = d * (y2 * y2) *
                      (-0.75 + y * (0.6 + y * (-0.5 + y * (3.0 / 7.0 - 0.375 * y))));
            } else {
                rhs = 0.5 * x2 + d * (1.0 - v + log(v));
            }
            if (log(u) < rhs) {
                out = d * v;
                break;
            }
        }
        double lg = log(out);
        if (small_a) {
            double ub = u01();
            lg += log(ub) / shape;
        }
        return lg;
    }
};

// ============================================================================
// Binomial & Poisson samplers (FP64 exact + pure-FP32 fast paths)
// ============================================================================

__device__ __forceinline__ float stirling_tail_f32(float k) {
    if (k < 10.0f) {
        int ki = static_cast<int>(k);
        constexpr float tbl[10] = {
            0.0810614667953272f,
            0.0413406959554092f,
            0.0276779256849983f,
            0.02079067210376509f,
            0.0166446911898211f,
            0.0138761288230707f,
            0.0118967099458917f,
            0.0104112652619720f,
            0.00925546218271273f,
            0.00833056343336287f,
        };
        return tbl[ki < 0 ? 0 : ki];
    }
    float kp1 = k + 1.0f;
    float kp1sq = kp1 * kp1;
    return (1.0f / 12.0f - (1.0f / 360.0f - (1.0f / 1260.0f) / kp1sq) / kp1sq) / kp1;
}

__device__ int64_t sample_binomial_f64(Xoshiro256PP& rng, int64_t n, double p) {
    if (n <= 0 || p <= 0.0) return 0;
    if (p >= 1.0) return n;
    bool flipped = p > 0.5;
    double pp = flipped ? (1.0 - p) : p;
    int64_t k_out = 0;
    if (n == 1) {
        k_out = (rng.u01() < pp) ? 1 : 0;
    } else {
        double dn = static_cast<double>(n);
        double mu = dn * pp;
        if (mu < 10.0) {
            double u = rng.u01();
            if (u < mu) {
                double x = dn * log1p(-pp);
                double pk = exp(x);
                double p_gt0 = (x > -1e-2)
                                   ? (-x * (1.0 + x * (0.5 + x * (1.0 / 6.0))))
                                   : (1.0 - pk);
                if (u < p_gt0) {
                    double r = pp / (1.0 - pp);
                    pk *= dn * r;
                    if (u < pk || n == 1) {
                        k_out = 1;
                    } else {
                        u -= pk;
                        int64_t k = 2;
                        int64_t kmax = (n < 110) ? n : 110;
                        while (k < kmax) {
                            pk *= (dn - static_cast<double>(k) + 1.0) * r / static_cast<double>(k);
                            if (u < pk || pk <= 0.0) {
                                break;
                            }
                            u -= pk;
                            k += 1;
                        }
                        k_out = k;
                    }
                }
            }
        } else {
            double q = 1.0 - pp;
            double spq = sqrt(dn * pp * q);
            double b = 1.15 + 2.53 * spq;
            double a = -0.0873 + 0.0248 * b + 0.01 * pp;
            double c = mu + 0.5;
            double vr = 0.92 - 4.2 / b;
            double alpha = (2.83 + 5.1 / b) * spq;
            double lpq = log(pp / q);
            double m = floor((dn + 1.0) * pp);
            double h = lgamma(m + 1.0) + lgamma(dn - m + 1.0);
            double u_rv = 0.86 * vr;

            for (;;) {
                double v = rng.u01();
                if (v <= u_rv) {
                    double u = v / vr - 0.43;
                    double kf = floor((2.0 * a / (0.5 - fabs(u)) + b) * u + c);
                    if (kf >= 0.0 && kf <= dn) {
                        k_out = static_cast<int64_t>(kf);
                        break;
                    }
                    continue;
                }
                double u;
                if (v >= vr) {
                    u = rng.u01() - 0.5;
                } else {
                    u = v / vr - 0.93;
                    u = ((u < 0.0) ? -0.5 : 0.5) - u;
                    v = rng.u01() * vr;
                }
                double us = 0.5 - fabs(u);
                double kf = floor((2.0 * a / us + b) * u + c);
                if (kf < 0.0 || kf > dn) continue;
                double v_scaled = v * alpha / (a / (us * us) + b);
                double km = fabs(kf - m);
                if (km <= 15.0) {
                    double f = 1.0;
                    if (m < kf) {
                        for (double j = m + 1.0; j <= kf; j += 1.0) {
                            f *= (dn - j + 1.0) * pp / (j * q);
                        }
                    } else if (m > kf) {
                        for (double j = kf + 1.0; j <= m; j += 1.0) {
                            f *= (j * q) / ((dn - j + 1.0) * pp);
                        }
                    }
                    if (v_scaled <= f) {
                        k_out = static_cast<int64_t>(kf);
                        break;
                    }
                    continue;
                }
                double rhs = h - lgamma(kf + 1.0) - lgamma(dn - kf + 1.0) + (kf - m) * lpq;
                if (log(v_scaled) <= rhs) {
                    k_out = static_cast<int64_t>(kf);
                    break;
                }
            }
        }
    }
    return flipped ? (n - k_out) : k_out;
}

__device__ int64_t sample_binomial_f32(Xoshiro256PP& rng, int64_t n, float p) {
    if (n <= 0 || p <= 0.0f) return 0;
    if (p >= 1.0f) return n;
    bool flipped = p > 0.5f;
    float pp = flipped ? (1.0f - p) : p;
    int64_t k_out = 0;
    if (n == 1) {
        k_out = (rng.u01_f32() < pp) ? 1 : 0;
    } else {
        float dn = static_cast<float>(n);
        float mu = dn * pp;
        if (mu < 10.0f) {
            float u = rng.u01_f32();
            if (u < mu) {
                float x = dn * log1pf(-pp);
                float pk = expf(x);
                float p_gt0 = (x > -1e-2f)
                                  ? (-x * (1.0f + x * (0.5f + x * (1.0f / 6.0f))))
                                  : (1.0f - pk);
                if (u < p_gt0) {
                    float r = pp / (1.0f - pp);
                    pk *= dn * r;
                    if (u < pk || n == 1) {
                        k_out = 1;
                    } else {
                        u -= pk;
                        int64_t k = 2;
                        int64_t kmax = (n < 110) ? n : 110;
                        while (k < kmax) {
                            pk *= (dn - static_cast<float>(k) + 1.0f) * r / static_cast<float>(k);
                            if (u < pk || pk <= 0.0f) break;
                            u -= pk;
                            k += 1;
                        }
                        k_out = k;
                    }
                }
            }
        } else {
            float q = 1.0f - pp;
            float spq = sqrtf(dn * pp * q);
            float b = 1.15f + 2.53f * spq;
            float a = -0.0873f + 0.0248f * b + 0.01f * pp;
            float c = mu + 0.5f;
            float vr = 0.92f - 4.2f / b;
            float r = pp / q;
            float alpha = (2.83f + 5.1f / b) * spq;
            float m = floorf((dn + 1.0f) * pp);
            float nm1 = dn - m + 1.0f;
            float btrs_const = (m + 0.5f) * logf((m + 1.0f) / (r * nm1)) +
                               stirling_tail_f32(m) + stirling_tail_f32(dn - m);
            for (;;) {
                float U = rng.u01_f32() - 0.5f;
                float V = rng.u01_f32();
                float us = 0.5f - fabsf(U);
                float kf = floorf((2.0f * a / us + b) * U + c);
                if (kf < 0.0f || kf > dn) continue;
                if (us >= 0.07f && V <= vr) {
                    k_out = static_cast<int64_t>(kf);
                    break;
                }
                float lv = logf((V * alpha) / (a / (us * us) + b));
                float ub = btrs_const +
                           (dn + 1.0f) * logf(nm1 / (dn - kf + 1.0f)) +
                           (kf + 0.5f) * logf((r * (dn - kf + 1.0f)) / (kf + 1.0f)) -
                           stirling_tail_f32(kf) - stirling_tail_f32(dn - kf);
                if (lv <= ub) {
                    k_out = static_cast<int64_t>(kf);
                    break;
                }
            }
        }
    }
    return flipped ? (n - k_out) : k_out;
}

__device__ int64_t sample_poisson_f64(Xoshiro256PP& rng, double lam) {
    if (lam <= 0.0) return 0;
    if (lam < 10.0) {
        double u = rng.u01();
        if (u >= lam) return 0;
        double pk = exp(-lam);
        double p_gt0 = (lam < 1e-2)
                           ? (lam * (1.0 - lam * (0.5 - lam * (1.0 / 6.0))))
                           : (1.0 - pk);
        if (u >= p_gt0) return 0;
        pk *= lam;
        if (u < pk) return 1;
        u -= pk;
        int64_t k = 2;
        while (k < 110) {
            pk *= lam / static_cast<double>(k);
            if (u < pk || pk <= 0.0) break;
            u -= pk;
            k += 1;
        }
        return k;
    }
    if (lam >= 1e9) {
        double v = lam + sqrt(lam) * rng.next_normal();
        return (v <= 0.0) ? 0 : static_cast<int64_t>(llround(v));
    }
    double slam = sqrt(lam);
    double loglam = log(lam);
    double b = 0.931 + 2.53 * slam;
    double a = -0.059 + 0.02483 * b;
    double invalpha = 1.1239 + 1.1328 / (b - 3.4);
    double vr = 0.9277 - 3.6224 / (b - 2.0);
    for (;;) {
        double u = rng.u01() - 0.5;
        double v = rng.u01();
        double us = 0.5 - fabs(u);
        double kf = floor((2.0 * a / us + b) * u + lam + 0.43);
        if (kf < 0.0) continue;
        if (us >= 0.07 && v <= vr) return static_cast<int64_t>(kf);
        if (us < 0.013 && v > us) continue;
        if (log(v * invalpha / (a / (us * us) + b)) <=
            -lam + kf * loglam - lgamma(kf + 1.0)) {
            return static_cast<int64_t>(kf);
        }
    }
}

__device__ int64_t sample_poisson_f32(Xoshiro256PP& rng, float lam) {
    if (lam <= 0.0f) return 0;
    if (lam < 10.0f) {
        float u = rng.u01_f32();
        if (u >= lam) return 0;
        float pk = expf(-lam);
        float p_gt0 = (lam < 1e-2f)
                          ? (lam * (1.0f - lam * (0.5f - lam * (1.0f / 6.0f))))
                          : (1.0f - pk);
        if (u >= p_gt0) return 0;
        pk *= lam;
        if (u < pk) return 1;
        u -= pk;
        int64_t k = 2;
        while (k < 110) {
            pk *= lam / static_cast<float>(k);
            if (u < pk || pk <= 0.0f) break;
            u -= pk;
            k += 1;
        }
        return k;
    }
    if (lam >= 1e9f) {
        double v = static_cast<double>(lam) + sqrt(static_cast<double>(lam)) * rng.next_normal();
        return (v <= 0.0) ? 0 : static_cast<int64_t>(llround(v));
    }
    float slam = sqrtf(lam);
    float b = 0.931f + 2.53f * slam;
    float a = -0.059f + 0.02483f * b;
    float invalpha = 1.1239f + 1.1328f / (b - 3.4f);
    float vr = 0.9277f - 3.6224f / (b - 2.0f);
    float half_log_2pi_lam = 0.5f * (1.8378770664093453f + logf(lam));
    for (;;) {
        float U = rng.u01_f32() - 0.5f;
        float V = rng.u01_f32();
        float us = 0.5f - fabsf(U);
        float kf = floorf((2.0f * a / us + b) * U + lam + 0.43f);
        if (kf < 0.0f || us <= 0.0f) continue;
        if (us < 0.013f && V > us) continue;
        if (us >= 0.07f && V <= vr) return static_cast<int64_t>(kf);
        float lhs = logf((V * invalpha) / (a / (us * us) + b));
        float kp1 = kf + 1.0f;
        float d = kp1 - lam;
        float t = d / lam;
        float log_ratio;
        float main_term;
        if (fabsf(t) < 0.15f) {
            log_ratio = log1pf(t);
            main_term = -d * t *
                        (0.5f + t * (-1.0f / 6.0f +
                                     t * (1.0f / 12.0f +
                                          t * (-1.0f / 20.0f +
                                               t * (1.0f / 30.0f - t / 42.0f)))));
        } else {
            log_ratio = logf(kp1 / lam);
            main_term = d - kp1 * log_ratio;
        }
        float rhs = main_term + 0.5f * log_ratio - half_log_2pi_lam - stirling_tail_f32(kf);
        if (lhs <= rhs) return static_cast<int64_t>(kf);
    }
}

template <typename T>
__device__ __forceinline__ int64_t sample_binomial_t(Xoshiro256PP& rng, int64_t n, T p);

template <>
__device__ __forceinline__ int64_t sample_binomial_t<double>(Xoshiro256PP& rng, int64_t n, double p) {
    return sample_binomial_f64(rng, n, p);
}

template <>
__device__ __forceinline__ int64_t sample_binomial_t<float>(Xoshiro256PP& rng, int64_t n, float p) {
    return sample_binomial_f32(rng, n, p);
}

template <typename T>
__device__ __forceinline__ int64_t sample_poisson_t(Xoshiro256PP& rng, T lam);

template <>
__device__ __forceinline__ int64_t sample_poisson_t<double>(Xoshiro256PP& rng, double lam) {
    return sample_poisson_f64(rng, lam);
}

template <>
__device__ __forceinline__ int64_t sample_poisson_t<float>(Xoshiro256PP& rng, float lam) {
    return sample_poisson_f32(rng, lam);
}

// ============================================================================
// 1. Single-launch Fused Gibbs Kernel (Shared Reference)
//    z_mode: 0 = theta-only, 1 = (N, G, M_out) f64, 2 = (G, M_out) f64 Z_gt
//    sampler: 0 = exact multinomial, 1 = independent Poisson
// ============================================================================
template <typename T>
__global__ void gibbs_shared_kernel(
    const T* __restrict__ x_ng,
    const T* __restrict__ phi_kg,
    const int32_t* __restrict__ col_map,
    const T* __restrict__ theta_fixed_nk,
    const uint8_t* __restrict__ fixed_mask,
    const T* __restrict__ theta_init_nk,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_cnt,
    int32_t m_out,
    int32_t z_mode,
    int32_t sampler,
    int32_t max_iter,
    int32_t burn_in,
    int32_t thinning,
    double inv_ret,
    double alpha,
    uint64_t base_seed,
    int32_t compute_elbo,
    double* __restrict__ out_z,
    double* __restrict__ out_theta_nk,
    double* __restrict__ out_theta_cv_nk,
    double* __restrict__ out_elbo
) {
    const int n = blockIdx.x;
    if (n >= n_samples) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const bool conditional = (theta_fixed_nk != nullptr && fixed_mask != nullptr);

    extern __shared__ double smem[];
    double* s_theta = smem;
    double* s_znk = smem + k_cnt;
    double* s_sum = smem + 2 * k_cnt;
    double* s_sum2 = smem + 3 * k_cnt;
    int32_t* s_order = reinterpret_cast<int32_t*>(smem + 4 * k_cnt);
    __shared__ double s_tau;
    __shared__ int s_n_free;
    __shared__ double s_lfact;
    __shared__ double s_elbo_acc;

    uint64_t sample_mix = base_seed ^ (static_cast<uint64_t>(n + 1) * 0x9e3779b97f4a7c15ULL);
    Xoshiro256PP rng;
    rng.seed(sample_mix ^ (static_cast<uint64_t>(tid + 1) * 0xbf58476d1ce4e5b9ULL));

    Xoshiro256PP rng_theta;
    if (tid == 0) {
        rng_theta.seed(sample_mix ^ 0x94d049bb133111ebULL);
        s_elbo_acc = 0.0;
        if (conditional) {
            const T* tf = theta_fixed_nk + static_cast<size_t>(n) * k_cnt;
            const T* ti = (theta_init_nk != nullptr)
                              ? (theta_init_nk + static_cast<size_t>(n) * k_cnt)
                              : nullptr;
            double fixed_sum = 0.0;
            int nf = 0;
            for (int k = 0; k < k_cnt; ++k) {
                if (fixed_mask[k]) fixed_sum += static_cast<double>(tf[k]);
                else nf += 1;
            }
            double tau = 1.0 - fixed_sum;
            if (tau < 0.0) tau = 0.0;
            s_tau = tau;
            s_n_free = nf;
            double init_free = (nf > 0) ? (tau / static_cast<double>(nf)) : 0.0;
            for (int k = 0; k < k_cnt; ++k) {
                if (fixed_mask[k]) {
                    s_theta[k] = static_cast<double>(tf[k]);
                } else {
                    s_theta[k] = (ti != nullptr) ? static_cast<double>(ti[k]) : init_free;
                }
                s_sum[k] = 0.0;
                s_sum2[k] = 0.0;
                s_order[k] = k;
            }
        } else {
            const T* ti = (theta_init_nk != nullptr)
                              ? (theta_init_nk + static_cast<size_t>(n) * k_cnt)
                              : nullptr;
            s_tau = 1.0;
            s_n_free = k_cnt;
            double inv_k = 1.0 / static_cast<double>(k_cnt);
            for (int k = 0; k < k_cnt; ++k) {
                s_theta[k] = (ti != nullptr) ? static_cast<double>(ti[k]) : inv_k;
                s_sum[k] = 0.0;
                s_sum2[k] = 0.0;
                s_order[k] = k;
            }
        }
    }
    __syncthreads();

    const T* x_row = x_ng + static_cast<size_t>(n) * g_cnt;
    const int g_padded = ((g_cnt + blockDim.x - 1) / blockDim.x) * blockDim.x;
    const bool do_elbo = (compute_elbo != 0) && (sampler == 0);
    int n_ret_seen = 0;

    for (int iter = 0; iter < max_iter; ++iter) {
        bool retain = (iter >= burn_in) && (((iter - burn_in) % thinning) == 0);
        for (int k = tid; k < k_cnt; k += blockDim.x) {
            s_znk[k] = 0.0;
        }
        if (tid == 0) {
            s_lfact = 0.0;
            if (sampler == 0) {
                for (int i = 1; i < k_cnt; ++i) {
                    int32_t key_k = s_order[i];
                    double key_v = s_theta[key_k];
                    int j = i - 1;
                    while (j >= 0 && s_theta[s_order[j]] < key_v) {
                        s_order[j + 1] = s_order[j];
                        j -= 1;
                    }
                    s_order[j + 1] = key_k;
                }
            }
        }
        __syncthreads();

        double local_lfact = 0.0;

        for (int g_base = 0; g_base < g_padded; g_base += blockDim.x) {
            int g = g_base + tid;
            double x_raw = (g < g_cnt) ? static_cast<double>(x_row[g]) : 0.0;
            int64_t x_int = (x_raw > 0.0) ? static_cast<int64_t>(llround(x_raw)) : 0;
            T denom = static_cast<T>(0);
            if (x_int > 0) {
                for (int k = 0; k < k_cnt; ++k) {
                    denom += phi_kg[static_cast<size_t>(k) * g_cnt + g] *
                             static_cast<T>(s_theta[k]);
                }
            }
            bool active = (x_int > 0) && (denom > static_cast<T>(0));

            if (sampler == 0) {
                int64_t rem_n = active ? x_int : 0;
                T rem_p = active ? denom : static_cast<T>(0);
                for (int idx = 0; idx < k_cnt; ++idx) {
                    int k = s_order[idx];
                    int64_t zk = 0;
                    if (rem_n > 0) {
                        if (idx == k_cnt - 1) {
                            zk = rem_n;
                            rem_n = 0;
                        } else {
                            T w = phi_kg[static_cast<size_t>(k) * g_cnt + g] *
                                  static_cast<T>(s_theta[k]);
                            if (w > static_cast<T>(0)) {
                                T p = (w >= rem_p) ? static_cast<T>(1) : (w / rem_p);
                                zk = sample_binomial_t<T>(rng, rem_n, p);
                                rem_n -= zk;
                                rem_p -= w;
                                if (rem_p < static_cast<T>(0)) rem_p = static_cast<T>(0);
                            }
                        }
                    }
                    double dzk = static_cast<double>(zk);
                    double wsum = warp_reduce_sum(dzk);
                    if (lane == 0 && wsum != 0.0) {
                        atomicAdd(&s_znk[k], wsum);
                    }
                    if (retain && zk > 0) {
                        if (do_elbo && zk > 1) {
                            local_lfact += lgamma(dzk + 1.0);
                        }
                        if (z_mode == 1) {
                            int m = (col_map != nullptr) ? col_map[k] : k;
                            out_z[(static_cast<size_t>(n) * g_cnt + g) * m_out + m] +=
                                dzk * inv_ret;
                        } else if (z_mode == 2) {
                            int m = (col_map != nullptr) ? col_map[k] : k;
                            atomicAdd(&out_z[static_cast<size_t>(g) * m_out + m], dzk * inv_ret);
                        }
                    }
                }
            } else {
                T scale = active ? (static_cast<T>(x_raw) / denom) : static_cast<T>(0);
                for (int k = 0; k < k_cnt; ++k) {
                    int64_t zk = 0;
                    if (active) {
                        T lam = scale * phi_kg[static_cast<size_t>(k) * g_cnt + g] *
                                static_cast<T>(s_theta[k]);
                        if (lam > static_cast<T>(0)) {
                            zk = sample_poisson_t<T>(rng, lam);
                        }
                    }
                    double dzk = static_cast<double>(zk);
                    double wsum = warp_reduce_sum(dzk);
                    if (lane == 0 && wsum != 0.0) {
                        atomicAdd(&s_znk[k], wsum);
                    }
                    if (retain && zk > 0) {
                        if (z_mode == 1) {
                            int m = (col_map != nullptr) ? col_map[k] : k;
                            out_z[(static_cast<size_t>(n) * g_cnt + g) * m_out + m] +=
                                dzk * inv_ret;
                        } else if (z_mode == 2) {
                            int m = (col_map != nullptr) ? col_map[k] : k;
                            atomicAdd(&out_z[static_cast<size_t>(g) * m_out + m], dzk * inv_ret);
                        }
                    }
                }
            }
        }

        if (retain && do_elbo) {
            double wl = warp_reduce_sum(local_lfact);
            if (lane == 0 && wl != 0.0) {
                atomicAdd(&s_lfact, wl);
            }
        }
        __syncthreads();

        if (tid == 0) {
            double cond_elbo_log = 0.0;
            if (conditional) {
                const T* tf = theta_fixed_nk + static_cast<size_t>(n) * k_cnt;
                if (s_tau > 0.0 && s_n_free > 0) {
                    double max_lg = -INFINITY;
                    for (int k = 0; k < k_cnt; ++k) {
                        if (!fixed_mask[k]) {
                            double lg = rng_theta.next_log_gamma(s_znk[k] + alpha);
                            s_theta[k] = lg;
                            if (lg > max_lg) max_lg = lg;
                        } else {
                            s_theta[k] = static_cast<double>(tf[k]);
                        }
                    }
                    double g_sum = 0.0;
                    for (int k = 0; k < k_cnt; ++k) {
                        if (!fixed_mask[k]) {
                            g_sum += exp(s_theta[k] - max_lg);
                        }
                    }
                    if (retain && do_elbo) {
                        double log_norm = max_lg + log(g_sum);
                        double log_tau = log(s_tau);
                        for (int k = 0; k < k_cnt; ++k) {
                            if (!fixed_mask[k]) {
                                double ltk = log_tau + s_theta[k] - log_norm;
                                cond_elbo_log += (s_znk[k] + (alpha - 1.0)) * ltk;
                            } else {
                                double tfk = static_cast<double>(tf[k]);
                                if (tfk > 0.0) {
                                    cond_elbo_log += (s_znk[k] + (alpha - 1.0)) * log(tfk);
                                }
                            }
                        }
                    }
                    double sc = s_tau / g_sum;
                    for (int k = 0; k < k_cnt; ++k) {
                        if (!fixed_mask[k]) s_theta[k] = exp(s_theta[k] - max_lg) * sc;
                    }
                } else {
                    for (int k = 0; k < k_cnt; ++k) {
                        double tfk = fixed_mask[k] ? static_cast<double>(tf[k]) : 0.0;
                        s_theta[k] = tfk;
                        if (retain && do_elbo && fixed_mask[k] && tfk > 0.0) {
                            cond_elbo_log += (s_znk[k] + (alpha - 1.0)) * log(tfk);
                        }
                    }
                }
            } else {
                double max_lg = -INFINITY;
                for (int k = 0; k < k_cnt; ++k) {
                    double lg = rng_theta.next_log_gamma(s_znk[k] + alpha);
                    s_theta[k] = lg;
                    if (lg > max_lg) max_lg = lg;
                }
                double g_sum = 0.0;
                for (int k = 0; k < k_cnt; ++k) {
                    double ek = exp(s_theta[k] - max_lg);
                    s_theta[k] = ek;
                    g_sum += ek;
                }
                double inv_g = 1.0 / g_sum;
                for (int k = 0; k < k_cnt; ++k) s_theta[k] *= inv_g;
            }

            if (retain) {
                ++n_ret_seen;
                double inv_nr = 1.0 / static_cast<double>(n_ret_seen);
                for (int k = 0; k < k_cnt; ++k) {
                    double tk = s_theta[k];
                    double delta = tk - s_sum[k];
                    double nm = s_sum[k] + delta * inv_nr;
                    s_sum[k] = nm;
                    s_sum2[k] += delta * (tk - nm);
                }
                if (do_elbo) {
                    if (conditional) {
                        s_elbo_acc += -s_lfact + cond_elbo_log;
                    } else {
                        double lfact_znk = 0.0;
                        for (int k = 0; k < k_cnt; ++k) {
                            if (s_znk[k] > 1.0) lfact_znk += lgamma(s_znk[k] + 1.0);
                        }
                        s_elbo_acc += lfact_znk - s_lfact;
                    }
                }
            }
        }
        __syncthreads();
    }

    double* out_th = out_theta_nk + static_cast<size_t>(n) * k_cnt;
    double* out_cv = out_theta_cv_nk + static_cast<size_t>(n) * k_cnt;
    for (int k = tid; k < k_cnt; k += blockDim.x) {
        double tm = s_sum[k];
        out_th[k] = tm;
        if (conditional && (fixed_mask[k] || s_tau <= 0.0)) {
            out_cv[k] = 0.0;
        } else if (tm > 0.0) {
            double var = s_sum2[k] * inv_ret;
            out_cv[k] = (var > 0.0) ? (sqrt(var) / tm) : 0.0;
        } else {
            out_cv[k] = NAN;
        }
    }
    if (tid == 0 && do_elbo && out_elbo != nullptr) {
        out_elbo[n] = s_elbo_acc * inv_ret;
    }
}

// ============================================================================
// 2. Single-launch Fused Tumor-Mode Gibbs Kernel (Theta-Only)
//    Row 0 = psi_mal[n, g], Rows 1..K_env = shared psi_env[k-1, g]
// ============================================================================
template <typename T>
__global__ void gibbs_tumor_theta_kernel(
    const T* __restrict__ x_ng,
    const T* __restrict__ psi_mal_ng,
    const T* __restrict__ psi_env_kg,
    const T* __restrict__ theta_init_nk,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_env,
    int32_t sampler,
    int32_t max_iter,
    int32_t burn_in,
    int32_t thinning,
    double inv_ret,
    double alpha,
    uint64_t base_seed,
    double* __restrict__ out_theta_nk,
    double* __restrict__ out_theta_cv_nk
) {
    const int n = blockIdx.x;
    if (n >= n_samples) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int k_cnt = k_env + 1;

    extern __shared__ double smem[];
    double* s_theta = smem;
    double* s_znk = smem + k_cnt;
    double* s_sum = smem + 2 * k_cnt;
    double* s_sum2 = smem + 3 * k_cnt;
    int32_t* s_order = reinterpret_cast<int32_t*>(smem + 4 * k_cnt);

    uint64_t sample_mix = base_seed ^ (static_cast<uint64_t>(n + 1) * 0x9e3779b97f4a7c15ULL);
    Xoshiro256PP rng;
    rng.seed(sample_mix ^ (static_cast<uint64_t>(tid + 1) * 0xbf58476d1ce4e5b9ULL));

    Xoshiro256PP rng_theta;
    if (tid == 0) {
        rng_theta.seed(sample_mix ^ 0x94d049bb133111ebULL);
        const T* ti = (theta_init_nk != nullptr)
                          ? (theta_init_nk + static_cast<size_t>(n) * k_cnt)
                          : nullptr;
        double inv_k = 1.0 / static_cast<double>(k_cnt);
        for (int k = 0; k < k_cnt; ++k) {
            s_theta[k] = (ti != nullptr) ? static_cast<double>(ti[k]) : inv_k;
            s_sum[k] = 0.0;
            s_sum2[k] = 0.0;
            s_order[k] = k;
        }
    }
    __syncthreads();

    const T* x_row = x_ng + static_cast<size_t>(n) * g_cnt;
    const T* mal_row = psi_mal_ng + static_cast<size_t>(n) * g_cnt;
    const int g_padded = ((g_cnt + blockDim.x - 1) / blockDim.x) * blockDim.x;
    int n_ret_seen = 0;

    for (int iter = 0; iter < max_iter; ++iter) {
        bool retain = (iter >= burn_in) && (((iter - burn_in) % thinning) == 0);
        for (int k = tid; k < k_cnt; k += blockDim.x) s_znk[k] = 0.0;
        if (tid == 0 && sampler == 0) {
            for (int i = 1; i < k_cnt; ++i) {
                int32_t key_k = s_order[i];
                double key_v = s_theta[key_k];
                int j = i - 1;
                while (j >= 0 && s_theta[s_order[j]] < key_v) {
                    s_order[j + 1] = s_order[j];
                    j -= 1;
                }
                s_order[j + 1] = key_k;
            }
        }
        __syncthreads();

        for (int g_base = 0; g_base < g_padded; g_base += blockDim.x) {
            int g = g_base + tid;
            double x_raw = (g < g_cnt) ? static_cast<double>(x_row[g]) : 0.0;
            int64_t x_int = (x_raw > 0.0) ? static_cast<int64_t>(llround(x_raw)) : 0;
            T denom = static_cast<T>(0);
            if (x_int > 0) {
                denom += mal_row[g] * static_cast<T>(s_theta[0]);
                for (int j = 0; j < k_env; ++j) {
                    denom += psi_env_kg[static_cast<size_t>(j) * g_cnt + g] *
                             static_cast<T>(s_theta[j + 1]);
                }
            }
            bool active = (x_int > 0) && (denom > static_cast<T>(0));

            if (sampler == 0) {
                int64_t rem_n = active ? x_int : 0;
                T rem_p = active ? denom : static_cast<T>(0);
                for (int idx = 0; idx < k_cnt; ++idx) {
                    int k = s_order[idx];
                    int64_t zk = 0;
                    if (rem_n > 0) {
                        if (idx == k_cnt - 1) {
                            zk = rem_n;
                            rem_n = 0;
                        } else {
                            T phi_v = (k == 0)
                                          ? mal_row[g]
                                          : psi_env_kg[static_cast<size_t>(k - 1) * g_cnt + g];
                            T w = phi_v * static_cast<T>(s_theta[k]);
                            if (w > static_cast<T>(0)) {
                                T p = (w >= rem_p) ? static_cast<T>(1) : (w / rem_p);
                                zk = sample_binomial_t<T>(rng, rem_n, p);
                                rem_n -= zk;
                                rem_p -= w;
                                if (rem_p < static_cast<T>(0)) rem_p = static_cast<T>(0);
                            }
                        }
                    }
                    double wsum = warp_reduce_sum(static_cast<double>(zk));
                    if (lane == 0 && wsum != 0.0) atomicAdd(&s_znk[k], wsum);
                }
            } else {
                T scale = active ? (static_cast<T>(x_raw) / denom) : static_cast<T>(0);
                for (int k = 0; k < k_cnt; ++k) {
                    int64_t zk = 0;
                    if (active) {
                        T phi_v = (k == 0)
                                      ? mal_row[g]
                                      : psi_env_kg[static_cast<size_t>(k - 1) * g_cnt + g];
                        T lam = scale * phi_v * static_cast<T>(s_theta[k]);
                        if (lam > static_cast<T>(0)) zk = sample_poisson_t<T>(rng, lam);
                    }
                    double wsum = warp_reduce_sum(static_cast<double>(zk));
                    if (lane == 0 && wsum != 0.0) atomicAdd(&s_znk[k], wsum);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            double max_lg = -INFINITY;
            for (int k = 0; k < k_cnt; ++k) {
                double lg = rng_theta.next_log_gamma(s_znk[k] + alpha);
                s_theta[k] = lg;
                if (lg > max_lg) max_lg = lg;
            }
            double g_sum = 0.0;
            for (int k = 0; k < k_cnt; ++k) {
                double ek = exp(s_theta[k] - max_lg);
                s_theta[k] = ek;
                g_sum += ek;
            }
            double inv_g = 1.0 / g_sum;
            for (int k = 0; k < k_cnt; ++k) s_theta[k] *= inv_g;
            if (retain) {
                ++n_ret_seen;
                double inv_nr = 1.0 / static_cast<double>(n_ret_seen);
                for (int k = 0; k < k_cnt; ++k) {
                    double tk = s_theta[k];
                    double delta = tk - s_sum[k];
                    double nm = s_sum[k] + delta * inv_nr;
                    s_sum[k] = nm;
                    s_sum2[k] += delta * (tk - nm);
                }
            }
        }
        __syncthreads();
    }

    double* out_th = out_theta_nk + static_cast<size_t>(n) * k_cnt;
    double* out_cv = out_theta_cv_nk + static_cast<size_t>(n) * k_cnt;
    for (int k = tid; k < k_cnt; k += blockDim.x) {
        double tm = s_sum[k];
        out_th[k] = tm;
        if (tm > 0.0) {
            double var = s_sum2[k] * inv_ret;
            out_cv[k] = (var > 0.0) ? (sqrt(var) / tm) : 0.0;
        } else {
            out_cv[k] = NAN;
        }
    }
}

// ============================================================================
// 3. Single-launch Persistent InstaPrism Fixed-Point Kernels (Shared / Tumor / Cond)
// ============================================================================
template <typename T>
__global__ void instaprism_shared_fp_kernel(
    const T* __restrict__ x_ng,
    const T* __restrict__ phi_pos_kg,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_cnt,
    int32_t max_iter,
    double tol,
    double eps,
    T* __restrict__ out_theta_nk
) {
    const int n = blockIdx.x;
    if (n >= n_samples) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    extern __shared__ double smem[];
    double* s_theta = smem;
    double* s_acc = smem + k_cnt;
    __shared__ int s_done;

    const double inv_k = 1.0 / static_cast<double>(k_cnt);
    for (int k = tid; k < k_cnt; k += blockDim.x) s_theta[k] = inv_k;
    if (tid == 0) s_done = 0;
    __syncthreads();

    const T* x_row = x_ng + static_cast<size_t>(n) * g_cnt;
    const int g_padded = ((g_cnt + blockDim.x - 1) / blockDim.x) * blockDim.x;
    int n_ret_seen = 0;

    for (int iter = 0; iter < max_iter; ++iter) {
        for (int k = tid; k < k_cnt; k += blockDim.x) s_acc[k] = 0.0;
        __syncthreads();

        for (int g_base = 0; g_base < g_padded; g_base += blockDim.x) {
            int g = g_base + tid;
            double xg = (g < g_cnt) ? static_cast<double>(x_row[g]) : 0.0;
            double scale = 0.0;
            if (xg > 0.0) {
                double denom = 0.0;
                for (int k = 0; k < k_cnt; ++k) {
                    denom += static_cast<double>(phi_pos_kg[static_cast<size_t>(k) * g_cnt + g]) *
                             s_theta[k];
                }
                scale = xg / ((denom > eps) ? denom : eps);
            }
            for (int k = 0; k < k_cnt; ++k) {
                double val = (scale > 0.0)
                                 ? (scale * static_cast<double>(
                                                phi_pos_kg[static_cast<size_t>(k) * g_cnt + g]))
                                 : 0.0;
                double wsum = warp_reduce_sum(val);
                if (lane == 0 && wsum != 0.0) atomicAdd(&s_acc[k], wsum);
            }
        }
        __syncthreads();

        if (tid == 0) {
            double e_sum = 0.0;
            for (int k = 0; k < k_cnt; ++k) {
                double ev = s_acc[k] * s_theta[k];
                s_acc[k] = ev;
                e_sum += ev;
            }
            if (e_sum < eps) e_sum = eps;
            double inv_sum = 1.0 / e_sum;
            double max_d = 0.0;
            for (int k = 0; k < k_cnt; ++k) {
                double nv = s_acc[k] * inv_sum;
                double d = fabs(nv - s_theta[k]);
                if (d > max_d) max_d = d;
                s_theta[k] = nv;
            }
            s_done = (tol > 0.0 && max_d < tol) ? 1 : 0;
        }
        __syncthreads();
        if (s_done) break;
    }

    T* out_row = out_theta_nk + static_cast<size_t>(n) * k_cnt;
    for (int k = tid; k < k_cnt; k += blockDim.x) {
        out_row[k] = static_cast<T>(s_theta[k]);
    }
}

template <typename T>
__global__ void instaprism_tumor_fp_kernel(
    const T* __restrict__ x_ng,
    const T* __restrict__ psi_mal_ng,
    const T* __restrict__ psi_env_kg,
    const T* __restrict__ offset_n,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_env,
    int32_t max_iter,
    double tol,
    double eps,
    T* __restrict__ out_theta_nk
) {
    const int n = blockIdx.x;
    if (n >= n_samples) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int k_cnt = k_env + 1;

    extern __shared__ double smem[];
    double* s_theta = smem;
    double* s_acc = smem + k_cnt;
    __shared__ int s_done;

    const double off = static_cast<double>(offset_n[n]);
    const double inv_k = 1.0 / static_cast<double>(k_cnt);
    for (int k = tid; k < k_cnt; k += blockDim.x) s_theta[k] = inv_k;
    if (tid == 0) s_done = 0;
    __syncthreads();

    const T* x_row = x_ng + static_cast<size_t>(n) * g_cnt;
    const T* mal_row = psi_mal_ng + static_cast<size_t>(n) * g_cnt;
    const int g_padded = ((g_cnt + blockDim.x - 1) / blockDim.x) * blockDim.x;
    int n_ret_seen = 0;

    for (int iter = 0; iter < max_iter; ++iter) {
        for (int k = tid; k < k_cnt; k += blockDim.x) s_acc[k] = 0.0;
        __syncthreads();

        for (int g_base = 0; g_base < g_padded; g_base += blockDim.x) {
            int g = g_base + tid;
            double xg = (g < g_cnt) ? static_cast<double>(x_row[g]) : 0.0;
            double scale = 0.0;
            double mal_v = 0.0;
            if (xg > 0.0) {
                mal_v = static_cast<double>(mal_row[g]) + off;
                double denom = mal_v * s_theta[0];
                for (int j = 0; j < k_env; ++j) {
                    denom += (static_cast<double>(psi_env_kg[static_cast<size_t>(j) * g_cnt + g]) +
                              off) *
                             s_theta[j + 1];
                }
                scale = xg / ((denom > eps) ? denom : eps);
            }
            double w0 = warp_reduce_sum((scale > 0.0) ? (scale * mal_v) : 0.0);
            if (lane == 0 && w0 != 0.0) atomicAdd(&s_acc[0], w0);
            for (int j = 0; j < k_env; ++j) {
                double val =
                    (scale > 0.0)
                        ? (scale * (static_cast<double>(
                                        psi_env_kg[static_cast<size_t>(j) * g_cnt + g]) +
                                    off))
                        : 0.0;
                double wsum = warp_reduce_sum(val);
                if (lane == 0 && wsum != 0.0) atomicAdd(&s_acc[j + 1], wsum);
            }
        }
        __syncthreads();

        if (tid == 0) {
            double e_sum = 0.0;
            for (int k = 0; k < k_cnt; ++k) {
                double ev = s_acc[k] * s_theta[k];
                s_acc[k] = ev;
                e_sum += ev;
            }
            if (e_sum < eps) e_sum = eps;
            double inv_sum = 1.0 / e_sum;
            double max_d = 0.0;
            for (int k = 0; k < k_cnt; ++k) {
                double nv = s_acc[k] * inv_sum;
                double d = fabs(nv - s_theta[k]);
                if (d > max_d) max_d = d;
                s_theta[k] = nv;
            }
            s_done = (tol > 0.0 && max_d < tol) ? 1 : 0;
        }
        __syncthreads();
        if (s_done) break;
    }

    T* out_row = out_theta_nk + static_cast<size_t>(n) * k_cnt;
    for (int k = tid; k < k_cnt; k += blockDim.x) {
        out_row[k] = static_cast<T>(s_theta[k]);
    }
}

template <typename T>
__global__ void instaprism_conditional_fp_kernel(
    const T* __restrict__ phi_free_kg,
    const T* __restrict__ denom_fixed_ng,
    const T* __restrict__ x_ng,
    const T* __restrict__ tau_n,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_free,
    int32_t max_iter,
    double tol,
    double eps,
    T* __restrict__ out_theta_free
) {
    const int n = blockIdx.x;
    if (n >= n_samples) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    const double tau = static_cast<double>(tau_n[n]);
    T* out_row = out_theta_free + static_cast<size_t>(n) * k_free;
    if (tau <= 0.0) {
        for (int k = tid; k < k_free; k += blockDim.x) out_row[k] = static_cast<T>(0);
        return;
    }

    extern __shared__ double smem[];
    double* s_theta = smem;
    double* s_acc = smem + k_free;
    __shared__ int s_done;

    const double init_v = tau / static_cast<double>(k_free);
    for (int k = tid; k < k_free; k += blockDim.x) s_theta[k] = init_v;
    if (tid == 0) s_done = 0;
    __syncthreads();

    const T* x_row = x_ng + static_cast<size_t>(n) * g_cnt;
    const T* df_row = denom_fixed_ng + static_cast<size_t>(n) * g_cnt;
    const int g_padded = ((g_cnt + blockDim.x - 1) / blockDim.x) * blockDim.x;
    int n_ret_seen = 0;

    for (int iter = 0; iter < max_iter; ++iter) {
        for (int k = tid; k < k_free; k += blockDim.x) s_acc[k] = 0.0;
        __syncthreads();

        for (int g_base = 0; g_base < g_padded; g_base += blockDim.x) {
            int g = g_base + tid;
            double xg = (g < g_cnt) ? static_cast<double>(x_row[g]) : 0.0;
            double scale = 0.0;
            if (xg > 0.0) {
                double denom = static_cast<double>(df_row[g]);
                for (int k = 0; k < k_free; ++k) {
                    denom += static_cast<double>(phi_free_kg[static_cast<size_t>(k) * g_cnt + g]) *
                             s_theta[k];
                }
                scale = xg / ((denom > eps) ? denom : eps);
            }
            for (int k = 0; k < k_free; ++k) {
                double val = (scale > 0.0)
                                 ? (scale * static_cast<double>(
                                                phi_free_kg[static_cast<size_t>(k) * g_cnt + g]))
                                 : 0.0;
                double wsum = warp_reduce_sum(val);
                if (lane == 0 && wsum != 0.0) atomicAdd(&s_acc[k], wsum);
            }
        }
        __syncthreads();

        if (tid == 0) {
            double e_sum = 0.0;
            for (int k = 0; k < k_free; ++k) {
                double ev = s_acc[k] * s_theta[k];
                s_acc[k] = ev;
                e_sum += ev;
            }
            if (e_sum < eps) e_sum = eps;
            double factor = tau / e_sum;
            double max_d = 0.0;
            for (int k = 0; k < k_free; ++k) {
                double nv = s_acc[k] * factor;
                double d = fabs(nv - s_theta[k]);
                if (d > max_d) max_d = d;
                s_theta[k] = nv;
            }
            s_done = (tol > 0.0 && max_d < tol) ? 1 : 0;
        }
        __syncthreads();
        if (s_done) break;
    }

    for (int k = tid; k < k_free; k += blockDim.x) {
        out_row[k] = static_cast<T>(s_theta[k]);
    }
}

template <typename T>
static int32_t launch_gibbs_shared(
    const T* x_ng,
    const T* phi_kg,
    const int32_t* col_map,
    const T* theta_fixed_nk,
    const uint8_t* fixed_mask,
    const T* theta_init_nk,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_cnt,
    int32_t m_out,
    int32_t z_mode,
    int32_t sampler,
    int32_t max_iter,
    int32_t burn_in,
    int32_t thinning,
    double inv_ret,
    double alpha,
    uint64_t base_seed,
    int32_t compute_elbo,
    double* out_z,
    double* out_theta_nk,
    double* out_theta_cv_nk,
    double* out_elbo,
    cudaStream_t stream
) {
    if (n_samples <= 0) return 0;
    size_t smem_bytes =
        static_cast<size_t>(4 * k_cnt) * sizeof(double) +
        static_cast<size_t>(k_cnt) * sizeof(int32_t);
    gibbs_shared_kernel<T><<<n_samples, BLOCK_SIZE, smem_bytes, stream>>>(
        x_ng, phi_kg, col_map, theta_fixed_nk, fixed_mask, theta_init_nk,
        n_samples, g_cnt, k_cnt, m_out, z_mode, sampler,
        max_iter, burn_in, thinning, inv_ret, alpha, base_seed, compute_elbo,
        out_z, out_theta_nk, out_theta_cv_nk, out_elbo
    );
    return static_cast<int32_t>(cudaGetLastError());
}

template <typename T>
static int32_t launch_gibbs_tumor(
    const T* x_ng,
    const T* psi_mal_ng,
    const T* psi_env_kg,
    const T* theta_init_nk,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_env,
    int32_t sampler,
    int32_t max_iter,
    int32_t burn_in,
    int32_t thinning,
    double inv_ret,
    double alpha,
    uint64_t base_seed,
    double* out_theta_nk,
    double* out_theta_cv_nk,
    cudaStream_t stream
) {
    if (n_samples <= 0) return 0;
    int k_cnt = k_env + 1;
    size_t smem_bytes =
        static_cast<size_t>(4 * k_cnt) * sizeof(double) +
        static_cast<size_t>(k_cnt) * sizeof(int32_t);
    gibbs_tumor_theta_kernel<T><<<n_samples, BLOCK_SIZE, smem_bytes, stream>>>(
        x_ng, psi_mal_ng, psi_env_kg, theta_init_nk, n_samples, g_cnt, k_env, sampler,
        max_iter, burn_in, thinning, inv_ret, alpha, base_seed,
        out_theta_nk, out_theta_cv_nk
    );
    return static_cast<int32_t>(cudaGetLastError());
}

template <typename T>
static int32_t launch_instaprism_shared(
    const T* x_ng,
    const T* phi_pos_kg,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_cnt,
    int32_t max_iter,
    double tol,
    double eps,
    T* out_theta_nk,
    cudaStream_t stream
) {
    if (n_samples <= 0) return 0;
    size_t smem_bytes = static_cast<size_t>(2 * k_cnt) * sizeof(double);
    instaprism_shared_fp_kernel<T><<<n_samples, BLOCK_SIZE, smem_bytes, stream>>>(
        x_ng, phi_pos_kg, n_samples, g_cnt, k_cnt, max_iter, tol, eps, out_theta_nk
    );
    return static_cast<int32_t>(cudaGetLastError());
}

template <typename T>
static int32_t launch_instaprism_tumor(
    const T* x_ng,
    const T* psi_mal_ng,
    const T* psi_env_kg,
    const T* offset_n,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_env,
    int32_t max_iter,
    double tol,
    double eps,
    T* out_theta_nk,
    cudaStream_t stream
) {
    if (n_samples <= 0) return 0;
    size_t smem_bytes = static_cast<size_t>(2 * (k_env + 1)) * sizeof(double);
    instaprism_tumor_fp_kernel<T><<<n_samples, BLOCK_SIZE, smem_bytes, stream>>>(
        x_ng, psi_mal_ng, psi_env_kg, offset_n,
        n_samples, g_cnt, k_env, max_iter, tol, eps, out_theta_nk
    );
    return static_cast<int32_t>(cudaGetLastError());
}

template <typename T>
static int32_t launch_instaprism_conditional(
    const T* phi_free_kg,
    const T* denom_fixed_ng,
    const T* x_ng,
    const T* tau_n,
    int32_t n_samples,
    int32_t g_cnt,
    int32_t k_free,
    int32_t max_iter,
    double tol,
    double eps,
    T* out_theta_free,
    cudaStream_t stream
) {
    if (n_samples <= 0 || k_free <= 0) return 0;
    size_t smem_bytes = static_cast<size_t>(2 * k_free) * sizeof(double);
    instaprism_conditional_fp_kernel<T><<<n_samples, BLOCK_SIZE, smem_bytes, stream>>>(
        phi_free_kg, denom_fixed_ng, x_ng, tau_n,
        n_samples, g_cnt, k_free, max_iter, tol, eps, out_theta_free
    );
    return static_cast<int32_t>(cudaGetLastError());
}

}  // namespace scprism_cuda

// ============================================================================
// C-ABI entrypoints (used by both ctypes loader and optional pybind11 module)
// ============================================================================
extern "C" {

int32_t scprism_gibbs_shared_f32(
    const float* x_ng, const float* phi_kg, const int32_t* col_map,
    const float* theta_fixed_nk, const uint8_t* fixed_mask,
    const float* theta_init_nk,
    int32_t n_samples, int32_t g_cnt, int32_t k_cnt, int32_t m_out,
    int32_t z_mode, int32_t sampler, int32_t max_iter, int32_t burn_in,
    int32_t thinning, double inv_ret, double alpha, uint64_t base_seed,
    int32_t compute_elbo, double* out_z, double* out_theta_nk,
    double* out_theta_cv_nk, double* out_elbo, void* stream
) {
    return scprism_cuda::launch_gibbs_shared<float>(
        x_ng, phi_kg, col_map, theta_fixed_nk, fixed_mask, theta_init_nk,
        n_samples, g_cnt, k_cnt, m_out, z_mode, sampler, max_iter, burn_in,
        thinning, inv_ret, alpha, base_seed, compute_elbo,
        out_z, out_theta_nk, out_theta_cv_nk, out_elbo,
        reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_gibbs_shared_f64(
    const double* x_ng, const double* phi_kg, const int32_t* col_map,
    const double* theta_fixed_nk, const uint8_t* fixed_mask,
    const double* theta_init_nk,
    int32_t n_samples, int32_t g_cnt, int32_t k_cnt, int32_t m_out,
    int32_t z_mode, int32_t sampler, int32_t max_iter, int32_t burn_in,
    int32_t thinning, double inv_ret, double alpha, uint64_t base_seed,
    int32_t compute_elbo, double* out_z, double* out_theta_nk,
    double* out_theta_cv_nk, double* out_elbo, void* stream
) {
    return scprism_cuda::launch_gibbs_shared<double>(
        x_ng, phi_kg, col_map, theta_fixed_nk, fixed_mask, theta_init_nk,
        n_samples, g_cnt, k_cnt, m_out, z_mode, sampler, max_iter, burn_in,
        thinning, inv_ret, alpha, base_seed, compute_elbo,
        out_z, out_theta_nk, out_theta_cv_nk, out_elbo,
        reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_gibbs_tumor_f32(
    const float* x_ng, const float* psi_mal_ng, const float* psi_env_kg,
    const float* theta_init_nk,
    int32_t n_samples, int32_t g_cnt, int32_t k_env, int32_t sampler,
    int32_t max_iter, int32_t burn_in, int32_t thinning, double inv_ret,
    double alpha, uint64_t base_seed, double* out_theta_nk,
    double* out_theta_cv_nk, void* stream
) {
    return scprism_cuda::launch_gibbs_tumor<float>(
        x_ng, psi_mal_ng, psi_env_kg, theta_init_nk, n_samples, g_cnt, k_env, sampler,
        max_iter, burn_in, thinning, inv_ret, alpha, base_seed,
        out_theta_nk, out_theta_cv_nk, reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_gibbs_tumor_f64(
    const double* x_ng, const double* psi_mal_ng, const double* psi_env_kg,
    const double* theta_init_nk,
    int32_t n_samples, int32_t g_cnt, int32_t k_env, int32_t sampler,
    int32_t max_iter, int32_t burn_in, int32_t thinning, double inv_ret,
    double alpha, uint64_t base_seed, double* out_theta_nk,
    double* out_theta_cv_nk, void* stream
) {
    return scprism_cuda::launch_gibbs_tumor<double>(
        x_ng, psi_mal_ng, psi_env_kg, theta_init_nk, n_samples, g_cnt, k_env, sampler,
        max_iter, burn_in, thinning, inv_ret, alpha, base_seed,
        out_theta_nk, out_theta_cv_nk, reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_instaprism_shared_f32(
    const float* x_ng, const float* phi_pos_kg, int32_t n_samples,
    int32_t g_cnt, int32_t k_cnt, int32_t max_iter, double tol, double eps,
    float* out_theta_nk, void* stream
) {
    return scprism_cuda::launch_instaprism_shared<float>(
        x_ng, phi_pos_kg, n_samples, g_cnt, k_cnt, max_iter, tol, eps,
        out_theta_nk, reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_instaprism_shared_f64(
    const double* x_ng, const double* phi_pos_kg, int32_t n_samples,
    int32_t g_cnt, int32_t k_cnt, int32_t max_iter, double tol, double eps,
    double* out_theta_nk, void* stream
) {
    return scprism_cuda::launch_instaprism_shared<double>(
        x_ng, phi_pos_kg, n_samples, g_cnt, k_cnt, max_iter, tol, eps,
        out_theta_nk, reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_instaprism_tumor_f32(
    const float* x_ng, const float* psi_mal_ng, const float* psi_env_kg,
    const float* offset_n, int32_t n_samples, int32_t g_cnt, int32_t k_env,
    int32_t max_iter, double tol, double eps, float* out_theta_nk, void* stream
) {
    return scprism_cuda::launch_instaprism_tumor<float>(
        x_ng, psi_mal_ng, psi_env_kg, offset_n, n_samples, g_cnt, k_env,
        max_iter, tol, eps, out_theta_nk, reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_instaprism_tumor_f64(
    const double* x_ng, const double* psi_mal_ng, const double* psi_env_kg,
    const double* offset_n, int32_t n_samples, int32_t g_cnt, int32_t k_env,
    int32_t max_iter, double tol, double eps, double* out_theta_nk, void* stream
) {
    return scprism_cuda::launch_instaprism_tumor<double>(
        x_ng, psi_mal_ng, psi_env_kg, offset_n, n_samples, g_cnt, k_env,
        max_iter, tol, eps, out_theta_nk, reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_instaprism_conditional_f32(
    const float* phi_free_kg, const float* denom_fixed_ng, const float* x_ng,
    const float* tau_n, int32_t n_samples, int32_t g_cnt, int32_t k_free,
    int32_t max_iter, double tol, double eps, float* out_theta_free, void* stream
) {
    return scprism_cuda::launch_instaprism_conditional<float>(
        phi_free_kg, denom_fixed_ng, x_ng, tau_n, n_samples, g_cnt, k_free,
        max_iter, tol, eps, out_theta_free, reinterpret_cast<cudaStream_t>(stream)
    );
}

int32_t scprism_instaprism_conditional_f64(
    const double* phi_free_kg, const double* denom_fixed_ng, const double* x_ng,
    const double* tau_n, int32_t n_samples, int32_t g_cnt, int32_t k_free,
    int32_t max_iter, double tol, double eps, double* out_theta_free, void* stream
) {
    return scprism_cuda::launch_instaprism_conditional<double>(
        phi_free_kg, denom_fixed_ng, x_ng, tau_n, n_samples, g_cnt, k_free,
        max_iter, tol, eps, out_theta_free, reinterpret_cast<cudaStream_t>(stream)
    );
}

}  // extern "C"

#ifdef SCPRISM_WITH_TORCH

namespace {

void check_cuda_rc(int32_t rc, const char* op) {
    TORCH_CHECK(
        rc == 0,
        op,
        " failed with CUDA error: ",
        cudaGetErrorString(static_cast<cudaError_t>(rc))
    );
}

void py_gibbs_shared(
    torch::Tensor x,
    torch::Tensor phi,
    c10::optional<torch::Tensor> col_map,
    c10::optional<torch::Tensor> theta_fixed,
    c10::optional<torch::Tensor> fixed_mask,
    c10::optional<torch::Tensor> theta_init,
    int64_t m_out,
    int64_t z_mode,
    int64_t sampler,
    int64_t max_iter,
    int64_t burn_in,
    int64_t thinning,
    double inv_ret,
    double alpha,
    int64_t base_seed,
    bool compute_elbo,
    c10::optional<torch::Tensor> out_z,
    torch::Tensor out_theta,
    torch::Tensor out_cv,
    c10::optional<torch::Tensor> out_elbo
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int32_t n = static_cast<int32_t>(x.size(0));
    int32_t g = static_cast<int32_t>(x.size(1));
    int32_t k = static_cast<int32_t>(phi.size(0));
    const int32_t* cm_ptr = col_map.has_value() ? col_map->data_ptr<int32_t>() : nullptr;
    const uint8_t* fm_ptr = fixed_mask.has_value() ? fixed_mask->data_ptr<uint8_t>() : nullptr;
    double* z_ptr = out_z.has_value() ? out_z->data_ptr<double>() : nullptr;
    double* e_ptr = out_elbo.has_value() ? out_elbo->data_ptr<double>() : nullptr;
    int32_t rc = 0;
    if (x.scalar_type() == torch::kFloat64) {
        const double* tf_ptr = theta_fixed.has_value() ? theta_fixed->data_ptr<double>() : nullptr;
        const double* ti_ptr = theta_init.has_value() ? theta_init->data_ptr<double>() : nullptr;
        rc = scprism_gibbs_shared_f64(
            x.data_ptr<double>(), phi.data_ptr<double>(), cm_ptr, tf_ptr, fm_ptr, ti_ptr,
            n, g, k, static_cast<int32_t>(m_out), static_cast<int32_t>(z_mode),
            static_cast<int32_t>(sampler), static_cast<int32_t>(max_iter),
            static_cast<int32_t>(burn_in), static_cast<int32_t>(thinning),
            inv_ret, alpha, static_cast<uint64_t>(base_seed), compute_elbo ? 1 : 0,
            z_ptr, out_theta.data_ptr<double>(), out_cv.data_ptr<double>(), e_ptr, stream
        );
    } else {
        const float* tf_ptr = theta_fixed.has_value() ? theta_fixed->data_ptr<float>() : nullptr;
        const float* ti_ptr = theta_init.has_value() ? theta_init->data_ptr<float>() : nullptr;
        rc = scprism_gibbs_shared_f32(
            x.data_ptr<float>(), phi.data_ptr<float>(), cm_ptr, tf_ptr, fm_ptr, ti_ptr,
            n, g, k, static_cast<int32_t>(m_out), static_cast<int32_t>(z_mode),
            static_cast<int32_t>(sampler), static_cast<int32_t>(max_iter),
            static_cast<int32_t>(burn_in), static_cast<int32_t>(thinning),
            inv_ret, alpha, static_cast<uint64_t>(base_seed), compute_elbo ? 1 : 0,
            z_ptr, out_theta.data_ptr<double>(), out_cv.data_ptr<double>(), e_ptr, stream
        );
    }
    check_cuda_rc(rc, "scprism_gibbs_shared");
}

void py_gibbs_tumor(
    torch::Tensor x,
    torch::Tensor psi_mal,
    torch::Tensor psi_env,
    c10::optional<torch::Tensor> theta_init,
    int64_t sampler,
    int64_t max_iter,
    int64_t burn_in,
    int64_t thinning,
    double inv_ret,
    double alpha,
    int64_t base_seed,
    torch::Tensor out_theta,
    torch::Tensor out_cv
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int32_t n = static_cast<int32_t>(x.size(0));
    int32_t g = static_cast<int32_t>(x.size(1));
    int32_t k_env = static_cast<int32_t>(psi_env.size(0));
    int32_t rc = 0;
    if (x.scalar_type() == torch::kFloat64) {
        const double* ti_ptr = theta_init.has_value() ? theta_init->data_ptr<double>() : nullptr;
        rc = scprism_gibbs_tumor_f64(
            x.data_ptr<double>(), psi_mal.data_ptr<double>(), psi_env.data_ptr<double>(), ti_ptr,
            n, g, k_env, static_cast<int32_t>(sampler), static_cast<int32_t>(max_iter),
            static_cast<int32_t>(burn_in), static_cast<int32_t>(thinning), inv_ret,
            alpha, static_cast<uint64_t>(base_seed),
            out_theta.data_ptr<double>(), out_cv.data_ptr<double>(), stream
        );
    } else {
        const float* ti_ptr = theta_init.has_value() ? theta_init->data_ptr<float>() : nullptr;
        rc = scprism_gibbs_tumor_f32(
            x.data_ptr<float>(), psi_mal.data_ptr<float>(), psi_env.data_ptr<float>(), ti_ptr,
            n, g, k_env, static_cast<int32_t>(sampler), static_cast<int32_t>(max_iter),
            static_cast<int32_t>(burn_in), static_cast<int32_t>(thinning), inv_ret,
            alpha, static_cast<uint64_t>(base_seed),
            out_theta.data_ptr<double>(), out_cv.data_ptr<double>(), stream
        );
    }
    check_cuda_rc(rc, "scprism_gibbs_tumor");
}

void py_instaprism_shared(
    torch::Tensor x, torch::Tensor phi_pos, int64_t max_iter, double tol, double eps,
    torch::Tensor out_theta
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int32_t n = static_cast<int32_t>(x.size(0));
    int32_t g = static_cast<int32_t>(x.size(1));
    int32_t k = static_cast<int32_t>(phi_pos.size(0));
    int32_t rc = (x.scalar_type() == torch::kFloat64)
                     ? scprism_instaprism_shared_f64(
                           x.data_ptr<double>(), phi_pos.data_ptr<double>(),
                           n, g, k, static_cast<int32_t>(max_iter), tol, eps,
                           out_theta.data_ptr<double>(), stream
                       )
                     : scprism_instaprism_shared_f32(
                           x.data_ptr<float>(), phi_pos.data_ptr<float>(),
                           n, g, k, static_cast<int32_t>(max_iter), tol, eps,
                           out_theta.data_ptr<float>(), stream
                       );
    check_cuda_rc(rc, "scprism_instaprism_shared");
}

void py_instaprism_tumor(
    torch::Tensor x, torch::Tensor psi_mal, torch::Tensor psi_env, torch::Tensor offset,
    int64_t max_iter, double tol, double eps, torch::Tensor out_theta
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int32_t n = static_cast<int32_t>(x.size(0));
    int32_t g = static_cast<int32_t>(x.size(1));
    int32_t k_env = static_cast<int32_t>(psi_env.size(0));
    int32_t rc = (x.scalar_type() == torch::kFloat64)
                     ? scprism_instaprism_tumor_f64(
                           x.data_ptr<double>(), psi_mal.data_ptr<double>(),
                           psi_env.data_ptr<double>(), offset.data_ptr<double>(),
                           n, g, k_env, static_cast<int32_t>(max_iter), tol, eps,
                           out_theta.data_ptr<double>(), stream
                       )
                     : scprism_instaprism_tumor_f32(
                           x.data_ptr<float>(), psi_mal.data_ptr<float>(),
                           psi_env.data_ptr<float>(), offset.data_ptr<float>(),
                           n, g, k_env, static_cast<int32_t>(max_iter), tol, eps,
                           out_theta.data_ptr<float>(), stream
                       );
    check_cuda_rc(rc, "scprism_instaprism_tumor");
}

void py_instaprism_conditional(
    torch::Tensor phi_free, torch::Tensor denom_fixed, torch::Tensor x, torch::Tensor tau,
    int64_t max_iter, double tol, double eps, torch::Tensor out_theta
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int32_t n = static_cast<int32_t>(x.size(0));
    int32_t g = static_cast<int32_t>(x.size(1));
    int32_t k_free = static_cast<int32_t>(phi_free.size(0));
    int32_t rc = (x.scalar_type() == torch::kFloat64)
                     ? scprism_instaprism_conditional_f64(
                           phi_free.data_ptr<double>(), denom_fixed.data_ptr<double>(),
                           x.data_ptr<double>(), tau.data_ptr<double>(),
                           n, g, k_free, static_cast<int32_t>(max_iter), tol, eps,
                           out_theta.data_ptr<double>(), stream
                       )
                     : scprism_instaprism_conditional_f32(
                           phi_free.data_ptr<float>(), denom_fixed.data_ptr<float>(),
                           x.data_ptr<float>(), tau.data_ptr<float>(),
                           n, g, k_free, static_cast<int32_t>(max_iter), tol, eps,
                           out_theta.data_ptr<float>(), stream
                       );
    check_cuda_rc(rc, "scprism_instaprism_conditional");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gibbs_shared", &py_gibbs_shared);
    m.def("gibbs_tumor", &py_gibbs_tumor);
    m.def("instaprism_shared", &py_instaprism_shared);
    m.def("instaprism_tumor", &py_instaprism_tumor);
    m.def("instaprism_conditional", &py_instaprism_conditional);
}

#endif  // SCPRISM_WITH_TORCH
