// AOT Fused DeepSeek Sparse Attention (DSA) Paged KV + Indexer Store,
// Paged Lightning Indexer Score (SIMD + Apple10 NAX) + Signed-Float 11-Bit
// Radix GPU Top-K, Paged Sparse/Dense MQA (Split-K 2-head/TG + Apple10 NAX
// Tiled Prefill, H_kv = 1, D = 256, BF16 & INT8), and Flat+Overlay MQA kernels
// for Mistral 5 / NemoChonk.
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).

#include "nemochonk_abi.h"
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

namespace {

constant constexpr uint kDsaHeadDim = 256u;
constant constexpr uint kDsaIdxDim = 128u;
constant constexpr uint kDsaScoreTileKeys = 32u;
constant constexpr uint kDsaNaxPrefillHq = 16u;
constant constexpr uint kDsaNaxDenseBq = 4u;
constant constexpr uint kDsaNaxDenseM = kDsaNaxDenseBq * kDsaNaxPrefillHq; // 64
constant constexpr uint kDsaNaxBk = 32u;
constant constexpr ulong kDsaInvalidSlot = ~0ul;

// Bit-exact match to MLX `fp8.h::fp8_e4m3` (round-to-nearest-even, saturating +-448).
inline uint8_t nc_fp8_e4m3_encode(float f) {
  const uint32_t fp8_max = 543u << 21u;
  const uint32_t denorm_mask = 141u << 23u;
  uint32_t f_bits = as_type<uint32_t>(f);
  const uint32_t sign = f_bits & 0x80000000u;
  f_bits ^= sign;
  uint8_t bits;
  if (f_bits >= fp8_max) {
    bits = (f_bits > 0x7F800000u) ? 0x7Fu : 0x7Eu;
  } else if (f_bits < (121u << 23u)) {
    f_bits = as_type<uint32_t>(as_type<float>(f_bits) + as_type<float>(denorm_mask));
    bits = static_cast<uint8_t>(f_bits - denorm_mask);
  } else {
    const uint8_t mant_odd = static_cast<uint8_t>((f_bits >> 20u) & 1u);
    f_bits += (static_cast<uint32_t>(7 - 127) << 23u) + 0x7FFFFu;
    f_bits += mant_odd;
    bits = static_cast<uint8_t>(f_bits >> 20u);
  }
  bits |= static_cast<uint8_t>(sign >> 24u);
  return bits;
}

inline float nc_fp8_e4m3_decode(uint8_t bits) {
  const uint16_t v = bits & 127u;
  const uint16_t sign_bit = static_cast<uint16_t>((bits >> 7u) & 1u) << 15u;
  const uint16_t u = (v << 7u) | (((v + 1u) >> 7u) << 14u) | sign_bit;
  return float(as_type<half>(u) * 256.0h);
}

// Exact upward-pow2 UE8M0 ceiling for positive finite `r` (in [2^-127, 2^127]).
inline float nc_ue8m0_ceil(float r) {
  if (!(r > 0.0f)) {
    return 0.0f;
  }
  const float min_scale = as_type<float>(0x00400000u); // 2^-127 (e8m0 = 0)
  const float min_norm = as_type<float>(0x00800000u);  // 2^-126 (e8m0 = 1)
  const float max_scale = as_type<float>(0x7F000000u); // 2^127  (e8m0 = 254)
  if (r <= min_scale) {
    return min_scale;
  }
  if (r <= min_norm) {
    return min_norm;
  }
  if (r >= max_scale) {
    return max_scale;
  }
  const uint32_t bits = as_type<uint32_t>(r);
  const uint32_t exp_bits =
      ((bits & 0x007FFFFFu) != 0u) ? ((bits & 0x7F800000u) + 0x00800000u) : (bits & 0x7F800000u);
  return as_type<float>(exp_bits);
}

// Per-128-element exact E4M3FN + upward-pow2 UE8M0 round-trip across 1 SIMD group
// (32 lanes x 4 floats = 128 elements).
inline float4 nc_fp8_roundtrip_128_sg(float4 v) {
  const float lane_max =
      metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                 metal::max(metal::abs(v.z), metal::abs(v.w)));
  const float amax = simd_max(lane_max);
  if (!(amax > 0.0f)) {
    return float4(0.0f);
  }
  const float scale = nc_ue8m0_ceil(amax / 448.0f);
  const float inv_scale = 1.0f / scale;
  return float4(
      nc_fp8_e4m3_decode(nc_fp8_e4m3_encode(metal::clamp(v.x * inv_scale, -448.0f, 448.0f))) * scale,
      nc_fp8_e4m3_decode(nc_fp8_e4m3_encode(metal::clamp(v.y * inv_scale, -448.0f, 448.0f))) * scale,
      nc_fp8_e4m3_decode(nc_fp8_e4m3_encode(metal::clamp(v.z * inv_scale, -448.0f, 448.0f))) * scale,
      nc_fp8_e4m3_decode(nc_fp8_e4m3_encode(metal::clamp(v.w * inv_scale, -448.0f, 448.0f))) * scale);
}

inline float nc_dsa_read_f32(const device uchar* ptr, ulong idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float*>(ptr)[idx];
  }
  return float(reinterpret_cast<const device bfloat*>(ptr)[idx]);
}

inline ulong nc_dsa_idx_key_row_off(
    uint s,
    int32_t seq_id,
    const device int32_t* block_tables,
    constant NemochonkDsaIndexerParams& p) {
  if (seq_id < 0 || uint(seq_id) >= p.num_seqs) {
    return kDsaInvalidSlot;
  }
  const uint bs = p.block_size;
  const uint page_idx = s / bs;
  if (page_idx >= p.max_blocks) {
    return kDsaInvalidSlot;
  }
  const int32_t phys_page =
      block_tables[ulong(uint(seq_id)) * ulong(p.max_blocks) + ulong(page_idx)];
  if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
    return kDsaInvalidSlot;
  }
  const uint off = s - page_idx * bs;
  return (ulong(uint(phys_page)) * ulong(bs) + ulong(off)) * ulong(kDsaIdxDim);
}

inline const device bfloat* nc_dsa_idx_key_ptr(
    uint s,
    int32_t seq_id,
    const device bfloat* index_cache,
    const device bfloat* overlay_index_keys,
    const device int32_t* block_tables,
    constant NemochonkDsaIndexerParams& p) {
  if (p.overlay_len > 0u) {
    if (seq_id < 0 || uint(seq_id) >= p.num_seqs) {
      return nullptr;
    }
    if (s < p.base_len) {
      return index_cache + ulong(s) * ulong(kDsaIdxDim);
    }
    const uint ov_idx = s - p.base_len;
    if (ov_idx < p.overlay_len) {
      return overlay_index_keys + ulong(ov_idx) * ulong(kDsaIdxDim);
    }
    return nullptr;
  }
  const ulong off = nc_dsa_idx_key_row_off(s, seq_id, block_tables, p);
  return (off != kDsaInvalidSlot) ? (index_cache + off) : nullptr;
}

// ============================================================================
// 1. Fused Paged KV (BF16 / INT8) + Indexer Key Store
//    Grid: (T, 1, 1), TG: (96, 1, 1) -> SG 0 = K[256], SG 1 = V[256], SG 2 = k_idx[128]
// ============================================================================

inline void dsa_store_kv_row(
    const device bfloat* src_row,
    device uchar* dst_pool,
    device float* dst_scales,
    ulong slot,
    bool is_int8,
    uint lane) {
  const device ushort4* src4 =
      reinterpret_cast<const device ushort4*>(src_row + ulong(lane * 8u));
  const ushort4 u0 = src4[0];
  const ushort4 u1 = src4[1];
  if (!is_int8) {
    device ushort4* dst4 = reinterpret_cast<device ushort4*>(
        reinterpret_cast<device bfloat*>(dst_pool) + slot * ulong(kDsaHeadDim) + ulong(lane * 8u));
    dst4[0] = u0;
    dst4[1] = u1;
    return;
  }
  const float4 f0 = float4(as_type<bfloat4>(u0));
  const float4 f1 = float4(as_type<bfloat4>(u1));
  const float lmax = metal::max(
      metal::max(metal::max(metal::abs(f0.x), metal::abs(f0.y)),
                 metal::max(metal::abs(f0.z), metal::abs(f0.w))),
      metal::max(metal::max(metal::abs(f1.x), metal::abs(f1.y)),
                 metal::max(metal::abs(f1.z), metal::abs(f1.w))));
  const float maximum = simd_max(lmax);
  const float scale = (maximum == 0.0f) ? 0.0f : (maximum / 127.0f);
  device int8_t* dst =
      reinterpret_cast<device int8_t*>(dst_pool) + slot * ulong(kDsaHeadDim) + ulong(lane * 8u);
  if (maximum == 0.0f) {
    *reinterpret_cast<device char4*>(dst) = char4(0);
    *reinterpret_cast<device char4*>(dst + 4ul) = char4(0);
  } else {
    const char4 q0 = char4(
        int8_t(metal::clamp(int(metal::rint(f0.x * 127.0f / maximum)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(f0.y * 127.0f / maximum)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(f0.z * 127.0f / maximum)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(f0.w * 127.0f / maximum)), -127, 127)));
    const char4 q1 = char4(
        int8_t(metal::clamp(int(metal::rint(f1.x * 127.0f / maximum)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(f1.y * 127.0f / maximum)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(f1.z * 127.0f / maximum)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(f1.w * 127.0f / maximum)), -127, 127)));
    *reinterpret_cast<device char4*>(dst) = q0;
    *reinterpret_cast<device char4*>(dst + 4ul) = q1;
  }
  if (lane == 0u) {
    dst_scales[slot] = scale;
  }
}

// Coalesced 8-SG-all-busy SIMD indexer score for 1 query row over 32 keys
// (`s_base .. s_base + 31`). Every SG owns 4 keys (zero idle SGs for any
// H_idx >= 1, zero TG SRAM, zero barriers).
inline void nc_dsa_indexer_score_row_simd(
    uint r_local,
    uint q,
    uint s_base,
    const device bfloat* q_idx,
    const device uchar* weights_raw,
    const device bfloat* index_cache,
    const device bfloat* overlay_index_keys,
    const device int32_t* block_tables,
    const device int32_t* q_seq_ids,
    const device int32_t* q_positions,
    device float* scores,
    constant NemochonkDsaIndexerParams& p,
    uint lane,
    uint sg) {
  const int32_t q_pos = q_positions[q];
  if (q_pos < 0) {
    return;
  }
  const uint num_keys = metal::min(uint(q_pos) + 1u, p.max_keys);
  if (num_keys <= p.topk || s_base >= num_keys) {
    return;
  }
  const uint k_start = s_base + sg * 4u;
  if (k_start >= num_keys) {
    return;
  }
  const uint n_sg_keys = metal::min(4u, num_keys - k_start);
  const int32_t seq_id = q_seq_ids[q];
  const ulong out_base = ulong(r_local) * ulong(p.score_stride) + ulong(k_start);

  if (seq_id < 0 || uint(seq_id) >= p.num_seqs) {
    if (lane == 0u) {
      for (uint bi = 0u; bi < n_sg_keys; ++bi) {
        scores[out_base + ulong(bi)] = 0.0f;
      }
    }
    return;
  }

  float4 kf[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  if (p.overlay_len > 0u) {
    if (n_sg_keys == 4u && (k_start + 4u) <= p.base_len) {
      const device bfloat* kp =
          index_cache + ulong(k_start) * ulong(kDsaIdxDim) + ulong(lane * 4u);
      kf[0] = float4(*reinterpret_cast<const device bfloat4*>(kp + 0ul * ulong(kDsaIdxDim)));
      kf[1] = float4(*reinterpret_cast<const device bfloat4*>(kp + 1ul * ulong(kDsaIdxDim)));
      kf[2] = float4(*reinterpret_cast<const device bfloat4*>(kp + 2ul * ulong(kDsaIdxDim)));
      kf[3] = float4(*reinterpret_cast<const device bfloat4*>(kp + 3ul * ulong(kDsaIdxDim)));
    } else if (n_sg_keys == 4u && k_start >= p.base_len &&
               (k_start - p.base_len + 4u) <= p.overlay_len) {
      const device bfloat* kp =
          overlay_index_keys + ulong(k_start - p.base_len) * ulong(kDsaIdxDim) +
          ulong(lane * 4u);
      kf[0] = float4(*reinterpret_cast<const device bfloat4*>(kp + 0ul * ulong(kDsaIdxDim)));
      kf[1] = float4(*reinterpret_cast<const device bfloat4*>(kp + 1ul * ulong(kDsaIdxDim)));
      kf[2] = float4(*reinterpret_cast<const device bfloat4*>(kp + 2ul * ulong(kDsaIdxDim)));
      kf[3] = float4(*reinterpret_cast<const device bfloat4*>(kp + 3ul * ulong(kDsaIdxDim)));
    } else {
      for (uint bi = 0u; bi < n_sg_keys; ++bi) {
        const device bfloat* kp = nc_dsa_idx_key_ptr(
            k_start + bi, seq_id, index_cache, overlay_index_keys, block_tables, p);
        if (kp != nullptr) {
          kf[bi] = float4(*reinterpret_cast<const device bfloat4*>(kp + ulong(lane * 4u)));
        }
      }
    }
  } else {
    const uint bs = p.block_size;
    const bool fast_contig = (n_sg_keys == 4u) && (bs >= 4u) && ((bs & 3u) == 0u);
    if (fast_contig) {
      const ulong off0 = nc_dsa_idx_key_row_off(k_start, seq_id, block_tables, p);
      if (off0 != kDsaInvalidSlot) {
        const device bfloat* kp = index_cache + off0 + ulong(lane * 4u);
        kf[0] = float4(*reinterpret_cast<const device bfloat4*>(kp + 0ul * ulong(kDsaIdxDim)));
        kf[1] = float4(*reinterpret_cast<const device bfloat4*>(kp + 1ul * ulong(kDsaIdxDim)));
        kf[2] = float4(*reinterpret_cast<const device bfloat4*>(kp + 2ul * ulong(kDsaIdxDim)));
        kf[3] = float4(*reinterpret_cast<const device bfloat4*>(kp + 3ul * ulong(kDsaIdxDim)));
      }
    } else {
      for (uint bi = 0u; bi < n_sg_keys; ++bi) {
        const ulong off = nc_dsa_idx_key_row_off(k_start + bi, seq_id, block_tables, p);
        if (off != kDsaInvalidSlot) {
          kf[bi] = float4(*reinterpret_cast<const device bfloat4*>(
              index_cache + off + ulong(lane * 4u)));
        }
      }
    }
  }

  const bool w_is_f32 = (p.flags & 1u) != 0u;
  const bool fp8_round_q = ((p.flags >> 1u) & 1u) != 0u;
  const uint H_idx = p.H_idx;
  const ulong q_row_base = ulong(q) * ulong(H_idx);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint h = 0u; h < H_idx; ++h) {
    float4 qf = float4(*reinterpret_cast<const device bfloat4*>(
        q_idx + (q_row_base + ulong(h)) * ulong(kDsaIdxDim) + ulong(lane * 4u)));
    if (fp8_round_q) {
      qf = nc_fp8_roundtrip_128_sg(qf);
    }
    const float wh = nc_dsa_read_f32(weights_raw, q_row_base + ulong(h), w_is_f32) * p.scale;
    if (n_sg_keys == 4u) {
      acc[0] += wh * metal::max(simd_sum(dot(qf, kf[0])), 0.0f);
      acc[1] += wh * metal::max(simd_sum(dot(qf, kf[1])), 0.0f);
      acc[2] += wh * metal::max(simd_sum(dot(qf, kf[2])), 0.0f);
      acc[3] += wh * metal::max(simd_sum(dot(qf, kf[3])), 0.0f);
    } else {
      for (uint bi = 0u; bi < n_sg_keys; ++bi) {
        acc[bi] += wh * metal::max(simd_sum(dot(qf, kf[bi])), 0.0f);
      }
    }
  }

  if (lane == 0u) {
    if (n_sg_keys == 4u) {
      *reinterpret_cast<device float4*>(scores + out_base) =
          float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
      for (uint bi = 0u; bi < n_sg_keys; ++bi) {
        scores[out_base + ulong(bi)] = acc[bi];
      }
    }
  }
}

#if __METAL_VERSION__ >= 400
struct NcIdxScoreNaxTile {
  alignas(16) bfloat k[32u * kDsaIdxDim]; // 8 KiB (staged once, shared across all 4 SGs)
  alignas(16) float prod[4u][16u * 32u];  // 4 x 2 KiB = 8 KiB (1 private buf per SG)
};
static_assert(sizeof(NcIdxScoreNaxTile) == 16384, "NcIdxScoreNaxTile 16KB ABI");

struct NcIdxScoreNaxQ4Tile {
  alignas(16) bfloat q[16u * kDsaIdxDim]; // 4 KiB (staged once per TG, read-only across K-loop)
  alignas(16) bfloat k[32u * kDsaIdxDim]; // 8 KiB (prefetched 4 uint4/thread)
  alignas(16) float prod[16u * 32u];      // 2 KiB (non-aliased -> 2 barriers/tile total)
};
static_assert(sizeof(NcIdxScoreNaxQ4Tile) == 14336, "NcIdxScoreNaxQ4Tile 14KB ABI");
#endif

} // namespace

[[kernel, max_total_threads_per_threadgroup(96)]] void nemochonk_dsa_kv_index_store(
    const device bfloat* k [[buffer(0)]],             // [T, 256]
    const device bfloat* v [[buffer(1)]],             // [T, 256]
    const device bfloat* k_idx [[buffer(2)]],         // [T, 128]
    const device int32_t* slot_mapping [[buffer(3)]], // [T]
    device uchar* key_cache [[buffer(4)]],            // [nb, 1, block_size, 256] BF16 or I8
    device uchar* value_cache [[buffer(5)]],          // [nb, 1, block_size, 256] BF16 or I8
    device float* k_scales [[buffer(6)]],             // [nb, 1, block_size] F32 (if is_int8)
    device float* v_scales [[buffer(7)]],             // [nb, 1, block_size] F32 (if is_int8)
    device bfloat* index_cache [[buffer(8)]],         // [nb, block_size, 128] BF16
    constant NemochonkDsaStoreParams& p [[buffer(9)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint tg_sup[3];
  if (t >= p.T) {
    return;
  }
  const int32_t slot_i = slot_mapping[t];
  if (slot_i < 0) {
    return;
  }
  const ulong slot = ulong(uint(slot_i));
  const ulong total_slots = ulong(p.nb) * ulong(p.block_size);
  if (slot >= total_slots) {
    return;
  }
  // Deterministic last-row-wins when `slot_mapping` contains duplicate slots:
  // skip row `t` whenever any later row `later > t` targets the same `slot_i`.
  // Zero cost at decode (`T == 1`, or for the final row `t + 1 == T`).
  if (t + 1u < p.T) {
    bool superseded = false;
    for (uint later = t + 1u + tid; later < p.T; later += 96u) {
      if (slot_mapping[later] == slot_i) {
        superseded = true;
        break;
      }
    }
    const bool sg_sup = simd_any(superseded);
    if (lane == 0u && sg < 3u) {
      tg_sup[sg] = sg_sup ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_sup[0] | tg_sup[1] | tg_sup[2]) != 0u) {
      return;
    }
  }
  const bool is_int8 = (p.flags & 1u) != 0u;
  const bool fp8_round_idx = ((p.flags >> 1u) & 1u) != 0u;

  if (sg == 0u) {
    dsa_store_kv_row(
        k + ulong(t) * ulong(kDsaHeadDim), key_cache, k_scales, slot, is_int8, lane);
  } else if (sg == 1u) {
    dsa_store_kv_row(
        v + ulong(t) * ulong(kDsaHeadDim), value_cache, v_scales, slot, is_int8, lane);
  } else if (sg == 2u) {
    const bfloat4 kv = *reinterpret_cast<const device bfloat4*>(
        k_idx + ulong(t) * ulong(kDsaIdxDim) + ulong(lane * 4u));
    bfloat4 out_kv = kv;
    if (fp8_round_idx) {
      out_kv = bfloat4(nc_fp8_roundtrip_128_sg(float4(kv)));
    }
    *reinterpret_cast<device bfloat4*>(
        index_cache + slot * ulong(kDsaIdxDim) + ulong(lane * 4u)) = out_kv;
  }
}

// ============================================================================
// 2a. Paged Lightning Indexer Score — SIMD (`nemochonk_dsa_indexer_score`)
//     Grid: (ceil(max_keys / 32), total_q, 1), TG: (256, 1, 1)
//     All 8 SGs busy for arbitrary H_idx >= 1 (4 keys/SG, 0 barriers, 0 SRAM).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_dsa_indexer_score(
    const device bfloat* q_idx [[buffer(0)]],              // [Q_all, H_idx, 128]
    const device uchar* weights_raw [[buffer(1)]],         // [Q_all, H_idx] BF16 or F32
    const device bfloat* index_cache [[buffer(2)]],        // [nb, block_size, 128] BF16
    const device int32_t* block_tables [[buffer(3)]],      // [num_seqs, max_blocks]
    const device int32_t* q_seq_ids [[buffer(4)]],         // [Q_all]
    const device int32_t* q_positions [[buffer(5)]],       // [Q_all]
    device float* scores [[buffer(6)]],                    // [total_q, score_stride]
    constant NemochonkDsaIndexerParams& p [[buffer(7)]],
    const device bfloat* overlay_index_keys [[buffer(8)]], // [overlay_len, 128] (dummy if 0)
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r_local = group.y;
  if (r_local >= p.total_q) {
    return;
  }
  const uint q = p.q_offset + r_local;
  const uint s_base = group.x * kDsaScoreTileKeys;
  nc_dsa_indexer_score_row_simd(
      r_local, q, s_base, q_idx, weights_raw, index_cache, overlay_index_keys,
      block_tables, q_seq_ids, q_positions, scores, p, lane, sg);
}

// ============================================================================
// 2a-FP8. 1-Shot Per-128 E4M3FN + UE8M0 Query Pre-Rounder
//         (`nemochonk_dsa_indexer_fp8_round_q`)
//         Grid: (ceil(Q * H_idx / 4), 1, 1), TG: (128, 1, 1) (4 SGs = 4 rows/TG)
//         Runs ONCE before ScoreNax (~4.5 us for 8,192 rows) instead of
//         re-computing FP8 round-trips 3,750x across every key tile!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_dsa_indexer_fp8_round_q(
    const device bfloat* q_in [[buffer(0)]],  // [total_rows, 128] BF16
    device bfloat* q_out [[buffer(1)]],       // [total_rows, 128] BF16
    constant uint32_t& total_rows [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * 4u + sg;
  if (row >= total_rows) {
    return;
  }
  const ulong off = ulong(row) * ulong(kDsaIdxDim) + ulong(lane * 4u);
  const float4 qf = float4(*reinterpret_cast<const device bfloat4*>(q_in + off));
  *reinterpret_cast<device bfloat4*>(q_out + off) = bfloat4(nc_fp8_roundtrip_128_sg(qf));
}

// ============================================================================
// 2a-NAX. Tiled Apple10 NAX Paged Lightning Indexer Score (Per-SG Independent)
//         (`nemochonk_dsa_indexer_score_nax`)
//         Grid: (ceil(total_q / nax_q_per_tg), ceil(max_keys / 32), 1), TG: (128, 1, 1)
//         4 SGs share ONE staged BK=32 key tile (8 KiB, 1 threadgroup_barrier total),
//         then each SG independently runs matmul2d(16, 32, 128, execution_simdgroup)
//         directly from L2-cached q_idx into its own 2 KiB prod buffer (16 KiB total ->
//         2 TGs/core residency, ZERO inner threadgroup_barriers, 8x index_cache reuse
//         at super_bq=64 for H_idx=4, coalesced 32-lane score writes).
// ============================================================================
#if __METAL_VERSION__ >= 400
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_dsa_indexer_score_nax(
    const device bfloat* q_idx [[buffer(0)]],              // [Q_all, H_idx, 128] (pre-rounded if fp8)
    const device uchar* weights_raw [[buffer(1)]],         // [Q_all, H_idx] BF16 or F32
    const device bfloat* index_cache [[buffer(2)]],        // [nb, block_size, 128] BF16
    const device int32_t* block_tables [[buffer(3)]],      // [num_seqs, max_blocks]
    const device int32_t* q_seq_ids [[buffer(4)]],         // [Q_all]
    const device int32_t* q_positions [[buffer(5)]],       // [Q_all]
    device float* scores [[buffer(6)]],                    // [total_q, score_stride]
    constant NemochonkDsaIndexerParams& p [[buffer(7)]],
    const device bfloat* overlay_index_keys [[buffer(8)]], // [overlay_len, 128] (dummy if 0)
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint sg_bq = p.nax_bq; // 16 / H_idx
  const uint wave_q = 4u * sg_bq;
  const uint super_bq = (p.nax_q_per_tg >= wave_q) ? p.nax_q_per_tg : wave_q;
  const uint r_local0 = group.x * super_bq;
  const uint s_base = group.y * kDsaScoreTileKeys;
  if (r_local0 >= p.total_q || s_base >= p.max_keys) {
    return;
  }
  const uint n_rows = metal::min(super_bq, p.total_q - r_local0);
  const uint q0 = p.q_offset + r_local0;

  const int32_t seq0 = q_seq_ids[q0];
  bool all_same_seq = (seq0 >= 0 && uint(seq0) < p.num_seqs);
  uint max_sparse_keys = 0u;
  for (uint r = 0u; r < n_rows; ++r) {
    if (q_seq_ids[q0 + r] != seq0) {
      all_same_seq = false;
    }
    const int32_t qp = q_positions[q0 + r];
    if (qp >= 0) {
      const uint nk = metal::min(uint(qp) + 1u, p.max_keys);
      if (nk > p.topk) {
        max_sparse_keys = metal::max(max_sparse_keys, nk);
      }
    }
  }
  if (max_sparse_keys <= p.topk || s_base >= max_sparse_keys) {
    return;
  }

  // Fallback for mixed-seq packed batches, invalid seq0, or un-prerounded fp8_round_q:
  // 4 SGs run both halves (sg and sg + 4) of the 8-SG coalesced SIMD scorer (100% bit-exact!).
  const bool fp8_round_q = ((p.flags >> 1u) & 1u) != 0u;
  if (!all_same_seq || fp8_round_q) {
    for (uint r = 0u; r < n_rows; ++r) {
      nc_dsa_indexer_score_row_simd(
          r_local0 + r, q0 + r, s_base, q_idx, weights_raw, index_cache,
          overlay_index_keys, block_tables, q_seq_ids, q_positions, scores, p, lane, sg);
      nc_dsa_indexer_score_row_simd(
          r_local0 + r, q0 + r, s_base, q_idx, weights_raw, index_cache,
          overlay_index_keys, block_tables, q_seq_ids, q_positions, scores, p, lane, sg + 4u);
    }
    return;
  }

  // Stage K [32, 128] BF16 ONCE for `seq0` across all 4 SGs and all waves in this TG.
  threadgroup NcIdxScoreNaxTile tile;
  const uint n_valid = metal::min(kDsaScoreTileKeys, max_sparse_keys - s_base);
  if (p.overlay_len > 0u) {
    if (s_base + n_valid <= p.base_len) {
      const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
          index_cache + ulong(s_base) * ulong(kDsaIdxDim));
      for (uint chunk = tid; chunk < 32u * 16u; chunk += 128u) {
        const uint b_idx = chunk >> 4u;
        reinterpret_cast<threadgroup uint4*>(tile.k)[chunk] =
            (b_idx < n_valid) ? src_u4[chunk] : uint4(0u);
      }
    } else if (s_base >= p.base_len && (s_base - p.base_len) + n_valid <= p.overlay_len) {
      const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
          overlay_index_keys + ulong(s_base - p.base_len) * ulong(kDsaIdxDim));
      for (uint chunk = tid; chunk < 32u * 16u; chunk += 128u) {
        const uint b_idx = chunk >> 4u;
        reinterpret_cast<threadgroup uint4*>(tile.k)[chunk] =
            (b_idx < n_valid) ? src_u4[chunk] : uint4(0u);
      }
    } else {
      for (uint chunk = tid; chunk < 32u * 16u; chunk += 128u) {
        const uint b_idx = chunk >> 4u;
        const uint c_idx = chunk & 15u;
        uint4 data = uint4(0u);
        if (b_idx < n_valid) {
          const device bfloat* kp = nc_dsa_idx_key_ptr(
              s_base + b_idx, seq0, index_cache, overlay_index_keys, block_tables, p);
          if (kp != nullptr) {
            data = reinterpret_cast<const device uint4*>(kp)[c_idx];
          }
        }
        reinterpret_cast<threadgroup uint4*>(tile.k)[chunk] = data;
      }
    }
  } else {
    const uint bs = p.block_size;
    const uint page_idx = s_base / bs;
    const uint page_off = s_base - page_idx * bs;
    if (page_off + n_valid <= bs) {
      int32_t phys_page = -1;
      if (page_idx < p.max_blocks) {
        phys_page = block_tables[ulong(uint(seq0)) * ulong(p.max_blocks) + ulong(page_idx)];
      }
      const bool page_ok = (phys_page >= 0 && uint(phys_page) < p.num_pages);
      const device uint4* src_u4 = page_ok
          ? reinterpret_cast<const device uint4*>(
                index_cache +
                (ulong(uint(phys_page)) * ulong(bs) + ulong(page_off)) * ulong(kDsaIdxDim))
          : nullptr;
      for (uint chunk = tid; chunk < 32u * 16u; chunk += 128u) {
        const uint b_idx = chunk >> 4u;
        reinterpret_cast<threadgroup uint4*>(tile.k)[chunk] =
            (page_ok && b_idx < n_valid) ? src_u4[chunk] : uint4(0u);
      }
    } else {
      for (uint chunk = tid; chunk < 32u * 16u; chunk += 128u) {
        const uint b_idx = chunk >> 4u;
        const uint c_idx = chunk & 15u;
        uint4 data = uint4(0u);
        if (b_idx < n_valid) {
          const ulong off = nc_dsa_idx_key_row_off(s_base + b_idx, seq0, block_tables, p);
          if (off != kDsaInvalidSlot) {
            data = reinterpret_cast<const device uint4*>(index_cache + off)[c_idx];
          }
        }
        reinterpret_cast<threadgroup uint4*>(tile.k)[chunk] = data;
      }
    }
  }
  // Single threadgroup_barrier for the entire kernel: after this, tile.k is read-only
  // and each SG operates independently on its own private `tile.prod[sg]`.
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr ushort M = 16;
  constexpr ushort N = 32;
  constexpr ushort D = 128;
  const uint H_idx = p.H_idx;
  const bool w_is_f32 = (p.flags & 1u) != 0u;

  auto kt = tensor(tile.k, extents<int, D, N>(), array<int, 2>{1, D});
  auto pt = tensor(tile.prod[sg], dextents<int, 2>{N, M}, array<int, 2>{1, N});
  constexpr auto desc = matmul2d_descriptor(
      M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> product;

  for (uint step_off = sg * sg_bq; step_off < n_rows; step_off += wave_q) {
    const uint sub_r0 = r_local0 + step_off;
    const uint sub_q0 = q0 + step_off;
    const uint sub_rows = metal::min(sg_bq, n_rows - step_off);

    uint step_max_sparse = 0u;
    for (uint r = 0u; r < sub_rows; ++r) {
      const int32_t qp = q_positions[sub_q0 + r];
      if (qp >= 0) {
        const uint nk = metal::min(uint(qp) + 1u, p.max_keys);
        if (nk > p.topk) {
          step_max_sparse = metal::max(step_max_sparse, nk);
        }
      }
    }
    if (step_max_sparse <= p.topk || s_base >= step_max_sparse) {
      continue;
    }

    const ulong q_base_row = ulong(sub_q0) * ulong(H_idx);
    device bfloat* q_ptr = const_cast<device bfloat*>(q_idx) + q_base_row * ulong(D);
    if (sub_rows == sg_bq) {
      auto qt = tensor(q_ptr, extents<int, D, M>(), array<int, 2>{1, D});
      auto dots = product.template get_destination_cooperative_tensor<
          decltype(qt), decltype(kt), float>();
      product.run(qt, kt, dots);
      dots.store(pt.template slice<N, M>(0, 0));
    } else {
      tensor<device bfloat, dextents<int, 2>, tensor_inline> qt(
          q_ptr, dextents<int, 2>{D, int(sub_rows * H_idx)}, array<int, 2>{1, D});
      auto dots = product.template get_destination_cooperative_tensor<
          decltype(qt), decltype(kt), float>();
      product.run(qt, kt, dots);
      dots.store(pt.template slice<N, M>(0, 0));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < sub_rows; ++r) {
      const uint q = sub_q0 + r;
      const int32_t qp = q_positions[q];
      if (qp < 0) {
        continue;
      }
      const uint nk = metal::min(uint(qp) + 1u, p.max_keys);
      if (nk <= p.topk || (s_base + lane) >= nk) {
        continue;
      }
      const ulong w_base = ulong(q) * ulong(H_idx);
      float total = 0.0f;
      for (uint h = 0u; h < H_idx; ++h) {
        const float wh = nc_dsa_read_f32(weights_raw, w_base + ulong(h), w_is_f32) * p.scale;
        const float d = tile.prod[sg][(r * H_idx + h) * 32u + lane];
        total += wh * metal::max(d, 0.0f);
      }
      scores[ulong(sub_r0 + r) * ulong(p.score_stride) + ulong(s_base + lane)] = total;
    }
    if (step_off + wave_q < n_rows) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 2a-NAX-Q4. Persistent Q-Resident 4-Row Apple10 NAX Indexer Score
//            (`nemochonk_dsa_indexer_score_nax_q4`)
//            Grid: (ceil(total_q / q4_bq), tile_stride, 1), TG: (128, 1, 1)
//            Targets decode/verify (`Q = 4..47`, e.g. B=1..4 x K=4): each TG
//            owns `q4_bq = min(4, 16 / H_idx)` queries so every B=1..4, K=4
//            sequence gets `all_same_seq == true` (100% NAX!), stages `tile.q`
//            (4 KiB) ONCE, and walks contiguous 32-key tiles with software-
//            pipelined register prefetch and 4-SG cooperative matmul2d(16,32,128).
//            14 KiB TG SRAM (2+ TGs/core), 2 barriers/tile, coalesced 32-lane
//            score writes. Mixed-seq tiles gracefully fall back to coalesced SIMD.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_dsa_indexer_score_nax_q4(
    const device bfloat* q_idx [[buffer(0)]],              // [Q_all, H_idx, 128] (pre-rounded if fp8)
    const device uchar* weights_raw [[buffer(1)]],         // [Q_all, H_idx] BF16 or F32
    const device bfloat* index_cache [[buffer(2)]],        // [nb, block_size, 128] BF16
    const device int32_t* block_tables [[buffer(3)]],      // [num_seqs, max_blocks]
    const device int32_t* q_seq_ids [[buffer(4)]],         // [Q_all]
    const device int32_t* q_positions [[buffer(5)]],       // [Q_all]
    device float* scores [[buffer(6)]],                    // [total_q, score_stride]
    constant NemochonkDsaIndexerParams& p [[buffer(7)]],
    const device bfloat* overlay_index_keys [[buffer(8)]], // [overlay_len, 128] (dummy if 0)
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint bq = p.nax_bq; // min(4, 16 / H_idx)
  const uint r_local0 = group.x * bq;
  if (r_local0 >= p.total_q) {
    return;
  }
  const uint n_rows = metal::min(bq, p.total_q - r_local0);
  const uint q0 = p.q_offset + r_local0;

  const int32_t seq0 = q_seq_ids[q0];
  bool all_same_seq = (seq0 >= 0 && uint(seq0) < p.num_seqs);
  uint max_sparse_keys = 0u;
  for (uint r = 0u; r < n_rows; ++r) {
    if (q_seq_ids[q0 + r] != seq0) {
      all_same_seq = false;
    }
    const int32_t qp = q_positions[q0 + r];
    if (qp >= 0) {
      const uint nk = metal::min(uint(qp) + 1u, p.max_keys);
      if (nk > p.topk) {
        max_sparse_keys = metal::max(max_sparse_keys, nk);
      }
    }
  }
  if (max_sparse_keys <= p.topk) {
    return;
  }

  const uint total_tiles = (max_sparse_keys + kDsaScoreTileKeys - 1u) / kDsaScoreTileKeys;
  const uint grid_stride = (p.tile_stride == 0u) ? total_tiles : p.tile_stride;
  const uint tiles_per_tg = (total_tiles + grid_stride - 1u) / grid_stride;
  const uint tile_begin = group.y * tiles_per_tg;
  const uint tile_end = metal::min(total_tiles, tile_begin + tiles_per_tg);
  if (tile_begin >= tile_end) {
    return;
  }

  const bool fp8_round_q = ((p.flags >> 1u) & 1u) != 0u;
  if (!all_same_seq || fp8_round_q) {
    for (uint tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
      const uint s_base = tile_idx * kDsaScoreTileKeys;
      for (uint r = 0u; r < n_rows; ++r) {
        nc_dsa_indexer_score_row_simd(
            r_local0 + r, q0 + r, s_base, q_idx, weights_raw, index_cache,
            overlay_index_keys, block_tables, q_seq_ids, q_positions, scores, p, lane, sg);
        nc_dsa_indexer_score_row_simd(
            r_local0 + r, q0 + r, s_base, q_idx, weights_raw, index_cache,
            overlay_index_keys, block_tables, q_seq_ids, q_positions, scores, p, lane, sg + 4u);
      }
    }
    return;
  }

  threadgroup NcIdxScoreNaxQ4Tile tile;
  const uint H_idx = p.H_idx;
  const uint total_q_rows = n_rows * H_idx; // <= 16
  const device uint4* q_src = reinterpret_cast<const device uint4*>(
      q_idx + ulong(q0) * ulong(H_idx) * ulong(kDsaIdxDim));
  for (uint chunk = tid; chunk < 16u * 16u; chunk += 128u) {
    const uint row_m = chunk >> 4u;
    reinterpret_cast<threadgroup uint4*>(tile.q)[chunk] =
        (row_m < total_q_rows) ? q_src[chunk] : uint4(0u);
  }

  // Each SG `sg < n_rows` owns query row `sg` across all 32 key columns (`lane = 0..31`).
  const bool w_is_f32 = (p.flags & 1u) != 0u;
  uint my_nk = 0u;
  float4 my_w4 = float4(0.0f);
  if (sg < n_rows) {
    const int32_t qp = q_positions[q0 + sg];
    if (qp >= 0) {
      const uint nk = metal::min(uint(qp) + 1u, p.max_keys);
      if (nk > p.topk) {
        my_nk = nk;
        if (H_idx == 4u) {
          const ulong w_base = ulong(q0 + sg) * 4ul;
          my_w4 = float4(
              nc_dsa_read_f32(weights_raw, w_base + 0ul, w_is_f32) * p.scale,
              nc_dsa_read_f32(weights_raw, w_base + 1ul, w_is_f32) * p.scale,
              nc_dsa_read_f32(weights_raw, w_base + 2ul, w_is_f32) * p.scale,
              nc_dsa_read_f32(weights_raw, w_base + 3ul, w_is_f32) * p.scale);
        }
      }
    }
  }
  const ulong my_score_row = ulong(r_local0 + sg) * ulong(p.score_stride);
  const uint c_idx = tid & 15u;
  const uint bs = p.block_size;
  const bool bs_pow2 = (bs != 0u) && ((bs & (bs - 1u)) == 0u);
  const uint bs_shift = bs_pow2 ? metal::ctz(bs) : 0u;
  const uint bs_mask = bs - 1u;

  auto fetch_k_tile = [&](uint s_base, thread uint4 (&dst)[4]) {
    const uint n_valid = metal::min(kDsaScoreTileKeys, max_sparse_keys - s_base);
    if (p.overlay_len > 0u) {
      if (s_base + n_valid <= p.base_len) {
        const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
            index_cache + ulong(s_base) * ulong(kDsaIdxDim));
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          const uint chunk = tid + i * 128u;
          const uint b_idx = chunk >> 4u;
          dst[i] = (b_idx < n_valid) ? src_u4[chunk] : uint4(0u);
        }
      } else if (s_base >= p.base_len && (s_base - p.base_len) + n_valid <= p.overlay_len) {
        const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
            overlay_index_keys + ulong(s_base - p.base_len) * ulong(kDsaIdxDim));
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          const uint chunk = tid + i * 128u;
          const uint b_idx = chunk >> 4u;
          dst[i] = (b_idx < n_valid) ? src_u4[chunk] : uint4(0u);
        }
      } else {
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          const uint chunk = tid + i * 128u;
          const uint b_idx = chunk >> 4u;
          uint4 data = uint4(0u);
          if (b_idx < n_valid) {
            const device bfloat* kp = nc_dsa_idx_key_ptr(
                s_base + b_idx, seq0, index_cache, overlay_index_keys, block_tables, p);
            if (kp != nullptr) {
              data = reinterpret_cast<const device uint4*>(kp)[c_idx];
            }
          }
          dst[i] = data;
        }
      }
    } else {
      const uint page_idx = bs_pow2 ? (s_base >> bs_shift) : (s_base / bs);
      const uint page_off = bs_pow2 ? (s_base & bs_mask) : (s_base - page_idx * bs);
      if (page_off + n_valid <= bs) {
        int32_t phys_page = -1;
        if (page_idx < p.max_blocks) {
          phys_page = block_tables[ulong(uint(seq0)) * ulong(p.max_blocks) + ulong(page_idx)];
        }
        const bool page_ok = (phys_page >= 0 && uint(phys_page) < p.num_pages);
        const device uint4* src_u4 = page_ok
            ? reinterpret_cast<const device uint4*>(
                  index_cache +
                  (ulong(uint(phys_page)) * ulong(bs) + ulong(page_off)) * ulong(kDsaIdxDim))
            : nullptr;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          const uint chunk = tid + i * 128u;
          const uint b_idx = chunk >> 4u;
          dst[i] = (page_ok && b_idx < n_valid) ? src_u4[chunk] : uint4(0u);
        }
      } else {
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          const uint chunk = tid + i * 128u;
          const uint b_idx = chunk >> 4u;
          uint4 data = uint4(0u);
          if (b_idx < n_valid) {
            const ulong off = nc_dsa_idx_key_row_off(s_base + b_idx, seq0, block_tables, p);
            if (off != kDsaInvalidSlot) {
              data = reinterpret_cast<const device uint4*>(index_cache + off)[c_idx];
            }
          }
          dst[i] = data;
        }
      }
    }
  };

  constexpr ushort M = 16;
  constexpr ushort N = 32;
  constexpr ushort D = 128;
  auto qt = tensor(tile.q, extents<int, D, M>(), array<int, 2>{1, D});
  auto kt = tensor(tile.k, extents<int, D, N>(), array<int, 2>{1, D});
  auto pt = tensor(tile.prod, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  constexpr auto desc = matmul2d_descriptor(
      M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> product;

  uint4 cur_k[4];
  fetch_k_tile(tile_begin * kDsaScoreTileKeys, cur_k);
#pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    reinterpret_cast<threadgroup uint4*>(tile.k)[tid + i * 128u] = cur_k[i];
  }
  // Publishes one-time `tile.q` and first `tile.k`.
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
    const uint s_base = tile_idx * kDsaScoreTileKeys;
    const bool has_next = (tile_idx + 1u) < tile_end;
    uint4 next_k[4];
    if (has_next) {
      fetch_k_tile(s_base + kDsaScoreTileKeys, next_k);
    }

    auto dots = product.template get_destination_cooperative_tensor<
        decltype(qt), decltype(kt), float>();
    product.run(qt, kt, dots);
    dots.store(pt.template slice<N, M>(0, 0));
    // Publishes `tile.prod` AND guarantees all 4 SGs finished reading `tile.k`.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_next) {
#pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        reinterpret_cast<threadgroup uint4*>(tile.k)[tid + i * 128u] = next_k[i];
      }
    }

    if (my_nk > 0u && (s_base + lane) < my_nk) {
      float total = 0.0f;
      if (H_idx == 4u) {
        const uint pbase = sg * 4u * 32u + lane;
        total = my_w4.x * metal::max(tile.prod[pbase + 0u * 32u], 0.0f) +
                my_w4.y * metal::max(tile.prod[pbase + 1u * 32u], 0.0f) +
                my_w4.z * metal::max(tile.prod[pbase + 2u * 32u], 0.0f) +
                my_w4.w * metal::max(tile.prod[pbase + 3u * 32u], 0.0f);
      } else {
        const ulong w_base = ulong(q0 + sg) * ulong(H_idx);
        for (uint h = 0u; h < H_idx; ++h) {
          const float wh = nc_dsa_read_f32(weights_raw, w_base + ulong(h), w_is_f32) * p.scale;
          const float d = tile.prod[(sg * H_idx + h) * 32u + lane];
          total += wh * metal::max(d, 0.0f);
        }
      }
      scores[my_score_row + ulong(s_base + lane)] = total;
    }

    if (has_next) {
      // Publishes next `tile.k` AND ensures all threads finished reading `tile.prod`.
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
#endif

// ============================================================================
// 2b. Signed-Float 3-Pass 11-Bit Radix GPU Top-K Select
//     (`nemochonk_dsa_indexer_select_radix11`)
//     Grid: (total_q, 1, 1), TG: (tg_threads, 1, 1) (power of 2 <= 1024)
//     Handles negative, zero, and positive FP32 scores via full 32-bit
//     order-preserving IEEE-754 bijection (11 + 11 + 10 = 32 bits).
//     Emits strictly ascending key positions with earliest-ID tie-breaking,
//     padded with -1 when (q_pos + 1) < topk.
// ============================================================================
namespace {

constant constexpr uint kNcRadixBits = 11u;
constant constexpr uint kNcRadixBins = 1u << kNcRadixBits;                        // 2048
constant constexpr uint kNcRadixCandidates = 5888u;
constant constexpr uint kNcRadixSharedWords = kNcRadixBins + kNcRadixCandidates;  // 7936 uints = 31 KiB
constant constexpr uint kNcScatterTgMaxWords = kNcRadixSharedWords / 2u;          // 3968 words = 126,976 keys!
constant constexpr uint kNcPass1CacheElems = 16u;
constant constexpr uint kNcPass1ContigCacheElems = 48u; // Up to 49,152 keys cached in regs (1 DRAM read vs 3!)

inline uint nc_float_to_ordered_u32(float v) {
  if (metal::isnan(v)) {
    return 0u;
  }
  if (v == 0.0f) {
    return 0x80000000u;
  }
  const uint u = as_type<uint>(v);
  const uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

inline void nc_radix11_hist_add_simd(
    threadgroup atomic_uint* hist,
    bool active,
    uint bin,
    uint lane) {
  uint rem = uint(static_cast<simd_vote::vote_t>(simd_ballot(active)));
#pragma unroll
  for (uint peel = 0u; peel < 5u && rem != 0u; ++peel) {
    const uint leader = ctz(rem);
    const uint leader_bin = simd_shuffle(bin, ushort(leader));
    const bool hit = active && (bin == leader_bin);
    const uint h_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    if (lane == leader) {
      atomic_fetch_add_explicit(&hist[leader_bin], popcount(h_mask), memory_order_relaxed);
    }
    if (hit) {
      active = false;
    }
    rem &= ~h_mask;
  }
  if (active) {
    atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
  }
}

struct NcRadix11Shared {
  alignas(16) uint scratch[kNcRadixSharedWords];
  atomic_uint cand_count;
  uint sg_counts_a[32];
  uint sg_counts_b[32];
  uint thresh_meta[3];
};
static_assert(sizeof(NcRadix11Shared) <= 32768, "NcRadix11Shared must fit in 32KB TG SRAM");

template <bool EmitScores>
__attribute__((always_inline)) inline void nc_radix11_select_contiguous(
    const device float* s,
    uint nb,
    uint base_id,
    uint topk,
    uint tg_threads,
    device int32_t* out_ids,
    device float* out_sc,
    threadgroup NcRadix11Shared& sh,
    uint tid,
    uint lane,
    uint sg) {
  const uint num_sgs = tg_threads >> 5u;
  const uint num_words = (nb + 31u) >> 5u;
  const uint per = (num_words + num_sgs - 1u) / num_sgs;
  const uint w0 = metal::min(sg * per, num_words);
  const uint w1 = metal::min(w0 + per, num_words);
  const uint n_words = w1 - w0;
  const bool cache_pass1 = (per <= kNcPass1ContigCacheElems);

  threadgroup atomic_uint* hist =
      reinterpret_cast<threadgroup atomic_uint*>(&sh.scratch[0]);
  threadgroup uint* candidates = &sh.scratch[kNcRadixBins];
  threadgroup atomic_uint& cand_count = sh.cand_count;
  threadgroup uint* sg_counts_a = sh.sg_counts_a;
  threadgroup uint* sg_counts_b = sh.sg_counts_b;
  threadgroup uint* thresh_meta = sh.thresh_meta;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool all = false;
  bool gathered = false;
  uint pass1_keys[kNcPass1ContigCacheElems];

  // 3-pass radix over full 32-bit unsigned ordered float key: 11 + 11 + 10 bits.
  for (int high = 31; high >= 0 && !all; high -= int(kNcRadixBits)) {
    const uint width = metal::min(kNcRadixBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    const uint bin_mask = bins - 1u;

    for (uint i = tid; i < bins; i += tg_threads) {
      atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gathered) {
      const uint count = atomic_load_explicit(&cand_count, memory_order_relaxed);
      for (uint base = 0u; base < count; base += tg_threads) {
        const uint idx = base + tid;
        const bool in_range = idx < count;
        const uint v = in_range ? candidates[idx] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else if (high == 31 && cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
        const bool in_range = b < nb;
        const uint v = in_range ? nc_float_to_ordered_u32(s[b]) : 0u;
        pass1_keys[wi] = v;
        nc_radix11_hist_add_simd(hist, in_range, (v >> shift) & bin_mask, lane);
      }
    } else if (cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
        const bool in_range = b < nb;
        const uint v = in_range ? pass1_keys[wi] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
        const bool in_range = b < nb;
        const uint v = in_range ? nc_float_to_ordered_u32(s[b]) : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over `bins`.
    const uint run_len = (bins + tg_threads - 1u) / tg_threads;
    uint local = 0u;
    for (uint j = 0u; j < run_len; ++j) {
      const uint below = tid * run_len + j;
      if (below < bins) {
        local += atomic_load_explicit(&hist[bins - 1u - below], memory_order_relaxed);
      }
    }
    const uint inclusive = simd_prefix_inclusive_sum(local);
    if (lane == 31u) {
      sg_counts_a[sg] = inclusive;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint c = (lane < num_sgs) ? sg_counts_a[lane] : 0u;
      const uint exc = simd_prefix_exclusive_sum(c);
      if (lane < num_sgs) {
        sg_counts_a[lane] = exc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint above = (inclusive - local) + sg_counts_a[sg];
    if (above < wanted && above + local >= wanted) {
      for (uint j = 0u; j < run_len; ++j) {
        const uint below = tid * run_len + j;
        if (below < bins) {
          const uint c = atomic_load_explicit(&hist[bins - 1u - below], memory_order_relaxed);
          if (above + c >= wanted) {
            thresh_meta[0] = bins - 1u - below;
            thresh_meta[1] = wanted - above;
            thresh_meta[2] = (c == wanted - above) ? 1u : 0u;
            break;
          }
          above += c;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t_bin = thresh_meta[0];
    prefix |= t_bin << shift;
    prefix_mask |= bin_mask << shift;
    wanted = thresh_meta[1];
    all = thresh_meta[2] != 0u;

    // Pass 1 (and Pass 2 fallback!) compaction into `candidates[0..5888)` whenever
    // the threshold bin fits in TG SRAM and another pass remains (`shift > 0u`).
    if (!gathered && !all && shift > 0u &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kNcRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
        const bool in_range = b < nb;
        const uint v = in_range
            ? (cache_pass1 ? pass1_keys[wi] : nc_float_to_ordered_u32(s[b]))
            : 0u;
        const bool match = in_range && ((v & prefix_mask) == prefix);
        const uint m_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(match)));
        if (m_mask != 0u) {
          const uint leader = ctz(m_mask);
          uint sg_pos = 0u;
          if (lane == leader) {
            sg_pos = atomic_fetch_add_explicit(
                &cand_count, popcount(m_mask), memory_order_relaxed);
          }
          sg_pos = simd_shuffle(sg_pos, ushort(leader));
          if (match) {
            const uint pos = sg_pos + popcount(m_mask & ((1u << lane) - 1u));
            if (pos < kNcRadixCandidates) {
              candidates[pos] = v;
            }
          }
        }
      }
      gathered = true;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2: Ascending scatter.
  threadgroup uint* tg_gt_masks = &sh.scratch[0];
  threadgroup uint* tg_eq_masks = &sh.scratch[kNcScatterTgMaxWords];
  const bool cache_scatter = (num_words <= kNcScatterTgMaxWords);

  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint b = ((w0 + wi) << 5u) + lane;
    const bool valid = b < nb;
    const uint raw_v = valid
        ? (cache_pass1 ? pass1_keys[wi] : nc_float_to_ordered_u32(s[b]))
        : 0u;
    const uint v = raw_v & prefix_mask;
    const bool is_gt = valid && (v > prefix);
    const bool is_eq = valid && (v == prefix);
    const uint g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
    const uint e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter && lane == 0u) {
      tg_gt_masks[w0 + wi] = g_m;
      tg_eq_masks[w0 + wi] = e_m;
    }
  }
  if (lane == 0u) {
    sg_counts_a[sg] = sg_gt;
    sg_counts_b[sg] = sg_eq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint ca = (lane < num_sgs) ? sg_counts_a[lane] : 0u;
    const uint cb = (lane < num_sgs) ? sg_counts_b[lane] : 0u;
    const uint exc_a = simd_prefix_exclusive_sum(ca);
    const uint exc_b = simd_prefix_exclusive_sum(cb);
    if (lane < num_sgs) {
      sg_counts_a[lane] = exc_a;
      sg_counts_b[lane] = exc_b;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint gt_before = sg_counts_a[sg];
  const uint eq_before = sg_counts_b[sg];
  const uint eq_taken_before = all ? eq_before : metal::min(eq_before, wanted);
  uint out_pos = gt_before + eq_taken_before;
  uint eq_seen = eq_before;

  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint b = ((w0 + wi) << 5u) + lane;
    bool is_gt;
    bool is_eq;
    uint eq_mask;
    if (cache_scatter) {
      const uint g_m = tg_gt_masks[w0 + wi];
      eq_mask = tg_eq_masks[w0 + wi];
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const bool valid = b < nb;
      const uint v = valid ? (nc_float_to_ordered_u32(s[b]) & prefix_mask) : 0u;
      is_gt = valid && (v > prefix);
      is_eq = valid && (v == prefix);
      eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    }
    const uint eq_rank = popcount(eq_mask & ((1u << lane) - 1u));
    const bool take = is_gt || (is_eq && (all || (eq_seen + eq_rank < wanted)));
    const uint take_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (take) {
      const uint dst_idx = out_pos + popcount(take_mask & ((1u << lane) - 1u));
      if (dst_idx < topk) {
        out_ids[dst_idx] = int32_t(base_id + b);
        if constexpr (EmitScores) {
          out_sc[dst_idx] = s[b];
        }
      }
    }
    out_pos += popcount(take_mask);
    eq_seen += popcount(eq_mask);
  }
}

} // namespace

[[kernel]] void nemochonk_dsa_indexer_select_radix11(
    const device float* scores [[buffer(0)]],       // [total_q, score_stride]
    const device int32_t* q_positions [[buffer(1)]],// [Q_all]
    device int32_t* out_topk [[buffer(2)]],         // [Q_all, topk]
    constant NemochonkDsaIndexerParams& p [[buffer(3)]],
    uint r_local [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r_local >= p.total_q) {
    return;
  }
  const uint q = p.q_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const int32_t q_pos = q_positions[q];
  const uint nb_raw = (q_pos >= 0) ? (uint(q_pos) + 1u) : 0u;
  const uint nb = metal::min(nb_raw, p.max_keys);
  device int32_t* out_row = out_topk + ulong(q) * ulong(topk);

  // Fast path: dense row (nb <= topk) -> emit [0..nb-1, -1..-1] directly.
  if (nb <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? int32_t(i) : -1;
    }
    return;
  }

  threadgroup NcRadix11Shared sh;
  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);
  nc_radix11_select_contiguous<false>(
      s, nb, 0u, topk, tg_threads, out_row, nullptr, sh, tid, lane, sg);
}

// ============================================================================
// 2c. 2-Stage Parallel Chunked Signed-Float 11-Bit Radix Top-K (`_part` + `_merge`)
//     Stage 1: Grid = (total_q, num_parts, 1), TG = (tg_threads, 1, 1)
//       Each (q, part) selects ascending top-k over contiguous [lo, hi),
//       emitting (cand_ids, cand_scores) padded with (-1, -INFINITY).
//     Stage 2: Grid = (total_q, 1, 1), TG = (tg_threads, 1, 1)
//       Runs signed-float 32-bit radix11 on [0 .. num_parts * topk) with strict
//       `cand_ids >= 0` gating in ALL passes, compaction, and scatter -> 100%
//       bit-exact parity with 1-stage `nemochonk_dsa_indexer_select_radix11`.
// ============================================================================
[[kernel]] void nemochonk_dsa_indexer_select_radix11_part(
    const device float* scores [[buffer(0)]],        // [total_q, score_stride]
    const device int32_t* q_positions [[buffer(1)]], // [Q_all]
    device int32_t* cand_ids [[buffer(2)]],          // [total_q, num_parts * topk]
    device float* cand_scores [[buffer(3)]],         // [total_q, num_parts * topk]
    constant NemochonkDsaIndexerParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r_local = group.x;
  const uint part = group.y;
  if (r_local >= p.total_q || part >= p.num_parts) {
    return;
  }
  const uint q = p.q_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const int32_t q_pos = q_positions[q];
  const uint nb_raw = (q_pos >= 0) ? (uint(q_pos) + 1u) : 0u;
  const uint nb = metal::min(nb_raw, p.max_keys);
  if (nb <= topk) {
    return;
  }

  const uint chunk = (nb + p.num_parts - 1u) / p.num_parts;
  const uint lo = metal::min(part * chunk, nb);
  const uint hi = metal::min(lo + chunk, nb);
  const uint chunk_len = hi - lo;

  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);
  const ulong out_base = (ulong(r_local) * ulong(p.num_parts) + ulong(part)) * ulong(topk);
  device int32_t* out_ids = cand_ids + out_base;
  device float* out_sc = cand_scores + out_base;

  if (chunk_len <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      if (i < chunk_len) {
        out_ids[i] = int32_t(lo + i);
        out_sc[i] = s[lo + i];
      } else {
        out_ids[i] = -1;
        out_sc[i] = -INFINITY;
      }
    }
    return;
  }

  threadgroup NcRadix11Shared sh;
  nc_radix11_select_contiguous<true>(
      s + lo, chunk_len, lo, topk, tg_threads, out_ids, out_sc, sh, tid, lane, sg);
}

[[kernel]] void nemochonk_dsa_indexer_select_radix11_merge(
    const device int32_t* cand_ids [[buffer(0)]],    // [total_q, num_parts * topk]
    const device float* cand_scores [[buffer(1)]],   // [total_q, num_parts * topk]
    const device int32_t* q_positions [[buffer(2)]], // [Q_all]
    device int32_t* out_topk [[buffer(3)]],          // [Q_all, topk]
    constant NemochonkDsaIndexerParams& p [[buffer(4)]],
    uint r_local [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r_local >= p.total_q) {
    return;
  }
  const uint q = p.q_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const int32_t q_pos = q_positions[q];
  const uint nb_raw = (q_pos >= 0) ? (uint(q_pos) + 1u) : 0u;
  const uint nb = metal::min(nb_raw, p.max_keys);
  device int32_t* out_row = out_topk + ulong(q) * ulong(topk);

  // Ragged dense fast path (identical to 1-stage `select_radix11`).
  if (nb <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? int32_t(i) : -1;
    }
    return;
  }

  const uint total_cands = p.num_parts * topk;
  const ulong cand_base = ulong(r_local) * ulong(total_cands);
  const device int32_t* cand_ids_row = cand_ids + cand_base;
  const device float* cand_scores_row = cand_scores + cand_base;

  threadgroup NcRadix11Shared sh;
  const uint num_sgs = tg_threads >> 5u;
  const uint num_words = (total_cands + 31u) >> 5u;
  const uint per = (num_words + num_sgs - 1u) / num_sgs;
  const uint w0 = metal::min(sg * per, num_words);
  const uint w1 = metal::min(w0 + per, num_words);
  const uint n_words = w1 - w0;
  const bool cache_pass1 = (per <= kNcPass1ContigCacheElems);

  threadgroup atomic_uint* hist =
      reinterpret_cast<threadgroup atomic_uint*>(&sh.scratch[0]);
  threadgroup uint* candidates = &sh.scratch[kNcRadixBins];
  threadgroup atomic_uint& cand_count = sh.cand_count;
  threadgroup uint* sg_counts_a = sh.sg_counts_a;
  threadgroup uint* sg_counts_b = sh.sg_counts_b;
  threadgroup uint* thresh_meta = sh.thresh_meta;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool all = false;
  bool gathered = false;
  uint pass1_keys[kNcPass1ContigCacheElems];
  uint pass1_valid_mask = 0u;

  for (int high = 31; high >= 0 && !all; high -= int(kNcRadixBits)) {
    const uint width = metal::min(kNcRadixBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    const uint bin_mask = bins - 1u;

    for (uint i = tid; i < bins; i += tg_threads) {
      atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gathered) {
      const uint count = atomic_load_explicit(&cand_count, memory_order_relaxed);
      for (uint base = 0u; base < count; base += tg_threads) {
        const uint idx = base + tid;
        const bool in_range = idx < count;
        const uint v = in_range ? candidates[idx] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else if (high == 31 && cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = (idx < total_cands) && (cand_ids_row[idx] >= 0);
        const uint v = in_range ? nc_float_to_ordered_u32(cand_scores_row[idx]) : 0u;
        pass1_keys[wi] = v;
        if (in_range) {
          pass1_valid_mask |= (1u << wi);
        }
        nc_radix11_hist_add_simd(hist, in_range, (v >> shift) & bin_mask, lane);
      }
    } else if (cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const bool in_range = ((pass1_valid_mask >> wi) & 1u) != 0u;
        const uint v = in_range ? pass1_keys[wi] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = (idx < total_cands) && (cand_ids_row[idx] >= 0);
        const uint v = in_range ? nc_float_to_ordered_u32(cand_scores_row[idx]) : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint run_len = (bins + tg_threads - 1u) / tg_threads;
    uint local = 0u;
    for (uint j = 0u; j < run_len; ++j) {
      const uint below = tid * run_len + j;
      if (below < bins) {
        local += atomic_load_explicit(&hist[bins - 1u - below], memory_order_relaxed);
      }
    }
    const uint inclusive = simd_prefix_inclusive_sum(local);
    if (lane == 31u) {
      sg_counts_a[sg] = inclusive;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint c = (lane < num_sgs) ? sg_counts_a[lane] : 0u;
      const uint exc = simd_prefix_exclusive_sum(c);
      if (lane < num_sgs) {
        sg_counts_a[lane] = exc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint above = (inclusive - local) + sg_counts_a[sg];
    if (above < wanted && above + local >= wanted) {
      for (uint j = 0u; j < run_len; ++j) {
        const uint below = tid * run_len + j;
        if (below < bins) {
          const uint c = atomic_load_explicit(&hist[bins - 1u - below], memory_order_relaxed);
          if (above + c >= wanted) {
            thresh_meta[0] = bins - 1u - below;
            thresh_meta[1] = wanted - above;
            thresh_meta[2] = (c == wanted - above) ? 1u : 0u;
            break;
          }
          above += c;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t_bin = thresh_meta[0];
    prefix |= t_bin << shift;
    prefix_mask |= bin_mask << shift;
    wanted = thresh_meta[1];
    all = thresh_meta[2] != 0u;

    if (!gathered && !all && shift > 0u &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kNcRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = cache_pass1
            ? (((pass1_valid_mask >> wi) & 1u) != 0u)
            : ((idx < total_cands) && (cand_ids_row[idx] >= 0));
        const uint v = in_range
            ? (cache_pass1 ? pass1_keys[wi] : nc_float_to_ordered_u32(cand_scores_row[idx]))
            : 0u;
        const bool match = in_range && ((v & prefix_mask) == prefix);
        const uint m_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(match)));
        if (m_mask != 0u) {
          const uint leader = ctz(m_mask);
          uint sg_pos = 0u;
          if (lane == leader) {
            sg_pos = atomic_fetch_add_explicit(
                &cand_count, popcount(m_mask), memory_order_relaxed);
          }
          sg_pos = simd_shuffle(sg_pos, ushort(leader));
          if (match) {
            const uint pos = sg_pos + popcount(m_mask & ((1u << lane) - 1u));
            if (pos < kNcRadixCandidates) {
              candidates[pos] = v;
            }
          }
        }
      }
      gathered = true;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2: Ascending scatter over [0..total_cands). Valid `cand_ids_row` entries
  // are already strictly ascending in logical key ID across and within partitions!
  threadgroup uint* tg_gt_masks = &sh.scratch[0];
  threadgroup uint* tg_eq_masks = &sh.scratch[kNcScatterTgMaxWords];
  const bool cache_scatter = (num_words <= kNcScatterTgMaxWords);

  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint idx = ((w0 + wi) << 5u) + lane;
    const bool valid = cache_pass1
        ? (((pass1_valid_mask >> wi) & 1u) != 0u)
        : ((idx < total_cands) && (cand_ids_row[idx] >= 0));
    const uint raw_v = valid
        ? (cache_pass1 ? pass1_keys[wi] : nc_float_to_ordered_u32(cand_scores_row[idx]))
        : 0u;
    const uint v = raw_v & prefix_mask;
    const bool is_gt = valid && (v > prefix);
    const bool is_eq = valid && (v == prefix);
    const uint g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
    const uint e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter && lane == 0u) {
      tg_gt_masks[w0 + wi] = g_m;
      tg_eq_masks[w0 + wi] = e_m;
    }
  }
  if (lane == 0u) {
    sg_counts_a[sg] = sg_gt;
    sg_counts_b[sg] = sg_eq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint ca = (lane < num_sgs) ? sg_counts_a[lane] : 0u;
    const uint cb = (lane < num_sgs) ? sg_counts_b[lane] : 0u;
    const uint exc_a = simd_prefix_exclusive_sum(ca);
    const uint exc_b = simd_prefix_exclusive_sum(cb);
    if (lane < num_sgs) {
      sg_counts_a[lane] = exc_a;
      sg_counts_b[lane] = exc_b;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint gt_before = sg_counts_a[sg];
  const uint eq_before = sg_counts_b[sg];
  const uint eq_taken_before = all ? eq_before : metal::min(eq_before, wanted);
  uint out_pos = gt_before + eq_taken_before;
  uint eq_seen = eq_before;

  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint idx = ((w0 + wi) << 5u) + lane;
    bool is_gt;
    bool is_eq;
    uint eq_mask;
    if (cache_scatter) {
      const uint g_m = tg_gt_masks[w0 + wi];
      eq_mask = tg_eq_masks[w0 + wi];
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const bool valid = (idx < total_cands) && (cand_ids_row[idx] >= 0);
      const uint v = valid ? (nc_float_to_ordered_u32(cand_scores_row[idx]) & prefix_mask) : 0u;
      is_gt = valid && (v > prefix);
      is_eq = valid && (v == prefix);
      eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    }
    const uint eq_rank = popcount(eq_mask & ((1u << lane) - 1u));
    const bool take = is_gt || (is_eq && (all || (eq_seen + eq_rank < wanted)));
    const uint take_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (take) {
      const uint dst_idx = out_pos + popcount(take_mask & ((1u << lane) - 1u));
      if (dst_idx < topk) {
        out_row[dst_idx] = cand_ids_row[idx];
      }
    }
    out_pos += popcount(take_mask);
    eq_seen += popcount(eq_mask);
  }
}

// ============================================================================
// 3. Paged Sparse / Dense MQA (H_kv = 1, D = 256, BF16 & INT8)
//    Stage 1 (Split-K): 2 Q-heads/TG (`head_groups = ceil(H_q / 2)` = 8 for H_q=16)
//             Grid: (Q, head_groups, k_splits), TG: (256, 1, 1) (8 SGs)
//    Stage 2 (Reduce): Reduce across k_splits (skipped when k_splits == 1).
//             Grid: (Q, H_q, 1), TG: (256, 1, 1)
// ============================================================================
namespace {

inline bool dsa_resolve_kv_slot(
    int32_t key_pos,
    int32_t seq_id,
    const device int32_t* block_tables,
    constant NemochonkDsaMqaParams& p,
    thread ulong& slot_out) {
  if (key_pos < 0 || seq_id < 0 || uint(seq_id) >= p.num_seqs) {
    return false;
  }
  const uint page_idx = uint(key_pos) / p.block_size;
  if (page_idx >= p.max_blocks) {
    return false;
  }
  const int32_t phys_page =
      block_tables[ulong(uint(seq_id)) * ulong(p.max_blocks) + ulong(page_idx)];
  if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
    return false;
  }
  const uint page_off = uint(key_pos) - page_idx * p.block_size;
  slot_out = ulong(uint(phys_page)) * ulong(p.block_size) + ulong(page_off);
  return true;
}

template <bool IS_INT8>
inline void dsa_load_kv8(
    const device uchar* pool,
    const device float* scales,
    ulong slot,
    uint lane,
    thread float (&reg)[8]) {
  const ulong elem_off = slot * ulong(kDsaHeadDim) + ulong(lane * 8u);
  if constexpr (IS_INT8) {
    const float sc = scales[slot];
    const device int8_t* ptr = reinterpret_cast<const device int8_t*>(pool) + elem_off;
    const char4 c0 = *reinterpret_cast<const device char4*>(ptr);
    const char4 c1 = *reinterpret_cast<const device char4*>(ptr + 4ul);
    reg[0] = float(bfloat(float(c0.x) * sc));
    reg[1] = float(bfloat(float(c0.y) * sc));
    reg[2] = float(bfloat(float(c0.z) * sc));
    reg[3] = float(bfloat(float(c0.w) * sc));
    reg[4] = float(bfloat(float(c1.x) * sc));
    reg[5] = float(bfloat(float(c1.y) * sc));
    reg[6] = float(bfloat(float(c1.z) * sc));
    reg[7] = float(bfloat(float(c1.w) * sc));
  } else {
    const device bfloat* ptr = reinterpret_cast<const device bfloat*>(pool) + elem_off;
    const ushort4 u0 = *reinterpret_cast<const device ushort4*>(ptr);
    const ushort4 u1 = *reinterpret_cast<const device ushort4*>(ptr + 4ul);
    const float4 f0 = float4(as_type<bfloat4>(u0));
    const float4 f1 = float4(as_type<bfloat4>(u1));
    reg[0] = f0.x; reg[1] = f0.y; reg[2] = f0.z; reg[3] = f0.w;
    reg[4] = f1.x; reg[5] = f1.y; reg[6] = f1.z; reg[7] = f1.w;
  }
}

template <bool IS_INT8>
inline void dsa_mqa_accum_key_2h(
    ulong slot,
    const device uchar* key_cache,
    const device uchar* value_cache,
    const device float* k_scales,
    const device float* v_scales,
    float sm_scale,
    uint n_heads,
    const thread bfloat4 (&q)[2][2],
    thread float (&kvreg)[8],
    thread float (&o)[2][8],
    thread float (&max_score)[2],
    thread float (&sum_exp)[2],
    uint lane) {
  dsa_load_kv8<IS_INT8>(key_cache, k_scales, slot, lane, kvreg);
  float scores[2];
#pragma unroll
  for (uint h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const float4 q0 = float4(q[h][0]);
      const float4 q1 = float4(q[h][1]);
      const float dot_v =
          q0.x * kvreg[0] + q0.y * kvreg[1] + q0.z * kvreg[2] + q0.w * kvreg[3] +
          q1.x * kvreg[4] + q1.y * kvreg[5] + q1.z * kvreg[6] + q1.w * kvreg[7];
      scores[h] = simd_sum(dot_v) * sm_scale;
    }
  }

  dsa_load_kv8<IS_INT8>(value_cache, v_scales, slot, lane, kvreg);
#pragma unroll
  for (uint h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const float sc = scores[h];
      const float new_max = metal::max(max_score[h], sc);
      const float factor =
          (sum_exp[h] > 0.0f) ? metal::precise::exp(max_score[h] - new_max) : 0.0f;
      const float exp_sc = metal::precise::exp(sc - new_max);
      max_score[h] = new_max;
      sum_exp[h] = sum_exp[h] * factor + exp_sc;
#pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        o[h][j] = o[h][j] * factor + exp_sc * kvreg[j];
      }
    }
  }
}

template <bool IS_INT8>
inline void nemochonk_dsa_paged_mqa_splitk_impl(
    const device bfloat* q_in,
    const device uchar* key_cache,
    const device uchar* value_cache,
    const device float* k_scales,
    const device float* v_scales,
    const device int32_t* block_tables,
    const device int32_t* q_seq_ids,
    const device int32_t* q_positions,
    const device int32_t* topk_indices,
    device bfloat* out,
    device float* partial_o,
    device float* partial_m,
    device float* partial_l,
    constant NemochonkDsaMqaParams& p,
    threadgroup float* tg_o,
    threadgroup float* tg_max,
    threadgroup float* tg_sum,
    uint3 group,
    uint tid,
    uint lane,
    uint sg) {
  const uint q_idx = group.x;
  const uint head_group = group.y;
  const uint split_idx = group.z;
  if (q_idx >= p.Q || head_group >= p.head_groups || split_idx >= p.k_splits) {
    return;
  }

  const uint h_base = head_group * 2u;
  const uint n_heads = metal::min(2u, p.H_q - h_base);
  const int32_t seq_id = q_seq_ids[q_idx];
  const int32_t q_pos = q_positions[q_idx];
  const bool use_sparse = ((p.flags >> 1u) & 1u) != 0u;

  bfloat4 q_reg[2][2];
  float o_acc[2][8];
  float max_sc[2];
  float sum_ex[2];
  float kvreg[8];

#pragma unroll
  for (uint h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const ulong q_off =
          (ulong(q_idx) * ulong(p.H_q) + ulong(h_base + h)) * ulong(kDsaHeadDim) +
          ulong(lane * 8u);
      const device ushort4* qptr = reinterpret_cast<const device ushort4*>(q_in + q_off);
      q_reg[h][0] = as_type<bfloat4>(qptr[0]);
      q_reg[h][1] = as_type<bfloat4>(qptr[1]);
    } else {
      q_reg[h][0] = bfloat4(bfloat(0.0f));
      q_reg[h][1] = bfloat4(bfloat(0.0f));
    }
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      o_acc[h][j] = 0.0f;
    }
    max_sc[h] = -INFINITY;
    sum_ex[h] = 0.0f;
  }

  if (q_pos >= 0 && seq_id >= 0 && uint(seq_id) < p.num_seqs) {
    if (use_sparse) {
      const uint total_items = p.topk;
      const uint chunk = (total_items + p.k_splits - 1u) / p.k_splits;
      const uint s_begin = metal::min(split_idx * chunk, total_items);
      const uint s_end = metal::min(s_begin + chunk, total_items);
      const device int32_t* tk_row = topk_indices + ulong(q_idx) * ulong(p.topk);
      for (uint idx = s_begin + sg; idx < s_end; idx += 8u) {
        const int32_t key_pos = tk_row[idx];
        if (key_pos < 0 || key_pos > q_pos) {
          continue;
        }
        ulong slot = 0ul;
        if (dsa_resolve_kv_slot(key_pos, seq_id, block_tables, p, slot)) {
          dsa_mqa_accum_key_2h<IS_INT8>(
              slot, key_cache, value_cache, k_scales, v_scales, p.sm_scale,
              n_heads, q_reg, kvreg, o_acc, max_sc, sum_ex, lane);
        }
      }
    } else {
      const uint num_keys = metal::min(uint(q_pos) + 1u, p.max_keys);
      const uint chunk = (num_keys + p.k_splits - 1u) / p.k_splits;
      const uint k_begin = metal::min(split_idx * chunk, num_keys);
      const uint k_end = metal::min(k_begin + chunk, num_keys);
      for (uint key_pos = k_begin + sg; key_pos < k_end; key_pos += 8u) {
        ulong slot = 0ul;
        if (dsa_resolve_kv_slot(int32_t(key_pos), seq_id, block_tables, p, slot)) {
          dsa_mqa_accum_key_2h<IS_INT8>(
              slot, key_cache, value_cache, k_scales, v_scales, p.sm_scale,
              n_heads, q_reg, kvreg, o_acc, max_sc, sum_ex, lane);
        }
      }
    }
  }

  // Reduce across the 8 SGs one Q head at a time (8 KiB TG SRAM).
  for (uint h = 0u; h < n_heads; ++h) {
    if (lane == 0u) {
      tg_max[sg] = max_sc[h];
      tg_sum[sg] = sum_ex[h];
    }
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      tg_o[sg * kDsaHeadDim + lane * 8u + j] = o_acc[h][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -INFINITY;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      if (tg_sum[s] > 0.0f) {
        g_max = metal::max(g_max, tg_max[s]);
      }
    }
    float total_sum = 0.0f;
    float total_o = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      if (tg_sum[s] > 0.0f) {
        const float f = metal::precise::exp(tg_max[s] - g_max);
        total_sum += tg_sum[s] * f;
        total_o += tg_o[s * kDsaHeadDim + tid] * f;
      }
    }

    const uint head = h_base + h;
    if (p.k_splits == 1u) {
      const float val = (total_sum > 0.0f) ? (total_o / total_sum) : 0.0f;
      out[(ulong(q_idx) * ulong(p.H_q) + ulong(head)) * ulong(kDsaHeadDim) + ulong(tid)] =
          bfloat(val);
    } else {
      const ulong p_slot =
          (ulong(q_idx) * ulong(p.H_q) + ulong(head)) * ulong(p.k_splits) + ulong(split_idx);
      partial_o[p_slot * ulong(kDsaHeadDim) + ulong(tid)] = total_o;
      if (tid == 0u) {
        partial_m[p_slot] = g_max;
        partial_l[p_slot] = total_sum;
      }
    }
    if (h + 1u < n_heads) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 4. Tiled Apple10 NAX Prefill MQA Helpers (Dense BQ=4x16=64 & Sparse BQ=1x16=16)
// ============================================================================
#if __METAL_VERSION__ >= 400

template <bool IS_INT8, uint Threads>
inline void dsa_nax_gather_kv_bf16(
    threadgroup bfloat* stage,
    const threadgroup ulong* slots,
    const device uchar* pool,
    const device float* scales,
    uint tid) {
  // 32 tokens x 256 elements = 1024 chunks of 8 elements (16 bytes BF16 / 8 bytes I8).
  for (uint chunk = tid; chunk < kDsaNaxBk * 32u; chunk += Threads) {
    const uint tok = chunk >> 5u;
    const uint col8 = chunk & 31u;
    const ulong slot = slots[tok];
    uint4 out_u4 = uint4(0u);
    if (slot != kDsaInvalidSlot) {
      const ulong elem_off = slot * ulong(kDsaHeadDim) + ulong(col8 * 8u);
      if constexpr (IS_INT8) {
        const float sc = scales[slot];
        const device int8_t* src = reinterpret_cast<const device int8_t*>(pool) + elem_off;
        const char4 c0 = *reinterpret_cast<const device char4*>(src);
        const char4 c1 = *reinterpret_cast<const device char4*>(src + 4ul);
        const bfloat4 b0 = bfloat4(
            bfloat(float(c0.x) * sc), bfloat(float(c0.y) * sc),
            bfloat(float(c0.z) * sc), bfloat(float(c0.w) * sc));
        const bfloat4 b1 = bfloat4(
            bfloat(float(c1.x) * sc), bfloat(float(c1.y) * sc),
            bfloat(float(c1.z) * sc), bfloat(float(c1.w) * sc));
        const uint2 lo = as_type<uint2>(b0);
        const uint2 hi = as_type<uint2>(b1);
        out_u4 = uint4(lo.x, lo.y, hi.x, hi.y);
      } else {
        out_u4 = reinterpret_cast<const device uint4*>(
            reinterpret_cast<const device bfloat*>(pool) + elem_off)[0];
      }
    }
    reinterpret_cast<threadgroup uint4*>(stage)[chunk] = out_u4;
  }
}

struct NcDsaDenseNaxScratch {
  alignas(16) bfloat stage[kDsaNaxBk * kDsaHeadDim];     // 16,384 B
  alignas(16) float scores[kDsaNaxDenseM * kDsaNaxBk];   //  8,192 B
  alignas(16) bfloat probs[kDsaNaxDenseM * kDsaNaxBk];   //  4,096 B
  alignas(16) ulong slots[kDsaNaxBk];                    //    256 B
  alignas(16) float row_max[kDsaNaxDenseM];              //    256 B
  alignas(16) float row_sum[kDsaNaxDenseM];              //    256 B
  alignas(16) float prev_scale[kDsaNaxDenseM];           //    256 B
  atomic_uint rescale;                                   //      4 B
};

template <bool IS_INT8>
inline void nemochonk_dsa_paged_mqa_prefill_dense_nax_impl(
    const device bfloat* q_in,
    const device uchar* key_cache,
    const device uchar* value_cache,
    const device float* k_scales,
    const device float* v_scales,
    const device int32_t* block_tables,
    const device int32_t* q_seq_ids,
    const device int32_t* q_positions,
    device bfloat* out,
    constant NemochonkDsaMqaParams& p,
    threadgroup NcDsaDenseNaxScratch& scratch,
    uint tile_idx,
    uint tid,
    uint lane,
    uint sg) {
  const uint tile_q0 = tile_idx * kDsaNaxDenseBq;
  if (tile_q0 >= p.Q) {
    return;
  }
  const uint active_rows = metal::min(kDsaNaxDenseBq, p.Q - tile_q0);
  const int32_t seq0 = q_seq_ids[tile_q0];
  bool same_seq = (seq0 >= 0 && uint(seq0) < p.num_seqs);
  int32_t q_pos_local[kDsaNaxDenseBq] = {-1, -1, -1, -1};
  uint max_num_keys = 0u;
  for (uint r = 0u; r < active_rows; ++r) {
    if (q_seq_ids[tile_q0 + r] != seq0) {
      same_seq = false;
    }
    const int32_t qp = q_positions[tile_q0 + r];
    q_pos_local[r] = qp;
    if (qp >= 0) {
      max_num_keys = metal::max(max_num_keys, metal::min(uint(qp) + 1u, p.max_keys));
    }
  }

  // Fallback for mixed-seq packed batches or invalid seq0: 8 SGs x 2 heads = 16 heads!
  if (!same_seq) {
    const uint h_base = sg * 2u;
    for (uint r = 0u; r < active_rows; ++r) {
      const uint q_idx = tile_q0 + r;
      const int32_t sid = q_seq_ids[q_idx];
      const int32_t qp = q_pos_local[r];
      bfloat4 q_reg[2][2];
      float o_acc[2][8];
      float max_sc[2] = {-INFINITY, -INFINITY};
      float sum_ex[2] = {0.0f, 0.0f};
      float kvreg[8];
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const ulong q_off =
            (ulong(q_idx) * ulong(kDsaNaxPrefillHq) + ulong(h_base + h)) * ulong(kDsaHeadDim) +
            ulong(lane * 8u);
        const device ushort4* qptr = reinterpret_cast<const device ushort4*>(q_in + q_off);
        q_reg[h][0] = as_type<bfloat4>(qptr[0]);
        q_reg[h][1] = as_type<bfloat4>(qptr[1]);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          o_acc[h][j] = 0.0f;
        }
      }
      if (qp >= 0 && sid >= 0 && uint(sid) < p.num_seqs) {
        const uint nk = metal::min(uint(qp) + 1u, p.max_keys);
        for (uint kp = 0u; kp < nk; ++kp) {
          ulong slot = 0ul;
          if (dsa_resolve_kv_slot(int32_t(kp), sid, block_tables, p, slot)) {
            dsa_mqa_accum_key_2h<IS_INT8>(
                slot, key_cache, value_cache, k_scales, v_scales, p.sm_scale,
                2u, q_reg, kvreg, o_acc, max_sc, sum_ex, lane);
          }
        }
      }
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const float denom = sum_ex[h];
        const ulong o_off =
            (ulong(q_idx) * ulong(kDsaNaxPrefillHq) + ulong(h_base + h)) * ulong(kDsaHeadDim) +
            ulong(lane * 8u);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          out[o_off + ulong(j)] = bfloat(denom > 0.0f ? (o_acc[h][j] / denom) : 0.0f);
        }
      }
    }
    return;
  }

  if (max_num_keys == 0u) {
    const uint total_out = active_rows * kDsaNaxPrefillHq * kDsaHeadDim;
    device bfloat* o_base =
        out + ulong(tile_q0) * ulong(kDsaNaxPrefillHq * kDsaHeadDim);
    for (uint i = tid; i < total_out; i += 256u) {
      o_base[i] = bfloat(0.0f);
    }
    return;
  }

  if (tid < kDsaNaxDenseM) {
    scratch.row_max[tid] = -INFINITY;
    scratch.row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr ushort M = kDsaNaxDenseM;
  constexpr ushort N = kDsaNaxBk;
  constexpr ushort D = kDsaHeadDim;

  device bfloat* q_tile_ptr =
      const_cast<device bfloat*>(q_in) + ulong(tile_q0) * ulong(kDsaNaxPrefillHq * kDsaHeadDim);
  const int active_m = int(active_rows * kDsaNaxPrefillHq);
  auto qt_full = tensor(q_tile_ptr, extents<int, D, M>(), array<int, 2>{1, D});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> qt_dyn(
      q_tile_ptr, dextents<int, 2>{D, active_m}, array<int, 2>{1, D});

  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probs, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);

  constexpr auto qk_desc = matmul2d_descriptor(
      M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(
      M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> qk;
  matmul2d<pv_desc, execution_simdgroups<8>> pv;

  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(stage0), float>();
  const bool running_full = (uint(running.get_capacity()) * 256u) == (uint(M) * uint(D));
#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (running_full || running.is_valid_element(i)) {
      running[i] = 0.0f;
    }
  }

  const uint fused_row = tid >> 2u;   // 0..63
  const uint lane_in_row = tid & 3u;  // 0..3 (4 consecutive lanes in same SG!)
  const uint col0 = lane_in_row * 8u; // 8 keys per lane
  const uint local_q = fused_row >> 4u;
  const int32_t qp_self = (local_q < active_rows) ? q_pos_local[local_q] : -1;

  for (uint k_base = 0u; k_base < max_num_keys; k_base += kDsaNaxBk) {
    if (tid < kDsaNaxBk) {
      const uint kp = k_base + tid;
      ulong slot = kDsaInvalidSlot;
      if (kp < max_num_keys) {
        dsa_resolve_kv_slot(int32_t(kp), seq0, block_tables, p, slot);
      }
      scratch.slots[tid] = slot;
    }
    if (tid == 0u) {
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dsa_nax_gather_kv_bf16<IS_INT8, 256u>(
        scratch.stage, scratch.slots, key_cache, k_scales, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_rows == kDsaNaxDenseBq) {
      auto step_scores = qk.template get_destination_cooperative_tensor<
          decltype(qt_full), decltype(stage0), float>();
      qk.run(qt_full, stage0, step_scores);
      step_scores.store(st.template slice<N, M>(0, 0));
    } else {
      auto step_scores = qk.template get_destination_cooperative_tensor<
          decltype(qt_dyn), decltype(stage0), float>();
      qk.run(qt_dyn, stage0, step_scores);
      step_scores.store(st.template slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap V gather into `scratch.stage` with online FP32 softmax over `scratch.scores`.
    dsa_nax_gather_kv_bf16<IS_INT8, 256u>(
        scratch.stage, scratch.slots, value_cache, v_scales, tid);

    uint allowed = 0u;
    float sc[8];
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      const uint c = col0 + j;
      const uint kp = k_base + c;
      const bool ok =
          (qp_self >= 0) && (kp <= uint(qp_self)) && (kp < p.max_keys) &&
          (scratch.slots[c] != kDsaInvalidSlot);
      if (ok) {
        allowed |= (1u << j);
        sc[j] = scratch.scores[fused_row * kDsaNaxBk + c] * p.sm_scale;
      } else {
        sc[j] = -INFINITY;
      }
    }

    float local_max = -INFINITY;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      local_max = metal::max(local_max, sc[j]);
    }
    local_max = metal::max(local_max, simd_shuffle_xor(local_max, ushort(1)));
    local_max = metal::max(local_max, simd_shuffle_xor(local_max, ushort(2)));

    const float prev_max = scratch.row_max[fused_row];
    const float next_max = metal::max(prev_max, local_max);

    float prob[8];
    float local_sum = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      prob[j] = ((allowed >> j) & 1u) ? metal::precise::exp(sc[j] - next_max) : 0.0f;
      local_sum += prob[j];
    }
    local_sum += simd_shuffle_xor(local_sum, ushort(1));
    local_sum += simd_shuffle_xor(local_sum, ushort(2));

    if (lane_in_row == 0u) {
      const float rsc =
          (next_max == -INFINITY || prev_max == -INFINITY || next_max == prev_max)
              ? 1.0f
              : metal::precise::exp(prev_max - next_max);
      scratch.prev_scale[fused_row] = rsc;
      scratch.row_sum[fused_row] = scratch.row_sum[fused_row] * rsc + local_sum;
      scratch.row_max[fused_row] = next_max;
      if (rsc != 1.0f) {
        atomic_store_explicit(&scratch.rescale, 1u, memory_order_relaxed);
      }
    }
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      scratch.probs[fused_row * kDsaNaxBk + col0 + j] = bfloat(prob[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed) != 0u) {
#pragma unroll
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running_full && !running.is_valid_element(i)) {
          continue;
        }
        auto coords = running.get_multidimensional_index(i);
        running[i] *= scratch.prev_scale[uint(coords[1])];
      }
    }
    pv.run(p0, stage0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!running_full && !running.is_valid_element(i)) {
      continue;
    }
    auto coords = running.get_multidimensional_index(i);
    const uint d = uint(coords[0]);
    const uint frow = uint(coords[1]);
    const uint lq = frow >> 4u;
    if (lq >= active_rows) {
      continue;
    }
    const uint head = frow & 15u;
    const float denom = scratch.row_sum[frow];
    const float val = (denom > 0.0f) ? (running[i] / denom) : 0.0f;
    out[(ulong(tile_q0 + lq) * ulong(kDsaNaxPrefillHq) + ulong(head)) * ulong(kDsaHeadDim) +
        ulong(d)] = bfloat(val);
  }
}

struct NcDsaDenseDirectScratch {
  alignas(16) float scores[kDsaNaxDenseM * kDsaNaxBk];   //  8,192 B
  alignas(16) bfloat probs[kDsaNaxDenseM * kDsaNaxBk];   //  4,096 B
  alignas(16) float row_max[kDsaNaxDenseM];              //    256 B
  alignas(16) float row_sum[kDsaNaxDenseM];              //    256 B
  alignas(16) float prev_scale[kDsaNaxDenseM];           //    256 B
  atomic_uint rescale;                                   //      4 B
};
static_assert(sizeof(NcDsaDenseDirectScratch) <= 16384u,
              "NcDsaDenseDirectScratch must stay <= 16 KiB for 2 TGs/core");

// Direct-device BF16 dense prefill NAX: when each 32-token tile lies inside one
// contiguous physical page (block_size % 32 == 0 or max_blocks == 1), read K/V
// directly from device memory instead of staging 16 KiB into threadgroup SRAM.
// Cuts TG memory from 29.7 KiB to 13.1 KiB (2 TGs/core) and barriers from 5 to 3/tile.
inline void nemochonk_dsa_paged_mqa_prefill_dense_nax_bf16_direct_impl(
    const device bfloat* q_in,
    const device uchar* key_cache,
    const device uchar* value_cache,
    const device float* k_scales,
    const device float* v_scales,
    const device int32_t* block_tables,
    const device int32_t* q_seq_ids,
    const device int32_t* q_positions,
    device bfloat* out,
    constant NemochonkDsaMqaParams& p,
    threadgroup NcDsaDenseDirectScratch& scratch,
    uint tile_idx,
    uint tid,
    uint lane,
    uint sg) {
  const uint tile_q0 = tile_idx * kDsaNaxDenseBq;
  if (tile_q0 >= p.Q) {
    return;
  }
  const uint active_rows = metal::min(kDsaNaxDenseBq, p.Q - tile_q0);
  const int32_t seq0 = q_seq_ids[tile_q0];
  bool same_seq = (seq0 >= 0 && uint(seq0) < p.num_seqs);
  int32_t q_pos_local[kDsaNaxDenseBq] = {-1, -1, -1, -1};
  uint max_num_keys = 0u;
  for (uint r = 0u; r < active_rows; ++r) {
    if (q_seq_ids[tile_q0 + r] != seq0) {
      same_seq = false;
    }
    const int32_t qp = q_positions[tile_q0 + r];
    q_pos_local[r] = qp;
    if (qp >= 0) {
      max_num_keys = metal::max(max_num_keys, metal::min(uint(qp) + 1u, p.max_keys));
    }
  }

  // Fallback for mixed-seq packed batches or invalid seq0: 8 SGs x 2 heads = 16 heads.
  if (!same_seq) {
    const uint h_base = sg * 2u;
    for (uint r = 0u; r < active_rows; ++r) {
      const uint q_idx = tile_q0 + r;
      const int32_t sid = q_seq_ids[q_idx];
      const int32_t qp = q_pos_local[r];
      bfloat4 q_reg[2][2];
      float o_acc[2][8];
      float max_sc[2] = {-INFINITY, -INFINITY};
      float sum_ex[2] = {0.0f, 0.0f};
      float kvreg[8];
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const ulong q_off =
            (ulong(q_idx) * ulong(kDsaNaxPrefillHq) + ulong(h_base + h)) * ulong(kDsaHeadDim) +
            ulong(lane * 8u);
        const device ushort4* qptr = reinterpret_cast<const device ushort4*>(q_in + q_off);
        q_reg[h][0] = as_type<bfloat4>(qptr[0]);
        q_reg[h][1] = as_type<bfloat4>(qptr[1]);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          o_acc[h][j] = 0.0f;
        }
      }
      if (qp >= 0 && sid >= 0 && uint(sid) < p.num_seqs) {
        const uint nk = metal::min(uint(qp) + 1u, p.max_keys);
        for (uint kp = 0u; kp < nk; ++kp) {
          ulong slot = 0ul;
          if (dsa_resolve_kv_slot(int32_t(kp), sid, block_tables, p, slot)) {
            dsa_mqa_accum_key_2h<false>(
                slot, key_cache, value_cache, k_scales, v_scales, p.sm_scale,
                2u, q_reg, kvreg, o_acc, max_sc, sum_ex, lane);
          }
        }
      }
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const float denom = sum_ex[h];
        const ulong o_off =
            (ulong(q_idx) * ulong(kDsaNaxPrefillHq) + ulong(h_base + h)) * ulong(kDsaHeadDim) +
            ulong(lane * 8u);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          out[o_off + ulong(j)] = bfloat(denom > 0.0f ? (o_acc[h][j] / denom) : 0.0f);
        }
      }
    }
    return;
  }

  if (max_num_keys == 0u) {
    const uint total_out = active_rows * kDsaNaxPrefillHq * kDsaHeadDim;
    device bfloat* o_base =
        out + ulong(tile_q0) * ulong(kDsaNaxPrefillHq * kDsaHeadDim);
    for (uint i = tid; i < total_out; i += 256u) {
      o_base[i] = bfloat(0.0f);
    }
    return;
  }

  if (tid < kDsaNaxDenseM) {
    scratch.row_max[tid] = -INFINITY;
    scratch.row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr ushort M = kDsaNaxDenseM;
  constexpr ushort N = kDsaNaxBk;
  constexpr ushort D = kDsaHeadDim;

  device bfloat* q_tile_ptr =
      const_cast<device bfloat*>(q_in) + ulong(tile_q0) * ulong(kDsaNaxPrefillHq * kDsaHeadDim);
  const int active_m = int(active_rows * kDsaNaxPrefillHq);
  auto qt_full = tensor(q_tile_ptr, extents<int, D, M>(), array<int, 2>{1, D});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> qt_dyn(
      q_tile_ptr, dextents<int, 2>{D, active_m}, array<int, 2>{1, D});

  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probs, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto p0 = pt.template slice<N, M>(0, 0);

  device bfloat* k_base_dev =
      reinterpret_cast<device bfloat*>(const_cast<device uchar*>(key_cache));
  device bfloat* v_base_dev =
      reinterpret_cast<device bfloat*>(const_cast<device uchar*>(value_cache));
  auto kv_proto = tensor(v_base_dev, extents<int, D, N>(), array<int, 2>{1, D});

  constexpr auto qk_desc = matmul2d_descriptor(
      M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(
      M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> qk;
  matmul2d<pv_desc, execution_simdgroups<8>> pv;

  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(kv_proto), float>();
  const bool running_full = (uint(running.get_capacity()) * 256u) == (uint(M) * uint(D));
#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (running_full || running.is_valid_element(i)) {
      running[i] = 0.0f;
    }
  }

  const uint fused_row = tid >> 2u;   // 0..63
  const uint lane_in_row = tid & 3u;  // 0..3
  const uint col0 = lane_in_row * 8u; // 8 keys per lane
  const uint local_q = fused_row >> 4u;
  const int32_t qp_self = (local_q < active_rows) ? q_pos_local[local_q] : -1;
  const device int32_t* bt_row = block_tables + ulong(uint(seq0)) * ulong(p.max_blocks);

  for (uint k_base = 0u; k_base < max_num_keys; k_base += kDsaNaxBk) {
    const uint page_idx = k_base / p.block_size;
    if (page_idx >= p.max_blocks) {
      break;
    }
    const int32_t phys = bt_row[page_idx];
    if (phys < 0 || uint(phys) >= p.num_pages) {
      continue;
    }
    const uint page_off = k_base - page_idx * p.block_size;
    const uint valid_k = metal::min(uint(N), max_num_keys - k_base);
    const ulong page_elem_off =
        (ulong(uint(phys)) * ulong(p.block_size) + ulong(page_off)) * ulong(D);
    device bfloat* k_page = k_base_dev + page_elem_off;
    device bfloat* v_page = v_base_dev + page_elem_off;

    if (tid == 0u) {
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    }

    if (valid_k == uint(N)) {
      auto kt = tensor(k_page, extents<int, D, N>(), array<int, 2>{1, D});
      if (active_rows == kDsaNaxDenseBq) {
        auto step_scores = qk.template get_destination_cooperative_tensor<
            decltype(qt_full), decltype(kt), float>();
        qk.run(qt_full, kt, step_scores);
        step_scores.store(st.template slice<N, M>(0, 0));
      } else {
        auto step_scores = qk.template get_destination_cooperative_tensor<
            decltype(qt_dyn), decltype(kt), float>();
        qk.run(qt_dyn, kt, step_scores);
        step_scores.store(st.template slice<N, M>(0, 0));
      }
    } else {
      tensor<device bfloat, dextents<int, 2>, tensor_inline> kt_dyn(
          k_page, dextents<int, 2>{D, int(valid_k)}, array<int, 2>{1, D});
      if (active_rows == kDsaNaxDenseBq) {
        auto step_scores = qk.template get_destination_cooperative_tensor<
            decltype(qt_full), decltype(kt_dyn), float>();
        qk.run(qt_full, kt_dyn, step_scores);
        step_scores.store(st.template slice<N, M>(0, 0));
      } else {
        auto step_scores = qk.template get_destination_cooperative_tensor<
            decltype(qt_dyn), decltype(kt_dyn), float>();
        qk.run(qt_dyn, kt_dyn, step_scores);
        step_scores.store(st.template slice<N, M>(0, 0));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint allowed = 0u;
    float sc[8];
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      const uint c = col0 + j;
      const uint kp = k_base + c;
      const bool ok =
          (qp_self >= 0) && (kp <= uint(qp_self)) && (kp < p.max_keys);
      if (ok) {
        allowed |= (1u << j);
        sc[j] = scratch.scores[fused_row * kDsaNaxBk + c] * p.sm_scale;
      } else {
        sc[j] = -INFINITY;
      }
    }

    float local_max = -INFINITY;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      local_max = metal::max(local_max, sc[j]);
    }
    local_max = metal::max(local_max, simd_shuffle_xor(local_max, ushort(1)));
    local_max = metal::max(local_max, simd_shuffle_xor(local_max, ushort(2)));

    const float prev_max = scratch.row_max[fused_row];
    const float next_max = metal::max(prev_max, local_max);

    float prob[8];
    float local_sum = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      prob[j] = ((allowed >> j) & 1u) ? metal::precise::exp(sc[j] - next_max) : 0.0f;
      local_sum += prob[j];
    }
    local_sum += simd_shuffle_xor(local_sum, ushort(1));
    local_sum += simd_shuffle_xor(local_sum, ushort(2));

    if (lane_in_row == 0u) {
      const float rsc =
          (next_max == -INFINITY || prev_max == -INFINITY || next_max == prev_max)
              ? 1.0f
              : metal::precise::exp(prev_max - next_max);
      scratch.prev_scale[fused_row] = rsc;
      scratch.row_sum[fused_row] = scratch.row_sum[fused_row] * rsc + local_sum;
      scratch.row_max[fused_row] = next_max;
      if (rsc != 1.0f) {
        atomic_store_explicit(&scratch.rescale, 1u, memory_order_relaxed);
      }
    }
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      scratch.probs[fused_row * kDsaNaxBk + col0 + j] = bfloat(prob[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed) != 0u) {
#pragma unroll
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running_full && !running.is_valid_element(i)) {
          continue;
        }
        auto coords = running.get_multidimensional_index(i);
        running[i] *= scratch.prev_scale[uint(coords[1])];
      }
    }
    if (valid_k == uint(N)) {
      auto vt = tensor(v_page, extents<int, D, N>(), array<int, 2>{1, D});
      pv.run(p0, vt, running);
    } else {
      tensor<device bfloat, dextents<int, 2>, tensor_inline> vt_dyn(
          v_page, dextents<int, 2>{D, int(valid_k)}, array<int, 2>{1, D});
      pv.run(p0, vt_dyn, running);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!running_full && !running.is_valid_element(i)) {
      continue;
    }
    auto coords = running.get_multidimensional_index(i);
    const uint d = uint(coords[0]);
    const uint frow = uint(coords[1]);
    const uint lq = frow >> 4u;
    if (lq >= active_rows) {
      continue;
    }
    const uint head = frow & 15u;
    const float denom = scratch.row_sum[frow];
    const float val = (denom > 0.0f) ? (running[i] / denom) : 0.0f;
    out[(ulong(tile_q0 + lq) * ulong(kDsaNaxPrefillHq) + ulong(head)) * ulong(kDsaHeadDim) +
        ulong(d)] = bfloat(val);
  }
}

struct NcDsaSparseNaxScratch {
  alignas(16) bfloat stage[kDsaNaxBk * kDsaHeadDim];        // 16,384 B
  alignas(16) float scores[kDsaNaxPrefillHq * kDsaNaxBk];   //  2,048 B
  alignas(16) bfloat probs[kDsaNaxPrefillHq * kDsaNaxBk];   //  1,024 B
  alignas(16) ulong slots[kDsaNaxBk];                       //    256 B
  alignas(16) float row_max[kDsaNaxPrefillHq];              //     64 B
  alignas(16) float row_sum[kDsaNaxPrefillHq];              //     64 B
  alignas(16) float prev_scale[kDsaNaxPrefillHq];           //     64 B
  atomic_uint rescale;                                      //      4 B
  atomic_uint any_valid;                                    //      4 B
};

template <bool IS_INT8>
inline void nemochonk_dsa_paged_mqa_prefill_sparse_nax_impl(
    const device bfloat* q_in,
    const device uchar* key_cache,
    const device uchar* value_cache,
    const device float* k_scales,
    const device float* v_scales,
    const device int32_t* block_tables,
    const device int32_t* q_seq_ids,
    const device int32_t* q_positions,
    const device int32_t* topk_indices,
    device bfloat* out,
    constant NemochonkDsaMqaParams& p,
    threadgroup NcDsaSparseNaxScratch& scratch,
    uint q_idx,
    uint tid) {
  if (q_idx >= p.Q) {
    return;
  }
  const int32_t seq_id = q_seq_ids[q_idx];
  const int32_t q_pos = q_positions[q_idx];
  if (q_pos < 0 || seq_id < 0 || uint(seq_id) >= p.num_seqs || p.topk == 0u) {
    device bfloat* o_base =
        out + ulong(q_idx) * ulong(kDsaNaxPrefillHq * kDsaHeadDim);
    for (uint i = tid; i < kDsaNaxPrefillHq * kDsaHeadDim; i += 128u) {
      o_base[i] = bfloat(0.0f);
    }
    return;
  }

  if (tid < kDsaNaxPrefillHq) {
    scratch.row_max[tid] = -INFINITY;
    scratch.row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr ushort M = kDsaNaxPrefillHq; // 16
  constexpr ushort N = kDsaNaxBk;        // 32
  constexpr ushort D = kDsaHeadDim;      // 256

  device bfloat* q_tile_ptr =
      const_cast<device bfloat*>(q_in) + ulong(q_idx) * ulong(M * D);
  auto q0 = tensor(q_tile_ptr, extents<int, D, M>(), array<int, 2>{1, D});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probs, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);

  constexpr auto qk_desc = matmul2d_descriptor(
      M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(
      M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<4>> qk;
  matmul2d<pv_desc, execution_simdgroups<4>> pv;

  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(stage0), float>();
  const bool running_full = (uint(running.get_capacity()) * 128u) == (uint(M) * uint(D));
#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (running_full || running.is_valid_element(i)) {
      running[i] = 0.0f;
    }
  }

  const device int32_t* tk_row = topk_indices + ulong(q_idx) * ulong(p.topk);
  const uint fused_row = tid >> 3u;   // 0..15 (16 heads)
  const uint lane_in_row = tid & 7u;  // 0..7 (8 consecutive lanes in same SG!)
  const uint col0 = lane_in_row * 4u; // 4 keys per lane

  for (uint k_base = 0u; k_base < p.topk; k_base += kDsaNaxBk) {
    if (tid == 0u) {
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
      atomic_store_explicit(&scratch.any_valid, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < kDsaNaxBk) {
      const uint idx = k_base + tid;
      ulong slot = kDsaInvalidSlot;
      if (idx < p.topk) {
        const int32_t kp = tk_row[idx];
        if (kp >= 0 && kp <= q_pos) {
          dsa_resolve_kv_slot(kp, seq_id, block_tables, p, slot);
        }
      }
      scratch.slots[tid] = slot;
      if (slot != kDsaInvalidSlot) {
        atomic_store_explicit(&scratch.any_valid, 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.any_valid, memory_order_relaxed) == 0u) {
      continue;
    }

    dsa_nax_gather_kv_bf16<IS_INT8, 128u>(
        scratch.stage, scratch.slots, key_cache, k_scales, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(stage0), float>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dsa_nax_gather_kv_bf16<IS_INT8, 128u>(
        scratch.stage, scratch.slots, value_cache, v_scales, tid);

    uint allowed = 0u;
    float sc[4];
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint c = col0 + j;
      if (scratch.slots[c] != kDsaInvalidSlot) {
        allowed |= (1u << j);
        sc[j] = scratch.scores[fused_row * kDsaNaxBk + c] * p.sm_scale;
      } else {
        sc[j] = -INFINITY;
      }
    }

    float local_max = metal::max(metal::max(sc[0], sc[1]), metal::max(sc[2], sc[3]));
    local_max = metal::max(local_max, simd_shuffle_xor(local_max, ushort(1)));
    local_max = metal::max(local_max, simd_shuffle_xor(local_max, ushort(2)));
    local_max = metal::max(local_max, simd_shuffle_xor(local_max, ushort(4)));

    const float prev_max = scratch.row_max[fused_row];
    const float next_max = metal::max(prev_max, local_max);

    float prob[4];
    float local_sum = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      prob[j] = ((allowed >> j) & 1u) ? metal::precise::exp(sc[j] - next_max) : 0.0f;
      local_sum += prob[j];
    }
    local_sum += simd_shuffle_xor(local_sum, ushort(1));
    local_sum += simd_shuffle_xor(local_sum, ushort(2));
    local_sum += simd_shuffle_xor(local_sum, ushort(4));

    if (lane_in_row == 0u) {
      const float rsc =
          (next_max == -INFINITY || prev_max == -INFINITY || next_max == prev_max)
              ? 1.0f
              : metal::precise::exp(prev_max - next_max);
      scratch.prev_scale[fused_row] = rsc;
      scratch.row_sum[fused_row] = scratch.row_sum[fused_row] * rsc + local_sum;
      scratch.row_max[fused_row] = next_max;
      if (rsc != 1.0f) {
        atomic_store_explicit(&scratch.rescale, 1u, memory_order_relaxed);
      }
    }
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      scratch.probs[fused_row * kDsaNaxBk + col0 + j] = bfloat(prob[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed) != 0u) {
#pragma unroll
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running_full && !running.is_valid_element(i)) {
          continue;
        }
        auto coords = running.get_multidimensional_index(i);
        running[i] *= scratch.prev_scale[uint(coords[1])];
      }
    }
    pv.run(p0, stage0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!running_full && !running.is_valid_element(i)) {
      continue;
    }
    auto coords = running.get_multidimensional_index(i);
    const uint d = uint(coords[0]);
    const uint head = uint(coords[1]);
    const float denom = scratch.row_sum[head];
    const float val = (denom > 0.0f) ? (running[i] / denom) : 0.0f;
    out[(ulong(q_idx) * ulong(M) + ulong(head)) * ulong(D) + ulong(d)] = bfloat(val);
  }
}
#endif

// Direct BF16 flat-row accumulate helper for Flat+Overlay MQA (2 Q-heads/TG).
inline void dsa_flat_overlay_accum_key_2h(
    uint key_pos,
    const device bfloat* k_base,
    const device bfloat* v_base,
    const device bfloat* k_ov,
    const device bfloat* v_ov,
    uint base_len,
    float sm_scale,
    uint n_heads,
    const thread bfloat4 (&q)[2][2],
    thread float (&o)[2][8],
    thread float (&max_score)[2],
    thread float (&sum_exp)[2],
    uint lane) {
  const bool in_base = key_pos < base_len;
  const ulong row = ulong(in_base ? key_pos : (key_pos - base_len));
  const ulong off = row * ulong(kDsaHeadDim) + ulong(lane * 8u);
  const device ushort4* kptr =
      reinterpret_cast<const device ushort4*>((in_base ? k_base : k_ov) + off);
  const float4 kf0 = float4(as_type<bfloat4>(kptr[0]));
  const float4 kf1 = float4(as_type<bfloat4>(kptr[1]));

  float scores[2];
#pragma unroll
  for (uint h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const float4 q0 = float4(q[h][0]);
      const float4 q1 = float4(q[h][1]);
      scores[h] = simd_sum(dot(q0, kf0) + dot(q1, kf1)) * sm_scale;
    }
  }

  const device ushort4* vptr =
      reinterpret_cast<const device ushort4*>((in_base ? v_base : v_ov) + off);
  const float4 vf0 = float4(as_type<bfloat4>(vptr[0]));
  const float4 vf1 = float4(as_type<bfloat4>(vptr[1]));
  const float vreg[8] = {vf0.x, vf0.y, vf0.z, vf0.w, vf1.x, vf1.y, vf1.z, vf1.w};
#pragma unroll
  for (uint h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const float sc = scores[h];
      const float new_max = metal::max(max_score[h], sc);
      const float factor =
          (sum_exp[h] > 0.0f) ? metal::precise::exp(max_score[h] - new_max) : 0.0f;
      const float exp_sc = metal::precise::exp(sc - new_max);
      max_score[h] = new_max;
      sum_exp[h] = sum_exp[h] * factor + exp_sc;
#pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        o[h][j] = o[h][j] * factor + exp_sc * vreg[j];
      }
    }
  }
}

} // namespace

[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_dsa_paged_mqa_splitk_bf16(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* key_cache [[buffer(1)]],
    const device uchar* value_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device int32_t* block_tables [[buffer(5)]],
    const device int32_t* q_seq_ids [[buffer(6)]],
    const device int32_t* q_positions [[buffer(7)]],
    const device int32_t* topk_indices [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device float* partial_o [[buffer(10)]],
    device float* partial_m [[buffer(11)]],
    device float* partial_l [[buffer(12)]],
    constant NemochonkDsaMqaParams& p [[buffer(13)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_o[8 * kDsaHeadDim];
  threadgroup float tg_max[8];
  threadgroup float tg_sum[8];
  nemochonk_dsa_paged_mqa_splitk_impl<false>(
      q_in, key_cache, value_cache, k_scales, v_scales, block_tables,
      q_seq_ids, q_positions, topk_indices, out, partial_o, partial_m, partial_l,
      p, tg_o, tg_max, tg_sum, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_dsa_paged_mqa_splitk_i8(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* key_cache [[buffer(1)]],
    const device uchar* value_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device int32_t* block_tables [[buffer(5)]],
    const device int32_t* q_seq_ids [[buffer(6)]],
    const device int32_t* q_positions [[buffer(7)]],
    const device int32_t* topk_indices [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device float* partial_o [[buffer(10)]],
    device float* partial_m [[buffer(11)]],
    device float* partial_l [[buffer(12)]],
    constant NemochonkDsaMqaParams& p [[buffer(13)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_o[8 * kDsaHeadDim];
  threadgroup float tg_max[8];
  threadgroup float tg_sum[8];
  nemochonk_dsa_paged_mqa_splitk_impl<true>(
      q_in, key_cache, value_cache, k_scales, v_scales, block_tables,
      q_seq_ids, q_positions, topk_indices, out, partial_o, partial_m, partial_l,
      p, tg_o, tg_max, tg_sum, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_dsa_paged_mqa_reduce(
    const device float* partial_o [[buffer(0)]], // [Q, H_q, k_splits, 256]
    const device float* partial_m [[buffer(1)]], // [Q, H_q, k_splits]
    const device float* partial_l [[buffer(2)]], // [Q, H_q, k_splits]
    device bfloat* out [[buffer(3)]],            // [Q, H_q, 256]
    constant NemochonkDsaMqaParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint q_idx = group.x;
  const uint head = group.y;
  if (q_idx >= p.Q || head >= p.H_q || tid >= kDsaHeadDim) {
    return;
  }
  const ulong base_qh = ulong(q_idx) * ulong(p.H_q) + ulong(head);
  const ulong ml_base = base_qh * ulong(p.k_splits);

  float g_max = -INFINITY;
  for (uint sp = 0u; sp < p.k_splits; ++sp) {
    if (partial_l[ml_base + ulong(sp)] > 0.0f) {
      g_max = metal::max(g_max, partial_m[ml_base + ulong(sp)]);
    }
  }
  float total_l = 0.0f;
  float total_o = 0.0f;
  for (uint sp = 0u; sp < p.k_splits; ++sp) {
    const float l = partial_l[ml_base + ulong(sp)];
    if (l > 0.0f) {
      const float f = metal::precise::exp(partial_m[ml_base + ulong(sp)] - g_max);
      total_l += l * f;
      total_o += partial_o[(ml_base + ulong(sp)) * ulong(kDsaHeadDim) + ulong(tid)] * f;
    }
  }
  const float val = (total_l > 0.0f) ? (total_o / total_l) : 0.0f;
  out[base_qh * ulong(kDsaHeadDim) + ulong(tid)] = bfloat(val);
}

#if __METAL_VERSION__ >= 400
[[kernel, max_total_threads_per_threadgroup(256)]] void
nemochonk_dsa_paged_mqa_prefill_dense_nax_bf16(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* key_cache [[buffer(1)]],
    const device uchar* value_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device int32_t* block_tables [[buffer(5)]],
    const device int32_t* q_seq_ids [[buffer(6)]],
    const device int32_t* q_positions [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant NemochonkDsaMqaParams& p [[buffer(9)]],
    uint tile_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcDsaDenseNaxScratch scratch;
  nemochonk_dsa_paged_mqa_prefill_dense_nax_impl<false>(
      q_in, key_cache, value_cache, k_scales, v_scales, block_tables,
      q_seq_ids, q_positions, out, p, scratch, tile_idx, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
nemochonk_dsa_paged_mqa_prefill_dense_nax_bf16_direct(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* key_cache [[buffer(1)]],
    const device uchar* value_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device int32_t* block_tables [[buffer(5)]],
    const device int32_t* q_seq_ids [[buffer(6)]],
    const device int32_t* q_positions [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant NemochonkDsaMqaParams& p [[buffer(9)]],
    uint tile_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcDsaDenseDirectScratch scratch;
  nemochonk_dsa_paged_mqa_prefill_dense_nax_bf16_direct_impl(
      q_in, key_cache, value_cache, k_scales, v_scales, block_tables,
      q_seq_ids, q_positions, out, p, scratch, tile_idx, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
nemochonk_dsa_paged_mqa_prefill_dense_nax_i8(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* key_cache [[buffer(1)]],
    const device uchar* value_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device int32_t* block_tables [[buffer(5)]],
    const device int32_t* q_seq_ids [[buffer(6)]],
    const device int32_t* q_positions [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant NemochonkDsaMqaParams& p [[buffer(9)]],
    uint tile_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcDsaDenseNaxScratch scratch;
  nemochonk_dsa_paged_mqa_prefill_dense_nax_impl<true>(
      q_in, key_cache, value_cache, k_scales, v_scales, block_tables,
      q_seq_ids, q_positions, out, p, scratch, tile_idx, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
nemochonk_dsa_paged_mqa_prefill_sparse_nax_bf16(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* key_cache [[buffer(1)]],
    const device uchar* value_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device int32_t* block_tables [[buffer(5)]],
    const device int32_t* q_seq_ids [[buffer(6)]],
    const device int32_t* q_positions [[buffer(7)]],
    const device int32_t* topk_indices [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant NemochonkDsaMqaParams& p [[buffer(10)]],
    uint q_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup NcDsaSparseNaxScratch scratch;
  nemochonk_dsa_paged_mqa_prefill_sparse_nax_impl<false>(
      q_in, key_cache, value_cache, k_scales, v_scales, block_tables,
      q_seq_ids, q_positions, topk_indices, out, p, scratch, q_idx, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
nemochonk_dsa_paged_mqa_prefill_sparse_nax_i8(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* key_cache [[buffer(1)]],
    const device uchar* value_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device int32_t* block_tables [[buffer(5)]],
    const device int32_t* q_seq_ids [[buffer(6)]],
    const device int32_t* q_positions [[buffer(7)]],
    const device int32_t* topk_indices [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant NemochonkDsaMqaParams& p [[buffer(10)]],
    uint q_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup NcDsaSparseNaxScratch scratch;
  nemochonk_dsa_paged_mqa_prefill_sparse_nax_impl<true>(
      q_in, key_cache, value_cache, k_scales, v_scales, block_tables,
      q_seq_ids, q_positions, topk_indices, out, p, scratch, q_idx, tid);
}
#endif

// ============================================================================
// 5. Flat Base + Overlay Split-K MQA for MTP Draft Steps (Dense & Sparse)
//    Grid: (Q, head_groups, k_splits), TG: (256, 1, 1) (2 Q-heads/TG)
//    Reuses `nemochonk_dsa_paged_mqa_reduce` when k_splits > 1.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void
nemochonk_dsa_flat_overlay_mqa_splitk(
    const device bfloat* q_in [[buffer(0)]],         // [Q, H_q, 256]
    const device bfloat* k_base [[buffer(1)]],       // [base_len, 256]
    const device bfloat* v_base [[buffer(2)]],       // [base_len, 256]
    const device bfloat* k_ov [[buffer(3)]],         // [ov_len, 256] (dummy if ov_len==0)
    const device bfloat* v_ov [[buffer(4)]],         // [ov_len, 256] (dummy if ov_len==0)
    const device int32_t* topk_indices [[buffer(5)]],// [Q, topk] (dummy if !use_sparse)
    device bfloat* out [[buffer(6)]],                // [Q, H_q, 256] (when k_splits==1)
    device float* partial_o [[buffer(7)]],           // [Q, H_q, k_splits, 256]
    device float* partial_m [[buffer(8)]],           // [Q, H_q, k_splits]
    device float* partial_l [[buffer(9)]],           // [Q, H_q, k_splits]
    constant NemochonkDsaFlatOverlayParams& p [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint q_idx = group.x;
  const uint head_group = group.y;
  const uint split_idx = group.z;
  if (q_idx >= p.Q || head_group >= p.head_groups || split_idx >= p.k_splits) {
    return;
  }

  const uint h_base = head_group * 2u;
  const uint n_heads = metal::min(2u, p.H_q - h_base);
  const uint total_len = p.base_len + p.ov_len;
  const uint q_pos = p.start_pos + q_idx;
  const bool use_sparse = (p.flags & 1u) != 0u;

  bfloat4 q_reg[2][2];
  float o_acc[2][8];
  float max_sc[2];
  float sum_ex[2];

#pragma unroll
  for (uint h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const ulong q_off =
          (ulong(q_idx) * ulong(p.H_q) + ulong(h_base + h)) * ulong(kDsaHeadDim) +
          ulong(lane * 8u);
      const device ushort4* qptr = reinterpret_cast<const device ushort4*>(q_in + q_off);
      q_reg[h][0] = as_type<bfloat4>(qptr[0]);
      q_reg[h][1] = as_type<bfloat4>(qptr[1]);
    } else {
      q_reg[h][0] = bfloat4(bfloat(0.0f));
      q_reg[h][1] = bfloat4(bfloat(0.0f));
    }
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      o_acc[h][j] = 0.0f;
    }
    max_sc[h] = -INFINITY;
    sum_ex[h] = 0.0f;
  }

  if (total_len > 0u) {
    if (use_sparse) {
      const uint total_items = p.topk;
      const uint chunk = (total_items + p.k_splits - 1u) / p.k_splits;
      const uint s_begin = metal::min(split_idx * chunk, total_items);
      const uint s_end = metal::min(s_begin + chunk, total_items);
      const device int32_t* tk_row = topk_indices + ulong(q_idx) * ulong(p.topk);
      for (uint idx = s_begin + sg; idx < s_end; idx += 8u) {
        const int32_t kp_i = tk_row[idx];
        if (kp_i < 0) {
          continue;
        }
        const uint kp = uint(kp_i);
        if (kp > q_pos || kp >= total_len) {
          continue;
        }
        dsa_flat_overlay_accum_key_2h(
            kp, k_base, v_base, k_ov, v_ov, p.base_len, p.sm_scale,
            n_heads, q_reg, o_acc, max_sc, sum_ex, lane);
      }
    } else {
      const uint num_keys = metal::min(q_pos + 1u, total_len);
      const uint chunk = (num_keys + p.k_splits - 1u) / p.k_splits;
      const uint k_begin = metal::min(split_idx * chunk, num_keys);
      const uint k_end = metal::min(k_begin + chunk, num_keys);
      for (uint kp = k_begin + sg; kp < k_end; kp += 8u) {
        dsa_flat_overlay_accum_key_2h(
            kp, k_base, v_base, k_ov, v_ov, p.base_len, p.sm_scale,
            n_heads, q_reg, o_acc, max_sc, sum_ex, lane);
      }
    }
  }

  threadgroup float tg_o[8 * kDsaHeadDim];
  threadgroup float tg_max[8];
  threadgroup float tg_sum[8];

  for (uint h = 0u; h < n_heads; ++h) {
    if (lane == 0u) {
      tg_max[sg] = max_sc[h];
      tg_sum[sg] = sum_ex[h];
    }
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      tg_o[sg * kDsaHeadDim + lane * 8u + j] = o_acc[h][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -INFINITY;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      if (tg_sum[s] > 0.0f) {
        g_max = metal::max(g_max, tg_max[s]);
      }
    }
    float total_sum = 0.0f;
    float total_o = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      if (tg_sum[s] > 0.0f) {
        const float f = metal::precise::exp(tg_max[s] - g_max);
        total_sum += tg_sum[s] * f;
        total_o += tg_o[s * kDsaHeadDim + tid] * f;
      }
    }

    const uint head = h_base + h;
    if (p.k_splits == 1u) {
      const float val = (total_sum > 0.0f) ? (total_o / total_sum) : 0.0f;
      out[(ulong(q_idx) * ulong(p.H_q) + ulong(head)) * ulong(kDsaHeadDim) + ulong(tid)] =
          bfloat(val);
    } else {
      const ulong p_slot =
          (ulong(q_idx) * ulong(p.H_q) + ulong(head)) * ulong(p.k_splits) + ulong(split_idx);
      partial_o[p_slot * ulong(kDsaHeadDim) + ulong(tid)] = total_o;
      if (tid == 0u) {
        partial_m[p_slot] = g_max;
        partial_l[p_slot] = total_sum;
      }
    }
    if (h + 1u < n_heads) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
