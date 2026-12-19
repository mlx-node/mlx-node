#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared C++ / Metal ABI for Mistral 5 / NemoChonk AOT kernels
// (compiled into `paged_attn.metallib` with `-fno-fast-math`).

struct NemochonkWideReadNormParams {
  uint32_t T;
  uint32_t S;
  uint32_t D;
  float eps;
  // bit 0: r_is_f32
  // bit 1: logit_a_is_f32
  // bit 2: w_a_is_f32
  // bit 3: logit_b_is_f32
  // bit 4: w_b_is_f32
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(NemochonkWideReadNormParams) == 32,
              "NemochonkWideReadNormParams ABI");

struct NemochonkWideWriteParams {
  uint32_t T;
  uint32_t S;
  uint32_t D;
  float max_forget;
  // bit 0: r_is_f32
  // bit 1: has_u_b
  // bit 2: u_a_is_f32
  // bit 3: u_b_is_f32
  // bit 4: wlogit_is_f32
  // bit 5: rlogit_is_f32
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(NemochonkWideWriteParams) == 32,
              "NemochonkWideWriteParams ABI");

struct NemochonkWideWriteReadNormParams {
  uint32_t T;
  uint32_t S;
  uint32_t D;
  float max_forget;
  float eps;
  // bit 0: r_is_f32
  // bit 1: has_u_b
  // bit 2: u_a_is_f32
  // bit 3: u_b_is_f32
  // bit 4: wlogit_is_f32
  // bit 5: rlogit_is_f32
  // bit 6: logit_a_is_f32
  // bit 7: w_a_is_f32
  // bit 8: logit_b_is_f32
  // bit 9: w_b_is_f32
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(NemochonkWideWriteReadNormParams) == 32,
              "NemochonkWideWriteReadNormParams ABI");

struct NemochonkGdpParams {
  uint32_t B;
  uint32_t K;        // steps in decode_batch/verify, or chunk tokens in prefill
  uint32_t H;
  uint32_t n_H;      // Householder steps (typically 3)
  uint32_t d_k;      // 128
  uint32_t d_v;      // 64
  uint32_t C_conv;   // H * (d_k + n_H * d_k + n_H * d_v)
  uint32_t C_all;    // C_conv + H * d_v
  uint32_t total_T;  // full prefill sequence length T (== K in decode_batch)
  uint32_t t_offset; // prefill chunk offset, or lane_idx for single-lane replay commit
  float decay_lower_bound;
  float norm_eps;
  // bit 0: save_tape (decode_batch)
  // bit 1: has_conv_state_in
  // bit 2: has_rec_state_in
  // bit 3: decay_beta_is_f32
  // bit 4: conv_w_is_f32
  // bit 5: o_norm_is_f32
  // bit 6: o_norm_shared_dv (o_norm_w has size d_v instead of H * d_v)
  // bit 7: write_conv_state_out
  // bit 8: emit_g_log (conv_prep outputs raw g <= 0 for WY NAX scan)
  // bit 9: single_lane (replay_commit single-lane mode; keep_steps in aux0)
  uint32_t flags;
  uint32_t aux0; // keep_steps for single-lane replay commit
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(NemochonkGdpParams) == 64, "NemochonkGdpParams ABI");

struct NemochonkDsaStoreParams {
  uint32_t T;
  uint32_t nb;
  uint32_t block_size;
  uint32_t head_dim;
  uint32_t index_dim;
  // bit 0: is_int8
  // bit 1: fp8_round_idx
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(NemochonkDsaStoreParams) == 32,
              "NemochonkDsaStoreParams ABI");

struct NemochonkDsaIndexerParams {
  uint32_t total_q;
  uint32_t q_offset;
  uint32_t H_idx;
  uint32_t index_dim;
  uint32_t topk;
  uint32_t max_keys;
  uint32_t score_stride;
  uint32_t block_size;
  uint32_t num_pages;
  uint32_t max_blocks;
  uint32_t num_seqs;
  uint32_t tg_threads;
  float scale;
  // bit 0: weights_is_f32
  // bit 1: fp8_round_q
  uint32_t flags;
  uint32_t nax_bq;       // queries per NAX SG step (= 16 / H_idx) or Q4 TG (= min(4, 16 / H_idx))
  uint32_t nax_q_per_tg; // queries per NAX TG (multiple of 4 * nax_bq; reuses tile.k)
  uint32_t num_parts;    // >0: 2-stage chunked radix11 partition count (0 for 1-stage)
  uint32_t base_len;     // flat base length when overlay_len > 0
  uint32_t overlay_len;  // >0: flat base[0..base_len) + overlay[0..overlay_len) mode
  uint32_t tile_stride;  // >0: grid.y stride for persistent Q-resident K-tile loop
};
static_assert(sizeof(NemochonkDsaIndexerParams) == 80,
              "NemochonkDsaIndexerParams ABI");

struct NemochonkDsaMqaParams {
  uint32_t Q;
  uint32_t H_q;
  uint32_t head_groups;
  uint32_t head_dim;
  uint32_t block_size;
  uint32_t num_pages;
  uint32_t max_blocks;
  uint32_t num_seqs;
  uint32_t topk;
  uint32_t k_splits;
  uint32_t max_keys;
  float sm_scale;
  // bit 0: is_int8
  // bit 1: use_sparse
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(NemochonkDsaMqaParams) == 64, "NemochonkDsaMqaParams ABI");

struct NemochonkDsaFlatOverlayParams {
  uint32_t Q;
  uint32_t H_q;
  uint32_t head_groups;
  uint32_t head_dim;
  uint32_t base_len;
  uint32_t ov_len;
  uint32_t topk;
  uint32_t k_splits;
  uint32_t start_pos;
  float sm_scale;
  // bit 0: use_sparse
  uint32_t flags;
  uint32_t _pad0;
};
static_assert(sizeof(NemochonkDsaFlatOverlayParams) == 48,
              "NemochonkDsaFlatOverlayParams ABI");

struct NemochonkClampedRelu2Params {
  uint32_t count;
  float scale;
  // bit 0: round_tanh_bf16
  // bit 1: in_is_f32
  uint32_t flags;
  uint32_t _pad0;
};
static_assert(sizeof(NemochonkClampedRelu2Params) == 16,
              "NemochonkClampedRelu2Params ABI");

struct NemochonkMoeRouterParams {
  uint32_t T;
  uint32_t E;
  uint32_t top_k;
  float routed_scale;
  // bit 0: bias_in_logit_space
  // bit 1: logits_is_f32
  // bit 2: has_bias
  // bit 3: bias_is_f32
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(NemochonkMoeRouterParams) == 32,
              "NemochonkMoeRouterParams ABI");

struct NemochonkMxfp4MoeParams {
  uint32_t T;
  uint32_t E;
  uint32_t D_lat;
  uint32_t I_exp;
  uint32_t top_k;
  float clamp_scale;
  float norm_eps;
  // bit 0: round_tanh_bf16
  // bit 1: norm_w_is_f32
  // bit 2: weights_is_bf16
  // bit 3: prefill_bm64 (1 = BM=64, 0 = BM=32)
  // bit 4: reset_done_cnt (1 = w1_act_r4 resets done_cnt[0] = 0 for fused T=1 w2_combine_norm_t1)
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
  uint32_t _pad3;
};
static_assert(sizeof(NemochonkMxfp4MoeParams) == 48,
              "NemochonkMxfp4MoeParams ABI");

struct NemochonkMoeGroupTile {
  uint32_t expert;
  uint32_t slot_base;
  uint32_t count; // 1..=8 (grouped) or 1..=64 (prefill) routes in this tile
  uint32_t flags; // bit 0: allow_gemv (prefill: single-tile expert with count <= 4)
};
static_assert(sizeof(NemochonkMoeGroupTile) == 16,
              "NemochonkMoeGroupTile ABI");

struct NemochonkMoeGroupPlan {
  uint32_t num_active;
  uint32_t num_tiles;
  uint32_t num_sorted; // total valid routed entries placed into sorted_tok_slot
  uint32_t _pad1;
  uint32_t w1_grid[3]; // indirect dispatch args at offset 16
  uint32_t _pad2;
  uint32_t w2_grid[3]; // indirect dispatch args at offset 32
  uint32_t _pad3;
};
static_assert(sizeof(NemochonkMoeGroupPlan) == 48,
              "NemochonkMoeGroupPlan ABI");

struct NemochonkMxfp8PackParams {
  uint32_t N_rows;
  uint32_t K;
  // bit 0: w_is_f32
  uint32_t flags;
  uint32_t _pad0;
};
static_assert(sizeof(NemochonkMxfp8PackParams) == 16,
              "NemochonkMxfp8PackParams ABI");

struct NemochonkLmHeadParams {
  uint32_t M;
  uint32_t V; // vocab V or output features N
  uint32_t K;
  uint32_t num_splits;
  float clamp_scale; // > 0 enables ClampedReLU2(clamp_scale, round_bf16=false) epilogue
  uint32_t stage2_threads;
  // bit 0: nax_bm32 (bf16_linear_nax uses BM=32, BN=64 instead of BM=16, BN=128)
  uint32_t flags;
  uint32_t split_n; // output column split for bf16_linear_split2 (0 otherwise)
};
static_assert(sizeof(NemochonkLmHeadParams) == 32,
              "NemochonkLmHeadParams ABI");

struct NemochonkSparseTopk16SampleParams {
  uint32_t M;
  uint32_t eff_k;
  int32_t vocab_size;
  float temperature;
  float top_p;
  float min_p;
  // bit 0: is_greedy (temperature <= 1e-6f)
  // bit 1: temperature_first (Mtplx parity mode)
  uint32_t flags;
  uint32_t _pad0;
};
static_assert(sizeof(NemochonkSparseTopk16SampleParams) == 32,
              "NemochonkSparseTopk16SampleParams ABI");
