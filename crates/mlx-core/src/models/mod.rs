/**
 * Models Module
 *
 * Contains all model implementations.
 */
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod attention_core;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod attention_core;
pub(crate) mod chat_napi;
pub mod clairic;
pub mod clef;
pub mod cohere_asr_v2;
pub mod deepseek_v41;
pub(crate) mod engram_hash;
pub mod fish_atd;
pub mod fish_audio;
pub mod fish_omni;
pub mod fish_s2_pro;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod forward;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod forward;
pub mod gemma4;
pub(crate) mod gguf_chat;
pub mod harrier;
pub mod hy_v4_flash;
pub mod inkling2;
pub mod int8_gemm;
pub mod jina_reranker;
pub mod k2_horizon;
pub mod lfm2;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod moe_common;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod moe_common;
pub mod mtp_drafter;
pub mod muse_glimmer;
pub mod nemochonk;
pub mod nemotron_h;
pub mod paddleocr_vl;
pub mod paged_config;
pub mod pp_doc_ori;
pub mod pp_doc_unwarp;
pub mod pp_doclayout_v3;
pub mod pp_text_det;
pub mod pp_text_rec;
pub mod privacy_filter;
pub mod qianfan_ocr;
pub mod quant_dispatch;
pub mod quantized_linear;
pub mod qwen2_5_vl;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_5_moe;
pub mod qwen3_asr;
pub mod qwen3_moe;
pub mod qwen3_tts;
pub mod qwen3_vl;
pub mod qwen4_exp;
pub mod qwen_image;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod rerank_checkpoint;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod rerank_checkpoint;
pub(crate) mod rerank_runtime;
pub mod xlm_roberta_reranker;
