#pragma once
#include "../../common/dflash2_rows_abi.h"

// Metal-only extension flags stored in `Dflash2RowsMetalParams::flags`.
// Keeping `Dflash2RowsParams` in `common/dflash2_rows_abi.h` unchanged
// preserves CUDA's and all legacy Metal `dflash2_rows_*` kernels' 36-byte ABI
// layout, while dedicated `dflash2_rows_ar_*` Metal kernels take the 64-byte
// `Dflash2RowsMetalParams` struct for optional fused presence-penalty bitmap,
// pending-token, suppressed-token, and direct AR uint32 output support.
#define DFLASH2_ROWS_HAS_PRESENCE_BITMAP 1u
#define DFLASH2_ROWS_HAS_PENDING_TOKEN 2u
#define DFLASH2_ROWS_AR_UINT32_OUT 4u
#define DFLASH2_ROWS_NO_TOKEN 0xffffffffu

// Extended Metal dispatch parameters (64 bytes, 16-byte aligned).
// Leading 9 fields match `Dflash2RowsParams` field-for-field.
struct Dflash2RowsMetalParams {
  Dflash2RowsWord vocabulary;
  Dflash2RowsWord rows;
  Dflash2RowsWord drafted_rows;
  Dflash2RowsWord candidates;
  Dflash2RowsWord top_k;
  Dflash2RowsWord filters;
  float inverse_temperature;
  float top_p_threshold;
  float min_p;
  float presence_penalty;
  Dflash2RowsWord presence_words;
  Dflash2RowsWord suppressed_token;
  Dflash2RowsWord flags;
  Dflash2RowsWord pad0;
  Dflash2RowsWord pad1;
  Dflash2RowsWord pad2;
};
