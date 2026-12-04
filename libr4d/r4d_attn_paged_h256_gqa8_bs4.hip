// R4D attention at eight queries per KV head, head_dim 256, KV page of 4 tokens: Qwen4-35B-A3B's
// QSA layers and MTP layer at two ranks (16 query heads over 2 KV heads -> 8 over 1 a rank).
// Geometry only; r4d_attn_paged_gqa8.hip is the body, as for the gqa12 and gqa6-bs4 units that
// serve Qwen3.8-Flash-Next's same layers.
//
// r4d_attn_paged_gqa8.hip itself is gqa 8 at the 16-token page (the routed Qwen3.6-35B-A3B); this
// unit is the same ratio at the QSA page, so its entry points carry `_bs4` after the ratio
// (R4D_ATTN_SYMTAG) and do not collide with that unit's.
//
//   decode verify width   64 / gqa = 8. MTP's K=3 verify (q_len 4) fits.
//   prefill block width   384 / gqa = 48 query positions.
//
// No head_dim 128 leg, and no fp8_v4 / k6_v4 caches (qwen4exp_fp8 offers those only at gqa 12/6).
#define R4D_ATTN_GQA    8
#define R4D_ATTN_H128   0
#define R4D_ATTN_SYMTAG _bs4
// The QSA indexer selects 4-token blocks, so a selected block is a page and sparse attention is
// this kernel with a different block table (docs/QSA.md). The rows must agree: C_EQ("block_size", 4)
// on every gqa8-bs4 row makes the core size the pages at 4.
#define G8_BLOCK_SIZE   4
#define R4D_ATTN_V4     0

#include "r4d_attn_paged_gqa8.hip"
