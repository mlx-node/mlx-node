// Single-threadgroup (grid=128, threadgroup=128) Metal GPU-resident DFlash2
// speculative verification tree selector.
//
// Replicates `verify_tree/tree.rs::build_verify_tree` and
// `build_verify_tree_cost_aware` (+ `DraftLattice::from_selector_scores`, plus
// optional Splash-style greedy stop-token pruning) directly on Metal GPU so no
// host sync is needed between `propose_tree_lattice` and target verify.
//
// Inputs (bound via `mlx::core::fast::metal_kernel`):
//   candidates        : [1, L, 16] int32   (L in 1..=7)
//   scores            : [L, 16, 16] float32
//   lookup_tokens     : [16] int32 or uint32
//   lookup_rates      : [16, 4] or [16] float32
//   budget_intercepts : [8] or [7] float32
//   params_u32        : [16] uint32
//     [0] slots (1..=7)
//     [1] anchor (u32)
//     [2] lookup_len (0..=15)
//     [3] max_nodes (1..=16; static output row count T)
//     [4] max_depth (0..=15)
//     [5] rates_by_agreement (0 or 1)
//     [6] anchor_pos (u32; validated anchor_pos + max(max_depth, 1) <= INT32_MAX)
//     [7] flags: bit0=cost_enabled, bit1=cost_bucketed,
//                bits 8..15=cost_min_nodes (1..=16),
//                bits 16..23=stop_count (0..=8)
//     [8..15] stop_tokens[0..8]
//   params_f32        : [8] float32
//     [0] budget_slope
//     [1] cost_base_ms
//     [2] cost_slope_ms
//
// Outputs (8 tensors, fixed row count T = max_nodes):
//   out_tokens         : [1, T] uint32
//   out_parent         : [T]    int32
//   out_depths         : [T]    int32
//   out_ancestors_mask : [T]    uint32
//   out_conv_taps      : [T, 4] int32
//   out_node_meta      : [T, 4] float32
//   out_tree_rows      : [T, 2] uint32  ([ancestors_mask[i], depths[i]])
//   out_offsets        : [T]    int32   (anchor_pos + depths[i])

static const char* const kDFlash2SelectTreeHeader = R"metal(
struct DFlash2TreeHeapEntry {
  float score;
  float q;
  float cap;
  uint order;
  uchar parent;
  uchar position;
  uchar cand_index;
  uchar from_chain;
};

struct DFlash2TreeGrownNode {
  uint token;
  int parent;
  float q;
  float estimate;
  float cap;
  uchar on_chain;
};

inline bool dflash2_heap_higher(
    const threadgroup DFlash2TreeHeapEntry& a,
    const threadgroup DFlash2TreeHeapEntry& b) {
  return (a.score > b.score) || (a.score == b.score && a.order < b.order);
}

inline void dflash2_heap_push(
    threadgroup DFlash2TreeHeapEntry* heap,
    thread int& size,
    thread const DFlash2TreeHeapEntry& item) {
  if (size >= 128) {
    return;
  }
  int idx = size++;
  heap[idx] = item;
  while (idx > 0) {
    const int p = (idx - 1) >> 1;
    if (dflash2_heap_higher(heap[idx], heap[p])) {
      const DFlash2TreeHeapEntry tmp = heap[p];
      heap[p] = heap[idx];
      heap[idx] = tmp;
      idx = p;
    } else {
      break;
    }
  }
}

inline DFlash2TreeHeapEntry dflash2_heap_pop(
    threadgroup DFlash2TreeHeapEntry* heap,
    thread int& size) {
  const DFlash2TreeHeapEntry top = heap[0];
  heap[0] = heap[--size];
  int idx = 0;
  for (;;) {
    const int l = (idx << 1) + 1;
    const int r = l + 1;
    int best = idx;
    if (l < size && dflash2_heap_higher(heap[l], heap[best])) {
      best = l;
    }
    if (r < size && dflash2_heap_higher(heap[r], heap[best])) {
      best = r;
    }
    if (best != idx) {
      const DFlash2TreeHeapEntry tmp = heap[idx];
      heap[idx] = heap[best];
      heap[best] = tmp;
      idx = best;
    } else {
      break;
    }
  }
  return top;
}

inline float dflash2_budget_estimate(
    float slope,
    const threadgroup float* intercepts,
    float q,
    int position) {
  q = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
  const float intercept = (position >= 0 && position < 7) ? intercepts[position] : 0.0f;
  const float z = slope * metal::precise::log(q / (1.0f - q)) + intercept;
  return 1.0f / (1.0f + metal::precise::exp(-z));
}

inline bool dflash2_is_stop_token(
    const threadgroup uint* stop_tokens,
    int stop_count,
    uint token) {
  for (int i = 0; i < stop_count; ++i) {
    if (stop_tokens[i] == token) {
      return true;
    }
  }
  return false;
}

inline int dflash2_lookup_agreement(
    const threadgroup uint (&ids)[7][16],
    const threadgroup uchar (&top_cand)[7],
    int slots,
    uint token,
    int depth) {
  if (depth < 0 || depth >= slots) {
    return 3; // Unknown
  }
  const int top_idx = static_cast<int>(top_cand[depth]);
  if (ids[depth][top_idx] == token) {
    return 0; // Top
  }
  for (int j = 0; j < 16; ++j) {
    if (ids[depth][j] == token) {
      return 1; // Candidate
    }
  }
  return 2; // Absent
}

inline void dflash2_expand_draft_children(
    const threadgroup uint (&ids)[7][16],
    const threadgroup float (&probs)[7][16][16],
    const threadgroup uchar (&likeliest)[7][16][4],
    const threadgroup uchar (&likeliest_len)[7][16],
    int slots,
    float budget_slope,
    const threadgroup float* intercepts,
    threadgroup DFlash2TreeHeapEntry* heap,
    thread int& heap_size,
    thread uint& push_order,
    int parent_row,
    int position,
    int predecessor,
    float parent_score,
    bool has_chain_token,
    uint chain_token,
    float chain_rate) {
  if (position < 0 || position >= slots) {
    return;
  }
  const int pred = (position == 0) ? 0 : predecessor;
  const int count = static_cast<int>(likeliest_len[position][pred]);
  float bound = parent_score;
  float reserved = clamp(chain_rate, 0.0f, 1.0f);
  float left = max(1.0f - reserved, 0.0f);

  for (int c = 0; c < count; ++c) {
    const int cand = static_cast<int>(likeliest[position][pred][c]);
    const float q = probs[position][pred][cand];
    if (!(q > 0.0f) || !isfinite(q)) {
      break;
    }
    const uint tok = ids[position][cand];
    const bool joins_chain = has_chain_token && (tok == chain_token);
    const float cap = joins_chain ? min(left + reserved, 1.0f) : left;
    const float own = min(dflash2_budget_estimate(budget_slope, intercepts, q, position), cap);
    if (joins_chain) {
      left = max(cap - max(own, reserved), 0.0f);
      reserved = 0.0f;
    } else {
      left = max(left - own, 0.0f);
    }
    bound = min(bound, parent_score * own);
    if (!(bound > 0.0f) || !isfinite(bound)) {
      continue;
    }
    DFlash2TreeHeapEntry item;
    item.score = bound;
    item.q = q;
    item.cap = cap;
    item.order = push_order++;
    item.parent = static_cast<uchar>(parent_row);
    item.position = static_cast<uchar>(position);
    item.cand_index = static_cast<uchar>(cand);
    item.from_chain = 0;
    dflash2_heap_push(heap, heap_size, item);
  }
}
)metal";

static const char* const kDFlash2SelectTreeBody = R"metal(
  {
    if (threadgroup_position_in_grid.x != 0) {
      return;
    }
    const int tid = static_cast<int>(thread_index_in_threadgroup); // 0..127

    const int slots = static_cast<int>(params_u32[0]);
    const uint anchor = params_u32[1];
    const int lookup_len = static_cast<int>(params_u32[2]);
    const int max_nodes = static_cast<int>(params_u32[3]);
    const int max_depth = static_cast<int>(params_u32[4]);
    const int rates_by_agreement = static_cast<int>(params_u32[5]);
    const uint anchor_pos = params_u32[6];
    const uint cost_flags = params_u32[7];
    const bool cost_enabled = (cost_flags & 1u) != 0u;
    const bool cost_bucketed = (cost_flags & 2u) != 0u;
    const int cost_min_nodes = static_cast<int>((cost_flags >> 8) & 0xffu);
    const int stop_count = min(static_cast<int>((cost_flags >> 16) & 0xffu), 8);

    const float budget_slope = params_f32[0];
    const float cost_base_ms = params_f32[1];
    const float cost_slope_ms = params_f32[2];

    threadgroup uint sh_ids[7][16];
    threadgroup float sh_probs[7][16][16];
    threadgroup uchar sh_likeliest[7][16][4];
    threadgroup uchar sh_likeliest_len[7][16];
    threadgroup uchar sh_top_cand[7];
    threadgroup float sh_intercepts[7];
    threadgroup uint sh_chain_tok[15];
    threadgroup float sh_chain_rate[15];
    threadgroup uint sh_stop_tok[8];

    threadgroup DFlash2TreeHeapEntry sh_heap[128];
    threadgroup DFlash2TreeGrownNode sh_grown[16];
    threadgroup uchar sh_children[16][16];
    threadgroup uchar sh_child_count[16];
    threadgroup uchar sh_order[16];
    threadgroup uchar sh_placed[16];
    threadgroup uchar sh_stack[16];

    threadgroup uint sh_out_tok[16];
    threadgroup int sh_out_parent[16];
    threadgroup int sh_out_depth[16];
    threadgroup uint sh_out_mask[16];
    threadgroup float sh_out_meta[16][4];

    const int most = (max_nodes < 1) ? 1 : (max_nodes > 16 ? 16 : max_nodes);
    int deepest = max_depth;
    if (deepest < 0) deepest = 0;
    if (deepest > 15) deepest = 15;
    if (deepest > most - 1) deepest = most - 1;
    int chained = lookup_len;
    if (chained < 0) chained = 0;
    if (chained > 15) chained = 15;
    if (chained > deepest) chained = deepest;

    // 1. Load candidate token IDs, budget intercepts, lookup tokens, and stop tokens in parallel.
    if (tid < slots * 16) {
      sh_ids[tid >> 4][tid & 15] = static_cast<uint>(candidates[tid]);
    }
    if (tid < 7) {
      sh_intercepts[tid] = budget_intercepts[tid];
    }
    if (tid < chained) {
      sh_chain_tok[tid] = static_cast<uint>(lookup_tokens[tid]);
    }
    if (tid < stop_count) {
      sh_stop_tok[tid] = params_u32[8 + tid];
    }

    // 2. Half-simdgroup-parallel softmax + top-4 likeliest extraction (8 rows per
    //    iter, 16 lanes per row via `simd_shuffle_xor` with d in {8, 4, 2, 1} across
    //    4 simdgroups of 32 lanes). Because d <= 8 never flips bit 4 of the lane ID,
    //    lanes 0..15 and 16..31 reduce independently without cross-talk.
    const int total_rows = 1 + (slots - 1) * 16;
    const int row_group = tid >> 4; // 0..7
    const int j = tid & 15;         // 0..15

    for (int r_base = 0; r_base < total_rows; r_base += 8) {
      const int r = r_base + row_group;
      const bool active = (r < total_rows);
      const int pos = (r == 0) ? 0 : (1 + ((r - 1) >> 4));
      const int pred = (r == 0) ? 0 : ((r - 1) & 15);

      const float s = active
          ? scores[(pos * 16 + pred) * 16 + j]
          : -INFINITY;

      float best = isfinite(s) ? s : -INFINITY;
      #pragma unroll
      for (ushort d = 8; d > 0; d >>= 1) {
        best = max(best, simd_shuffle_xor(best, d));
      }

      const float w = (active && isfinite(best) && isfinite(s))
          ? metal::precise::exp(s - best)
          : 0.0f;
      float mass = w;
      #pragma unroll
      for (ushort d = 8; d > 0; d >>= 1) {
        mass += simd_shuffle_xor(mass, d);
      }
      const float p = (active && mass > 0.0f && isfinite(mass))
          ? (w * (1.0f / mass))
          : 0.0f;
      if (active) {
        sh_probs[pos][pred][j] = p;
      }

      bool eligible = active && (p > 0.0f);
      int count = 0;
      #pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        float cur_s = eligible ? s : -INFINITY;
        int cur_i = eligible ? j : 16;
        #pragma unroll
        for (ushort d = 8; d > 0; d >>= 1) {
          const float other_s = simd_shuffle_xor(cur_s, d);
          const int other_i = simd_shuffle_xor(cur_i, d);
          if (other_i < 16 &&
              (cur_i >= 16 || other_s > cur_s || (other_s == cur_s && other_i < cur_i))) {
            cur_s = other_s;
            cur_i = other_i;
          }
        }
        if (cur_i < 16) {
          if (active && j == 0) {
            sh_likeliest[pos][pred][slot] = static_cast<uchar>(cur_i);
          }
          if (j == cur_i) {
            eligible = false;
          }
          count = slot + 1;
        }
      }
      if (active && j == 0) {
        sh_likeliest_len[pos][pred] = static_cast<uchar>(count);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Single-thread best-first tree expansion + optional cost-aware truncation
    //    + DFS preorder renumbering.
    if (tid == 0) {
      // 3a. Greedy Markov chain top_candidate[pos] (matching DraftLattice::from_selector_scores).
      int pred = 0;
      for (int pos = 0; pos < slots; ++pos) {
        const int p_idx = (pos == 0) ? 0 : pred;
        const int best = (sh_likeliest_len[pos][p_idx] > 0)
            ? static_cast<int>(sh_likeliest[pos][p_idx][0])
            : 0;
        sh_top_cand[pos] = static_cast<uchar>(best);
        pred = best;
      }

      // 3b. Precompute lookup chain acceptance rates (matching verify_tree/tree.rs).
      const float base_cand = rates_by_agreement ? lookup_rates[1] : 1.0f;
      const float base_absent = rates_by_agreement ? lookup_rates[2] : 1.0f;
      bool diverged = false;
      bool last_draft_top = true;
      for (int d = 0; d < chained; ++d) {
        if (rates_by_agreement) {
          const int ag = dflash2_lookup_agreement(sh_ids, sh_top_cand, slots, sh_chain_tok[d], d);
          float rate = lookup_rates[d * 4 + ag];
          if (slots > 0) {
            if (d < slots) {
              last_draft_top = (ag == 0);
            }
            if (diverged && (ag == 2 || ag == 3)) {
              rate = 0.0f;
            } else if (ag == 3 && !last_draft_top && base_absent < 0.40f) {
              rate = 0.0f;
            } else if (ag == 1) {
              rate = min(rate, base_cand);
            } else if (ag == 2) {
              rate = min(rate, base_absent);
              if (base_absent < 0.40f) {
                diverged = true;
              }
            }
          }
          sh_chain_rate[d] = rate;
        } else {
          sh_chain_rate[d] = lookup_rates[d];
        }
      }

      // 3c. Seed root node 0.
      int grown_len = 1;
      sh_grown[0].token = anchor;
      sh_grown[0].parent = -1;
      sh_grown[0].q = 1.0f;
      sh_grown[0].estimate = 1.0f;
      sh_grown[0].cap = 1.0f;
      sh_grown[0].on_chain = 1;

      int heap_size = 0;
      uint push_order = 0;

      if (deepest > 0 && most > 1) {
        const bool has_root_chain = (chained > 0);
        const uint root_chain_tok = has_root_chain ? sh_chain_tok[0] : 0u;
        const float root_chain_rate = has_root_chain ? sh_chain_rate[0] : 0.0f;
        dflash2_expand_draft_children(
            sh_ids, sh_probs, sh_likeliest, sh_likeliest_len, slots,
            budget_slope, sh_intercepts, sh_heap, heap_size, push_order,
            0, 0, 0, 1.0f, has_root_chain, root_chain_tok, root_chain_rate);
        if (has_root_chain && root_chain_rate > 0.0f && isfinite(root_chain_rate)) {
          DFlash2TreeHeapEntry item;
          item.score = root_chain_rate;
          item.q = -1.0f;
          item.cap = 1.0f;
          item.order = push_order++;
          item.parent = 0;
          item.position = 0;
          item.cand_index = 0;
          item.from_chain = 1;
          dflash2_heap_push(sh_heap, heap_size, item);
        }
      }

      // 3d. Best-first expansion loop (+ optional greedy stop-token pruning).
      while (grown_len < most && heap_size > 0) {
        const DFlash2TreeHeapEntry entry = dflash2_heap_pop(sh_heap, heap_size);
        const int parent = static_cast<int>(entry.parent);
        const int position = static_cast<int>(entry.position);
        const int cand_index = static_cast<int>(entry.cand_index);
        const uint token = entry.from_chain
            ? sh_chain_tok[position]
            : sh_ids[position][cand_index];

        if (stop_count > 0 && dflash2_is_stop_token(sh_stop_tok, stop_count, token)) {
          continue;
        }

        int existing = -1;
        for (int other = 1; other < grown_len; ++other) {
          if (sh_grown[other].parent == parent && sh_grown[other].token == token) {
            existing = other;
            break;
          }
        }

        int row;
        if (existing < 0) {
          row = grown_len++;
          sh_grown[row].token = token;
          sh_grown[row].parent = parent;
          sh_grown[row].on_chain = (sh_grown[parent].on_chain && position < chained &&
                                    token == sh_chain_tok[position])
              ? 1
              : 0;
          sh_grown[row].q = entry.from_chain ? -1.0f : entry.q;
          sh_grown[row].estimate = entry.score;
          sh_grown[row].cap = entry.from_chain ? 1.0f : entry.cap;
        } else {
          row = existing;
          if (!entry.from_chain && sh_grown[row].q < 0.0f) {
            sh_grown[row].q = entry.q;
            sh_grown[row].cap = entry.cap;
          }
        }

        const int next_pos = position + 1;
        if (next_pos >= deepest) {
          continue;
        }
        const bool has_chain_child = (sh_grown[row].on_chain != 0) && (next_pos < chained);
        if (!entry.from_chain && next_pos < slots) {
          dflash2_expand_draft_children(
              sh_ids, sh_probs, sh_likeliest, sh_likeliest_len, slots,
              budget_slope, sh_intercepts, sh_heap, heap_size, push_order,
              row, next_pos, cand_index, entry.score,
              has_chain_child,
              has_chain_child ? sh_chain_tok[next_pos] : 0u,
              has_chain_child ? sh_chain_rate[next_pos] : 0.0f);
        } else if (entry.from_chain && next_pos < chained) {
          const float next_score = entry.score * sh_chain_rate[next_pos];
          if (next_score > 0.0f && isfinite(next_score)) {
            DFlash2TreeHeapEntry item;
            item.score = next_score;
            item.q = -1.0f;
            item.cap = 1.0f;
            item.order = push_order++;
            item.parent = static_cast<uchar>(row);
            item.position = static_cast<uchar>(next_pos);
            item.cand_index = 0;
            item.from_chain = 1;
            dflash2_heap_push(sh_heap, heap_size, item);
          }
        }
      }

      // 3d-bis. Optional cost-aware truncation (`TreeCostModel::choose_tree_size`)
      //         BEFORE DFS preorder renumbering.
      if (cost_enabled && grown_len > 1) {
        int lo = cost_min_nodes;
        if (lo < 1) lo = 1;
        if (lo > grown_len) lo = grown_len;
        float expected = 0.0f;
        int best_t = 0;
        float best_rate = -INFINITY;
        for (int idx = 0; idx < grown_len; ++idx) {
          const float e = sh_grown[idx].estimate;
          expected += (e > 0.0f) ? e : 0.0f;
          const int t = idx + 1;
          if (t < lo) {
            continue;
          }
          if (cost_bucketed &&
              t != 2 && t != 4 && t != 6 && t != 8 && t != 12 && t != 16) {
            continue;
          }
          const float cost_ms = max(cost_base_ms + cost_slope_ms * static_cast<float>(t), 1.0e-3f);
          const float rate = expected / cost_ms;
          if (rate > best_rate) {
            best_rate = rate;
            best_t = t;
          }
        }
        if (best_t > 0 && best_t < grown_len) {
          grown_len = best_t;
        }
      }

      // 3e. Build adjacency lists and sort each parent's children by descending
      //     estimate (ascending index tie-break).
      for (int i = 0; i < grown_len; ++i) {
        sh_child_count[i] = 0;
      }
      for (int i = 1; i < grown_len; ++i) {
        const int p = sh_grown[i].parent;
        const int cnt = static_cast<int>(sh_child_count[p]);
        sh_children[p][cnt] = static_cast<uchar>(i);
        sh_child_count[p] = static_cast<uchar>(cnt + 1);
      }
      for (int p = 0; p < grown_len; ++p) {
        const int cnt = static_cast<int>(sh_child_count[p]);
        for (int a = 1; a < cnt; ++a) {
          const uchar key = sh_children[p][a];
          const float key_est = sh_grown[key].estimate;
          int b = a - 1;
          while (b >= 0) {
            const uchar cur = sh_children[p][b];
            const float cur_est = sh_grown[cur].estimate;
            if (cur_est < key_est || (cur_est == key_est && cur > key)) {
              sh_children[p][b + 1] = cur;
              --b;
            } else {
              break;
            }
          }
          sh_children[p][b + 1] = key;
        }
      }

      // 3f. Iterative DFS preorder traversal.
      int sp = 0;
      int out_n = 0;
      sh_stack[sp++] = 0;
      while (sp > 0) {
        const uchar row = sh_stack[--sp];
        sh_placed[row] = static_cast<uchar>(out_n);
        sh_order[out_n++] = row;
        const int cnt = static_cast<int>(sh_child_count[row]);
        for (int k = cnt - 1; k >= 0; --k) {
          sh_stack[sp++] = sh_children[row][k];
        }
      }

      // 3g. Materialize preorder arrays and check is_chain.
      bool is_chain = true;
      for (int ni = 0; ni < grown_len; ++ni) {
        const int oi = static_cast<int>(sh_order[ni]);
        const int np = (ni == 0) ? -1 : static_cast<int>(sh_placed[sh_grown[oi].parent]);
        const int nd = (ni == 0) ? 0 : (sh_out_depth[np] + 1);
        const uint nm = (ni == 0) ? 1u : (sh_out_mask[np] | (1u << ni));
        if (ni > 0 && np != ni - 1) {
          is_chain = false;
        }
        sh_out_tok[ni] = sh_grown[oi].token;
        sh_out_parent[ni] = np;
        sh_out_depth[ni] = nd;
        sh_out_mask[ni] = nm;
      }

      const uint common_flags =
          (static_cast<uint>(grown_len) << 4) | (is_chain ? 0x200u : 0u);

      for (int ni = 0; ni < grown_len; ++ni) {
        const int oi = static_cast<int>(sh_order[ni]);
        const int ag = (ni == 0)
            ? 3
            : dflash2_lookup_agreement(
                  sh_ids, sh_top_cand, slots, sh_out_tok[ni], sh_out_depth[ni] - 1);
        const uint flags = (sh_grown[oi].on_chain ? 1u : 0u) |
            (static_cast<uint>(ag) << 1) | 8u | common_flags;
        sh_out_meta[ni][0] = sh_grown[oi].q;
        sh_out_meta[ni][1] = sh_grown[oi].estimate;
        sh_out_meta[ni][2] = sh_grown[oi].cap;
        sh_out_meta[ni][3] = static_cast<float>(flags);
      }

      // Pad any unused trailing slots (when tree terminates or cost-truncates with
      // grown_len < most) as harmless leaf children of root 0 with is_valid = 0.
      for (int ni = grown_len; ni < most; ++ni) {
        sh_out_tok[ni] = anchor;
        sh_out_parent[ni] = 0;
        sh_out_depth[ni] = 1;
        sh_out_mask[ni] = 1u | (1u << ni);
        const uint flags = (3u << 1) | common_flags; // on_chain=0, ag=Unknown, is_valid=0
        sh_out_meta[ni][0] = -1.0f;
        sh_out_meta[ni][1] = 0.0f;
        sh_out_meta[ni][2] = 1.0f;
        sh_out_meta[ni][3] = static_cast<float>(flags);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Write all 8 outputs in parallel across threads 0..most-1.
    if (tid < most) {
      out_tokens[tid] = sh_out_tok[tid];
      out_parent[tid] = sh_out_parent[tid];
      out_depths[tid] = sh_out_depth[tid];
      out_ancestors_mask[tid] = sh_out_mask[tid];

      const int t3 = tid;
      const int t2 = (t3 >= 0) ? sh_out_parent[t3] : (t3 - 1);
      const int t1 = (t2 >= 0) ? sh_out_parent[t2] : (t2 - 1);
      const int t0 = (t1 >= 0) ? sh_out_parent[t1] : (t1 - 1);
      out_conv_taps[tid * 4 + 0] = t0;
      out_conv_taps[tid * 4 + 1] = t1;
      out_conv_taps[tid * 4 + 2] = t2;
      out_conv_taps[tid * 4 + 3] = t3;

      out_node_meta[tid * 4 + 0] = sh_out_meta[tid][0];
      out_node_meta[tid * 4 + 1] = sh_out_meta[tid][1];
      out_node_meta[tid * 4 + 2] = sh_out_meta[tid][2];
      out_node_meta[tid * 4 + 3] = sh_out_meta[tid][3];

      out_tree_rows[tid * 2 + 0] = sh_out_mask[tid];
      out_tree_rows[tid * 2 + 1] = static_cast<uint>(sh_out_depth[tid]);

      out_offsets[tid] = static_cast<int>(anchor_pos) + sh_out_depth[tid];
    }
  }
)metal";
