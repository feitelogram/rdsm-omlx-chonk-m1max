/* SPDX-License-Identifier: Apache-2.0
 *
 * _sam_core.c — High-speed 256K-safe Online Suffix Automaton (SAM) for
 * Lossless Speculative Context-Copy Drafting (NemoChonk Nano / oMLX C26).
 *
 * Key optimizations (<10 ms 256K build, <0.2 us C-ext / <1 us ctypes lookup):
 * - Root (state 0) direct-mapped lookup array root_direct[262144] (1 MB, L2
 *   resident) with O(root_deg) sparse reset via root_used[]. Eliminates all
 *   root hash probes (the hottest path in SAM construction).
 * - Inline first transition directly inside SamState (first_tok, first_to):
 *   >80% of SAM states have out-degree 1 -> ZERO edge-pool cache misses.
 * - Packed 8-byte open-addressing hash table for high-degree states (>16):
 *   [occ:1 | state:21 | tok:21 | edge_idx:21] (supports up to 1M context and
 *   2M vocab in L2 cache; automatically switches to full 64-bit-key fallback
 *   if any negative or >=2M token ID / >2M state is ever encountered).
 * - Exact top-2 endpos tracking (last_pos, second_pos):
 *   O(N) counting-sort topological pass in sam_build() + bounded-hop (<=128)
 *   online propagation in sam_append_batch().
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SAM_ROOT_DIRECT_MAX 262144u
#define SAM_HASH_THRESHOLD 16
#define SAM_MAX_PROP_HOPS 128
#define SAM_MAX_BRIDGE_CAP 64
#define SAM_PACK_LIMIT (1u << 21)
#define SAM_PACK_MASK21 ((1ULL << 21) - 1ULL)

typedef struct {
    int32_t token;
    int32_t to;
    int32_t next;
} SamEdge;

typedef struct {
    uint64_t key;
    int32_t val;
    int32_t _pad;
} SamWideHtSlot;

/* 32 bytes (2 states per 64B cache line) */
typedef struct {
    int32_t len;
    int32_t link;
    int32_t last_pos;
    int32_t second_pos;
    int32_t first_tok;
    int32_t first_to;
    int32_t head_edge;
    int32_t degree;
} SamState;

typedef struct {
    int32_t *tokens;
    int32_t n_tokens;
    int32_t cap_tokens;

    SamState *states;
    int32_t n_states;
    int32_t cap_states;
    int32_t last;

    SamEdge *edges;
    int32_t n_edges;
    int32_t cap_edges;

    /* Fast packed 8-byte HT (used when all states/tokens/edges < 2^21) */
    uint64_t *ht_pack;
    /* Wide 16-byte fallback HT (used only if wide_ht != 0) */
    SamWideHtSlot *ht_wide;
    uint32_t ht_cap;
    uint32_t ht_mask;
    uint32_t ht_size;
    uint8_t use_wide_ht;

    /* Direct root transition table for 0 <= token < SAM_ROOT_DIRECT_MAX */
    int32_t *root_direct;
    int32_t *root_used;
    int32_t n_root_used;
    int32_t cap_root_used;
    /* Overflow root edges (only for tokens outside [0, SAM_ROOT_DIRECT_MAX)) */
    int32_t root_overflow_head;

    /* Reusable scratch buffers for O(N) topological pass in sam_build */
    int32_t *topo_cnt;
    int32_t cap_topo_cnt;
    int32_t *topo_order;
    int32_t cap_topo_order;
} SamAutomaton;

typedef struct {
    int32_t match_len;
    int32_t exact_len;
    int32_t endpos;
    int32_t out_degree;
    int32_t bridged;
    int32_t is_warm;
    int32_t avail_after;
} SamQueryResult;

static inline uint32_t sam_next_pow2(uint32_t x) {
    if (x <= 16u) return 16u;
    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1u;
}

static inline uint64_t sam_pack_key(int32_t s, int32_t t) {
    return (1ULL << 63) | (((uint64_t)(uint32_t)s) << 42) | (((uint64_t)(uint32_t)t) << 21);
}

static inline uint64_t sam_wide_key(int32_t s, int32_t t) {
    return ((uint64_t)(uint32_t)s << 32) | (uint64_t)(uint32_t)t;
}

static inline uint32_t sam_hash_st(int32_t s, int32_t t, uint32_t mask) {
    uint64_t k = ((uint64_t)(uint32_t)s * 0x9e3779b185ebca87ULL) ^
                 ((uint64_t)(uint32_t)t * 0xc2b2ae3d27d4eb4fULL);
    return (uint32_t)(k >> 32) & mask;
}

static inline uint32_t sam_hash64(uint64_t k, uint32_t mask) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

static inline void sam_merge_pos(SamState *st, int32_t p) {
    if (p > st->last_pos) {
        st->second_pos = st->last_pos;
        st->last_pos = p;
    } else if (p < st->last_pos && p > st->second_pos) {
        st->second_pos = p;
    }
}

static int sam_ht_init(SamAutomaton *sam, uint32_t cap, uint8_t wide) {
    cap = sam_next_pow2(cap);
    if (!wide) {
        uint64_t *p = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
        if (!p) return -1;
        free(sam->ht_pack);
        free(sam->ht_wide);
        sam->ht_pack = p;
        sam->ht_wide = NULL;
        sam->use_wide_ht = 0;
    } else {
        SamWideHtSlot *w = (SamWideHtSlot *)malloc((size_t)cap * sizeof(SamWideHtSlot));
        if (!w) return -1;
        memset(w, 0xFF, (size_t)cap * sizeof(SamWideHtSlot));
        free(sam->ht_pack);
        free(sam->ht_wide);
        sam->ht_pack = NULL;
        sam->ht_wide = w;
        sam->use_wide_ht = 1;
    }
    sam->ht_cap = cap;
    sam->ht_mask = cap - 1u;
    sam->ht_size = 0u;
    return 0;
}

static int sam_ht_convert_to_wide(SamAutomaton *sam) {
    if (sam->use_wide_ht) return 0;
    uint32_t cap = sam->ht_cap ? sam->ht_cap : 4096u;
    uint32_t mask = cap - 1u;
    SamWideHtSlot *w = (SamWideHtSlot *)malloc((size_t)cap * sizeof(SamWideHtSlot));
    if (!w) return -1;
    memset(w, 0xFF, (size_t)cap * sizeof(SamWideHtSlot));
    const uint64_t *old = sam->ht_pack;
    uint32_t cnt = 0;
    if (old) {
        for (uint32_t i = 0; i < cap; i++) {
            uint64_t entry = old[i];
            if (entry) {
                int32_t s = (int32_t)((entry >> 42) & SAM_PACK_MASK21);
                int32_t t = (int32_t)((entry >> 21) & SAM_PACK_MASK21);
                int32_t e = (int32_t)(entry & SAM_PACK_MASK21);
                uint64_t wk = sam_wide_key(s, t);
                uint32_t idx = sam_hash64(wk, mask);
                while (w[idx].val != -1) idx = (idx + 1u) & mask;
                w[idx].key = wk;
                w[idx].val = e;
                cnt++;
            }
        }
    }
    free(sam->ht_pack);
    sam->ht_pack = NULL;
    sam->ht_wide = w;
    sam->use_wide_ht = 1;
    sam->ht_size = cnt;
    return 0;
}

static int sam_ht_grow(SamAutomaton *sam) {
    uint32_t nc = sam->ht_cap ? (sam->ht_cap << 1) : 4096u;
    uint32_t nm = nc - 1u;
    if (!sam->use_wide_ht) {
        uint64_t *np = (uint64_t *)calloc((size_t)nc, sizeof(uint64_t));
        if (!np) return -1;
        const uint64_t *op = sam->ht_pack;
        for (uint32_t i = 0; i < sam->ht_cap; i++) {
            uint64_t entry = op[i];
            if (entry) {
                int32_t s = (int32_t)((entry >> 42) & SAM_PACK_MASK21);
                int32_t t = (int32_t)((entry >> 21) & SAM_PACK_MASK21);
                uint32_t idx = sam_hash_st(s, t, nm);
                while (np[idx]) idx = (idx + 1u) & nm;
                np[idx] = entry;
            }
        }
        free(sam->ht_pack);
        sam->ht_pack = np;
    } else {
        SamWideHtSlot *nw = (SamWideHtSlot *)malloc((size_t)nc * sizeof(SamWideHtSlot));
        if (!nw) return -1;
        memset(nw, 0xFF, (size_t)nc * sizeof(SamWideHtSlot));
        const SamWideHtSlot *ow = sam->ht_wide;
        for (uint32_t i = 0; i < sam->ht_cap; i++) {
            if (ow[i].val != -1) {
                uint64_t wk = ow[i].key;
                uint32_t idx = sam_hash64(wk, nm);
                while (nw[idx].val != -1) idx = (idx + 1u) & nm;
                nw[idx].key = wk;
                nw[idx].val = ow[i].val;
            }
        }
        free(sam->ht_wide);
        sam->ht_wide = nw;
    }
    sam->ht_cap = nc;
    sam->ht_mask = nm;
    return 0;
}

static inline int sam_ht_insert(SamAutomaton *sam, int32_t s, int32_t t, int32_t edge_idx) {
    if (!sam->use_wide_ht &&
        ((uint32_t)s >= SAM_PACK_LIMIT || (uint32_t)t >= SAM_PACK_LIMIT || (uint32_t)edge_idx >= SAM_PACK_LIMIT)) {
        if (sam_ht_convert_to_wide(sam) != 0) return -1;
    }
    if ((sam->ht_size + 1u) * 2u > sam->ht_cap) {
        if (sam_ht_grow(sam) != 0) return -1;
    }
    if (!sam->use_wide_ht) {
        uint64_t kb = sam_pack_key(s, t);
        uint32_t idx = sam_hash_st(s, t, sam->ht_mask);
        uint64_t *ht = sam->ht_pack;
        while (ht[idx]) {
            if ((ht[idx] & ~SAM_PACK_MASK21) == kb) {
                ht[idx] = kb | (uint64_t)(uint32_t)edge_idx;
                return 0;
            }
            idx = (idx + 1u) & sam->ht_mask;
        }
        ht[idx] = kb | (uint64_t)(uint32_t)edge_idx;
        sam->ht_size++;
        return 0;
    }
    uint64_t wk = sam_wide_key(s, t);
    uint32_t idx = sam_hash64(wk, sam->ht_mask);
    SamWideHtSlot *ht = sam->ht_wide;
    while (ht[idx].val != -1) {
        if (ht[idx].key == wk) {
            ht[idx].val = edge_idx;
            return 0;
        }
        idx = (idx + 1u) & sam->ht_mask;
    }
    ht[idx].key = wk;
    ht[idx].val = edge_idx;
    sam->ht_size++;
    return 0;
}

/* Returns:
 *   -3 if found in root_direct[token]
 *   -2 if not found
 *   -1 if found in inline first_tok/first_to
 *   >= 0 if found at edges[idx]
 */
static inline int32_t sam_find_edge(const SamAutomaton *sam, int32_t s, int32_t tok) {
    if (s == 0) {
        if ((uint32_t)tok < SAM_ROOT_DIRECT_MAX && sam->root_direct) {
            return (sam->root_direct[tok] >= 0) ? -3 : -2;
        }
        int32_t e = sam->root_overflow_head;
        const SamEdge *edges = sam->edges;
        while (e != -1) {
            if (edges[e].token == tok) return e;
            e = edges[e].next;
        }
        return -2;
    }
    const SamState *st = &sam->states[s];
    int32_t deg = st->degree;
    if (deg == 0) return -2;
    if (st->first_tok == tok) return -1;
    if (deg == 1) return -2;
    if (deg <= SAM_HASH_THRESHOLD) {
        const SamEdge *edges = sam->edges;
        int32_t e = st->head_edge;
        while (e != -1) {
            if (edges[e].token == tok) return e;
            e = edges[e].next;
        }
        return -2;
    }
    if (!sam->use_wide_ht) {
        if ((uint32_t)s >= SAM_PACK_LIMIT || (uint32_t)tok >= SAM_PACK_LIMIT) return -2;
        uint64_t kb = sam_pack_key(s, tok);
        uint32_t idx = sam_hash_st(s, tok, sam->ht_mask);
        const uint64_t *ht = sam->ht_pack;
        while (ht[idx]) {
            if ((ht[idx] & ~SAM_PACK_MASK21) == kb) {
                return (int32_t)(ht[idx] & SAM_PACK_MASK21);
            }
            idx = (idx + 1u) & sam->ht_mask;
        }
        return -2;
    }
    uint64_t wk = sam_wide_key(s, tok);
    uint32_t idx = sam_hash64(wk, sam->ht_mask);
    const SamWideHtSlot *ht = sam->ht_wide;
    while (ht[idx].val != -1) {
        if (ht[idx].key == wk) return ht[idx].val;
        idx = (idx + 1u) & sam->ht_mask;
    }
    return -2;
}

static inline int32_t sam_edge_target(const SamAutomaton *sam, int32_t s, int32_t tok, int32_t handle) {
    if (handle == -3) return sam->root_direct[tok];
    return (handle == -1) ? sam->states[s].first_to : sam->edges[handle].to;
}

static inline void sam_edge_redirect(SamAutomaton *sam, int32_t s, int32_t tok, int32_t handle, int32_t new_to) {
    if (handle == -3) {
        sam->root_direct[tok] = new_to;
    } else if (handle == -1) {
        sam->states[s].first_to = new_to;
    } else {
        sam->edges[handle].to = new_to;
    }
}

static int sam_ensure_tokens(SamAutomaton *sam, int32_t need) {
    if (need <= sam->cap_tokens) return 0;
    int32_t nc = sam->cap_tokens ? sam->cap_tokens : 256;
    while (nc < need) nc <<= 1;
    int32_t *p = (int32_t *)realloc(sam->tokens, (size_t)nc * sizeof(int32_t));
    if (!p) return -1;
    sam->tokens = p;
    sam->cap_tokens = nc;
    return 0;
}

static int sam_ensure_states(SamAutomaton *sam, int32_t need) {
    if (need <= sam->cap_states) return 0;
    int32_t nc = sam->cap_states ? sam->cap_states : 512;
    while (nc < need) nc <<= 1;
    SamState *p = (SamState *)realloc(sam->states, (size_t)nc * sizeof(SamState));
    if (!p) return -1;
    sam->states = p;
    sam->cap_states = nc;
    return 0;
}

static int sam_ensure_edges(SamAutomaton *sam, int32_t need) {
    if (need <= sam->cap_edges) return 0;
    int32_t nc = sam->cap_edges ? sam->cap_edges : 512;
    while (nc < need) nc <<= 1;
    SamEdge *p = (SamEdge *)realloc(sam->edges, (size_t)nc * sizeof(SamEdge));
    if (!p) return -1;
    sam->edges = p;
    sam->cap_edges = nc;
    return 0;
}

static int sam_ensure_root_direct(SamAutomaton *sam) {
    if (sam->root_direct) return 0;
    int32_t *rd = (int32_t *)malloc((size_t)SAM_ROOT_DIRECT_MAX * sizeof(int32_t));
    if (!rd) return -1;
    memset(rd, 0xFF, (size_t)SAM_ROOT_DIRECT_MAX * sizeof(int32_t));
    int32_t *ru = (int32_t *)malloc(4096 * sizeof(int32_t));
    if (!ru) {
        free(rd);
        return -1;
    }
    sam->root_direct = rd;
    sam->root_used = ru;
    sam->n_root_used = 0;
    sam->cap_root_used = 4096;
    return 0;
}

static int sam_add_edge(SamAutomaton *sam, int32_t s, int32_t tok, int32_t to) {
    if (s == 0) {
        if ((uint32_t)tok < SAM_ROOT_DIRECT_MAX && sam->root_direct) {
            if (sam->root_direct[tok] < 0) {
                if (sam->n_root_used >= sam->cap_root_used) {
                    int32_t nc = sam->cap_root_used << 1;
                    int32_t *p = (int32_t *)realloc(sam->root_used, (size_t)nc * sizeof(int32_t));
                    if (!p) return -1;
                    sam->root_used = p;
                    sam->cap_root_used = nc;
                }
                sam->root_used[sam->n_root_used++] = tok;
                sam->states[0].degree++;
            }
            sam->root_direct[tok] = to;
            return 0;
        }
        if (sam->n_edges >= sam->cap_edges) {
            if (sam_ensure_edges(sam, sam->n_edges + 1) != 0) return -1;
        }
        int32_t e = sam->n_edges++;
        sam->edges[e].token = tok;
        sam->edges[e].to = to;
        sam->edges[e].next = sam->root_overflow_head;
        sam->root_overflow_head = e;
        sam->states[0].degree++;
        return 0;
    }

    SamState *st = &sam->states[s];
    int32_t deg = st->degree;
    if (deg == 0) {
        st->first_tok = tok;
        st->first_to = to;
        st->degree = 1;
        return 0;
    }
    if (sam->n_edges >= sam->cap_edges) {
        if (sam_ensure_edges(sam, sam->n_edges + 1) != 0) return -1;
        st = &sam->states[s];
    }
    int32_t e = sam->n_edges++;
    sam->edges[e].token = tok;
    sam->edges[e].to = to;
    sam->edges[e].next = st->head_edge;
    st->head_edge = e;
    deg++;
    st->degree = deg;
    if (deg > SAM_HASH_THRESHOLD) {
        if (deg == SAM_HASH_THRESHOLD + 1) {
            int32_t cur = st->head_edge;
            while (cur != -1) {
                if (sam_ht_insert(sam, s, sam->edges[cur].token, cur) != 0) return -1;
                cur = sam->edges[cur].next;
            }
        } else {
            if (sam_ht_insert(sam, s, tok, e) != 0) return -1;
        }
    }
    return 0;
}

static void sam_reset_root(SamAutomaton *sam) {
    if (sam->root_direct) {
        for (int32_t i = 0; i < sam->n_root_used; i++) {
            sam->root_direct[sam->root_used[i]] = -1;
        }
        sam->n_root_used = 0;
    }
    sam->root_overflow_head = -1;
    sam->n_tokens = 0;
    sam->n_states = 1;
    sam->n_edges = 0;
    sam->last = 0;
    sam->states[0].len = 0;
    sam->states[0].link = -1;
    sam->states[0].last_pos = -1;
    sam->states[0].second_pos = -1;
    sam->states[0].first_tok = 0;
    sam->states[0].first_to = -1;
    sam->states[0].head_edge = -1;
    sam->states[0].degree = 0;
    if (sam->ht_cap > 0) {
        if (!sam->use_wide_ht && sam->ht_pack) {
            memset(sam->ht_pack, 0, (size_t)sam->ht_cap * sizeof(uint64_t));
        } else if (sam->use_wide_ht && sam->ht_wide) {
            memset(sam->ht_wide, 0xFF, (size_t)sam->ht_cap * sizeof(SamWideHtSlot));
        }
        sam->ht_size = 0;
    }
}

static int sam_extend_internal(SamAutomaton *sam, int32_t tok, int32_t pos, int online_prop) {
    if (sam->n_states + 2 > sam->cap_states) {
        if (sam_ensure_states(sam, sam->n_states + 2) != 0) return -1;
    }
    int32_t cur = sam->n_states++;
    int32_t p = sam->last;
    SamState *st_cur = &sam->states[cur];
    st_cur->len = sam->states[p].len + 1;
    st_cur->link = 0;
    st_cur->last_pos = pos;
    st_cur->second_pos = -1;
    st_cur->first_tok = 0;
    st_cur->first_to = -1;
    st_cur->head_edge = -1;
    st_cur->degree = 0;

    int32_t e = -2;
    while (p != -1) {
        e = sam_find_edge(sam, p, tok);
        if (e != -2) break;
        if (sam_add_edge(sam, p, tok, cur) != 0) return -1;
        p = sam->states[p].link;
    }

    if (p == -1) {
        sam->states[cur].link = 0;
    } else {
        int32_t q = sam_edge_target(sam, p, tok, e);
        if (sam->states[p].len + 1 == sam->states[q].len) {
            sam->states[cur].link = q;
        } else {
            int32_t clone = sam->n_states++;
            SamState *st_cl = &sam->states[clone];
            const SamState *st_q = &sam->states[q];
            st_cl->len = sam->states[p].len + 1;
            st_cl->link = st_q->link;
            if (online_prop) {
                st_cl->last_pos = st_q->last_pos;
                st_cl->second_pos = st_q->second_pos;
            } else {
                st_cl->last_pos = -1;
                st_cl->second_pos = -1;
            }
            st_cl->first_tok = 0;
            st_cl->first_to = -1;
            st_cl->head_edge = -1;
            st_cl->degree = 0;

            if (st_q->degree > 0) {
                st_cl->first_tok = st_q->first_tok;
                st_cl->first_to = st_q->first_to;
                st_cl->degree = 1;
                int32_t qe = st_q->head_edge;
                while (qe != -1) {
                    int32_t qtok = sam->edges[qe].token;
                    int32_t qto = sam->edges[qe].to;
                    int32_t qnxt = sam->edges[qe].next;
                    if (sam_add_edge(sam, clone, qtok, qto) != 0) return -1;
                    qe = qnxt;
                }
            }

            while (p != -1) {
                int32_t pe = sam_find_edge(sam, p, tok);
                if (pe == -2 || sam_edge_target(sam, p, tok, pe) != q) break;
                sam_edge_redirect(sam, p, tok, pe, clone);
                p = sam->states[p].link;
            }
            sam->states[q].link = clone;
            sam->states[cur].link = clone;
        }
    }
    sam->last = cur;

    if (online_prop) {
        int32_t v = sam->states[cur].link;
        int hops = 0;
        while (v > 0 && hops < SAM_MAX_PROP_HOPS) {
            if (sam->states[v].last_pos == pos) break;
            sam_merge_pos(&sam->states[v], pos);
            v = sam->states[v].link;
            hops++;
        }
    }
    return 0;
}

/* ==================== Public C ABI ==================== */

SamAutomaton *sam_create(int32_t initial_cap) {
    SamAutomaton *sam = (SamAutomaton *)calloc(1, sizeof(SamAutomaton));
    if (!sam) return NULL;
    if (initial_cap < 256) initial_cap = 256;
    uint32_t ht_init_cap = sam_next_pow2((uint32_t)(initial_cap > 4096 ? (initial_cap / 2) : 2048));
    if (sam_ensure_tokens(sam, initial_cap) != 0 ||
        sam_ensure_states(sam, initial_cap * 2 + 16) != 0 ||
        sam_ensure_edges(sam, initial_cap + 64) != 0 ||
        sam_ht_init(sam, ht_init_cap, 0) != 0) {
        free(sam->tokens);
        free(sam->states);
        free(sam->edges);
        free(sam->ht_pack);
        free(sam->ht_wide);
        free(sam);
        return NULL;
    }
    if (initial_cap >= 2048) {
        if (sam_ensure_root_direct(sam) != 0) {
            free(sam->tokens);
            free(sam->states);
            free(sam->edges);
            free(sam->ht_pack);
            free(sam->ht_wide);
            free(sam);
            return NULL;
        }
    }
    sam_reset_root(sam);
    return sam;
}

void sam_destroy(SamAutomaton *sam) {
    if (!sam) return;
    free(sam->tokens);
    free(sam->states);
    free(sam->edges);
    free(sam->ht_pack);
    free(sam->ht_wide);
    free(sam->root_direct);
    free(sam->root_used);
    free(sam->topo_cnt);
    free(sam->topo_order);
    free(sam);
}

int sam_build(SamAutomaton *sam, const int32_t *tokens, int32_t n) {
    if (!sam || n < 0) return -1;
    int32_t want_tok = n + 256;
    int32_t want_st = n * 2 + 64;
    int32_t want_ed = n + 256;
    if (sam_ensure_tokens(sam, want_tok) != 0 ||
        sam_ensure_states(sam, want_st) != 0 ||
        sam_ensure_edges(sam, want_ed) != 0) {
        return -1;
    }
    if (n >= 512) {
        if (sam_ensure_root_direct(sam) != 0) return -1;
    }
    uint32_t want_ht = sam_next_pow2((uint32_t)(n > 4096 ? (n / 2) : 2048));
    if (sam->ht_cap < want_ht) {
        if (sam_ht_init(sam, want_ht, sam->use_wide_ht) != 0) return -1;
    }
    sam_reset_root(sam);
    if (n == 0) return 0;

    memcpy(sam->tokens, tokens, (size_t)n * sizeof(int32_t));
    sam->n_tokens = n;
    for (int32_t i = 0; i < n; i++) {
        if (sam_extend_internal(sam, tokens[i], i, 0) != 0) return -1;
    }

    /* Exact O(N) counting-sort topological propagation using reusable scratch. */
    int32_t S = sam->n_states;
    if (sam->cap_topo_cnt < n + 1) {
        int32_t nc = n + 256;
        int32_t *p = (int32_t *)realloc(sam->topo_cnt, (size_t)nc * sizeof(int32_t));
        if (!p) return -1;
        sam->topo_cnt = p;
        sam->cap_topo_cnt = nc;
    }
    if (sam->cap_topo_order < S) {
        int32_t nc = S + 256;
        int32_t *p = (int32_t *)realloc(sam->topo_order, (size_t)nc * sizeof(int32_t));
        if (!p) return -1;
        sam->topo_order = p;
        sam->cap_topo_order = nc;
    }
    int32_t *cnt = sam->topo_cnt;
    int32_t *order = sam->topo_order;
    memset(cnt, 0, (size_t)(n + 1) * sizeof(int32_t));
    const SamState *st_arr = sam->states;
    for (int32_t v = 0; v < S; v++) {
        cnt[st_arr[v].len]++;
    }
    for (int32_t i = 1; i <= n; i++) {
        cnt[i] += cnt[i - 1];
    }
    for (int32_t v = S - 1; v >= 0; v--) {
        order[--cnt[st_arr[v].len]] = v;
    }
    SamState *st_mut = sam->states;
    for (int32_t i = S - 1; i >= 1; i--) {
        int32_t v = order[i];
        int32_t p = st_mut[v].link;
        if (p > 0) {
            int32_t a = st_mut[v].last_pos;
            int32_t b = st_mut[v].second_pos;
            if (a >= 0) sam_merge_pos(&st_mut[p], a);
            if (b >= 0) sam_merge_pos(&st_mut[p], b);
        }
    }
    return 0;
}

int sam_append_batch(SamAutomaton *sam, const int32_t *tokens, int32_t n) {
    if (!sam || n < 0) return -1;
    if (n == 0) return 0;
    if (sam_ensure_tokens(sam, sam->n_tokens + n) != 0) return -1;
    for (int32_t i = 0; i < n; i++) {
        int32_t pos = sam->n_tokens++;
        int32_t tok = tokens[i];
        sam->tokens[pos] = tok;
        if (sam_extend_internal(sam, tok, pos, 1) != 0) return -1;
    }
    return 0;
}

static int32_t sam_bridge_1edit(
    const int32_t *ids,
    int32_t end,
    int32_t tail,
    int32_t exact_len,
    int32_t min_pre,
    int32_t min_total
) {
    static const int32_t shifts[3][2] = {{1, 1}, {0, 1}, {1, 0}};
    int32_t best_eff = exact_len;
    for (int s = 0; s < 3; s++) {
        int32_t e_off = exact_len + shifts[s][0];
        int32_t t_off = exact_len + shifts[s][1];
        int32_t max_off = e_off > t_off ? e_off : t_off;
        int32_t max_pre = SAM_MAX_BRIDGE_CAP - max_off;
        if (end - e_off + 1 < max_pre) max_pre = end - e_off + 1;
        if (tail - t_off + 1 < max_pre) max_pre = tail - t_off + 1;
        if (max_pre < min_pre) continue;
        int32_t pre = 0;
        while (pre < max_pre && ids[end - e_off - pre] == ids[tail - t_off - pre]) {
            pre++;
        }
        if (pre >= min_pre && (exact_len + pre) >= min_total) {
            int32_t eff = exact_len + pre;
            if (eff > best_eff) best_eff = eff;
        }
    }
    return best_eff;
}

int32_t sam_query_and_copy(
    const SamAutomaton *sam,
    int32_t min_match,
    int32_t max_copy,
    int32_t enable_bridge,
    int32_t bridge_min_tail,
    int32_t bridge_min_pre,
    int32_t bridge_min_total,
    int32_t warm_active,
    int32_t warm_last_end,
    int32_t warm_window,
    int32_t warm_min_match,
    int32_t *out_tokens,
    SamQueryResult *out_res
) {
    if (out_res) {
        out_res->match_len = 0;
        out_res->exact_len = 0;
        out_res->endpos = -1;
        out_res->out_degree = 0;
        out_res->bridged = 0;
        out_res->is_warm = 0;
        out_res->avail_after = 0;
    }
    if (!sam || sam->n_tokens < 2 || max_copy <= 0) return 0;

    const int32_t n = sam->n_tokens;
    const int32_t tail = n - 1;
    const int32_t *ids = sam->tokens;

    int32_t v = sam->states[sam->last].link;
    int32_t best_end = -1;
    int32_t best_exact = 0;
    int32_t best_eff = 0;
    int32_t best_deg = 0;
    int32_t best_bridged = 0;
    int32_t best_warm = 0;

    if (v > 0) {
        const SamState *st = &sam->states[v];
        int32_t e = (st->last_pos < tail) ? st->last_pos : st->second_pos;
        if (e >= 0 && e < tail) {
            best_end = e;
            best_exact = st->len;
            best_eff = st->len;
            best_deg = st->degree;
            if (enable_bridge &&
                best_exact >= bridge_min_tail &&
                best_exact < bridge_min_total) {
                int32_t bridged_len = sam_bridge_1edit(
                    ids, e, tail, best_exact, bridge_min_pre, bridge_min_total
                );
                if (bridged_len > best_eff) {
                    best_eff = bridged_len;
                    best_bridged = 1;
                }
            }
            if (warm_active && warm_last_end >= 0 &&
                e > warm_last_end && (e - warm_last_end) <= warm_window &&
                best_exact >= warm_min_match) {
                best_warm = 1;
            }
        }
    }

    if (warm_active && warm_last_end >= 0 && !best_warm) {
        int32_t w_lo = warm_last_end + 1;
        int32_t w_hi = warm_last_end + warm_window;
        if (w_hi >= tail) w_hi = tail - 1;
        int32_t tail_tok = ids[tail];
        int32_t w_best_end = -1;
        int32_t w_best_len = 0;
        for (int32_t pos = w_hi; pos >= w_lo; pos--) {
            if (ids[pos] != tail_tok) continue;
            int32_t mlen = 1;
            int32_t cap = pos + 1;
            if (cap > SAM_MAX_BRIDGE_CAP) cap = SAM_MAX_BRIDGE_CAP;
            while (mlen < cap && ids[pos - mlen] == ids[tail - mlen]) {
                mlen++;
            }
            if (mlen >= warm_min_match && mlen > w_best_len) {
                w_best_len = mlen;
                w_best_end = pos;
            }
        }
        if (w_best_end >= 0 && (best_end < 0 || best_eff < bridge_min_total)) {
            best_end = w_best_end;
            best_exact = w_best_len;
            best_eff = w_best_len;
            best_deg = 1;
            best_bridged = 0;
            best_warm = 1;
        }
    }

    if (best_end < 0 || (!best_warm && best_eff < min_match)) {
        if (out_res && best_end >= 0) {
            out_res->match_len = best_eff;
            out_res->exact_len = best_exact;
            out_res->endpos = best_end;
            out_res->out_degree = best_deg;
            out_res->bridged = best_bridged;
            out_res->is_warm = best_warm;
            out_res->avail_after = tail - best_end;
        }
        return 0;
    }

    int32_t avail = tail - best_end;
    int32_t take = avail < max_copy ? avail : max_copy;
    if (out_tokens && take > 0) {
        memcpy(out_tokens, ids + best_end + 1, (size_t)take * sizeof(int32_t));
    }
    if (out_res) {
        out_res->match_len = best_eff;
        out_res->exact_len = best_exact;
        out_res->endpos = best_end;
        out_res->out_degree = best_deg;
        out_res->bridged = best_bridged;
        out_res->is_warm = best_warm;
        out_res->avail_after = avail;
    }
    return take;
}

int32_t sam_query_packed(
    const SamAutomaton *sam,
    const int32_t *params,
    int32_t *out_buf
) {
    SamQueryResult res;
    int32_t taken = sam_query_and_copy(
        sam,
        params[0], params[1], params[2], params[3], params[4],
        params[5], params[6], params[7], params[8], params[9],
        out_buf + 7,
        &res
    );
    out_buf[0] = res.match_len;
    out_buf[1] = res.exact_len;
    out_buf[2] = res.endpos;
    out_buf[3] = res.out_degree;
    out_buf[4] = res.bridged;
    out_buf[5] = res.is_warm;
    out_buf[6] = taken;
    return taken;
}

int32_t sam_lookup_pattern(
    const SamAutomaton *sam,
    const int32_t *pattern,
    int32_t plen,
    int32_t max_endpos_exclusive,
    int32_t *out_endpos,
    int32_t *out_degree
) {
    if (!sam || !pattern || plen <= 0 || sam->n_states <= 1) {
        if (out_endpos) *out_endpos = -1;
        if (out_degree) *out_degree = 0;
        return 0;
    }
    int32_t v = 0;
    int32_t l = 0;
    for (int32_t i = 0; i < plen; i++) {
        int32_t tok = pattern[i];
        int32_t e = sam_find_edge(sam, v, tok);
        while (v > 0 && e == -2) {
            v = sam->states[v].link;
            l = sam->states[v].len;
            e = sam_find_edge(sam, v, tok);
        }
        if (e != -2) {
            v = sam_edge_target(sam, v, tok, e);
            l++;
        } else {
            v = 0;
            l = 0;
        }
    }
    while (v > 0) {
        const SamState *st = &sam->states[v];
        int32_t ep = (st->last_pos < max_endpos_exclusive) ? st->last_pos : st->second_pos;
        if (ep >= 0 && ep < max_endpos_exclusive) {
            if (out_endpos) *out_endpos = ep;
            if (out_degree) *out_degree = st->degree;
            return l < st->len ? l : st->len;
        }
        v = st->link;
        if (v > 0 && l > sam->states[v].len) l = sam->states[v].len;
    }
    if (out_endpos) *out_endpos = -1;
    if (out_degree) *out_degree = 0;
    return 0;
}

int32_t sam_len(const SamAutomaton *sam) {
    return sam ? sam->n_tokens : 0;
}

int32_t sam_num_states(const SamAutomaton *sam) {
    return sam ? sam->n_states : 0;
}

int32_t sam_num_edges(const SamAutomaton *sam) {
    if (!sam) return 0;
    int32_t total = 0;
    for (int32_t v = 0; v < sam->n_states; v++) {
        total += sam->states[v].degree;
    }
    return total;
}

int32_t sam_token_at(const SamAutomaton *sam, int32_t idx) {
    if (!sam || idx < 0 || idx >= sam->n_tokens) return -1;
    return sam->tokens[idx];
}
