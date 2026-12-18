// Experiment 1, internal layer (T1, T2, T3) on the same GGUF as the conversation layer.
// Links against LM Studio's bundled libllama (runtime 2.86.1 = llama.cpp commit 59b7165).
//
// usage: internal <model.gguf> <in_dir> <out_dir>
//   in_dir:  prefix.txt  r3_original.txt  r3_decoy.txt  r3_rewrite.txt  long.txt   (already chat-formatted)
//   out_dir: t1_state_prefix.bin t1_state_extended.bin t1_gen_tokens.txt
//            t3_state_snap.bin t3_state_full.bin t3_attn_lastrow.bin
//            summary.json (T2 statistics, token counts, settings)
// Flash attention is disabled so that the attention weights (kq_soft_max) are materialised.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXL 128
static int N_VOCAB;
static FILE * F_ATTN = NULL;  // when set, the last query row of every kq_soft_max-<il> is written here

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    (void) ud;
    const char * nm = ggml_get_name(t);
    const int want = F_ATTN && strncmp(nm, "kq_soft_max", 11) == 0;
    if (ask) return want;
    if (!want) return true;
    if (t->type != GGML_TYPE_F32) { fprintf(stderr, "unexpected type for %s\n", nm); exit(2); }
    const char * dash = strrchr(nm, '-');
    int32_t il = dash ? atoi(dash + 1) : -1;
    int32_t n_kv = (int32_t) t->ne[0], n_tok = (int32_t) t->ne[1], n_head = (int32_t) t->ne[2];
    float * row = malloc(sizeof(float) * n_kv);
    fwrite(&il, 4, 1, F_ATTN); fwrite(&n_head, 4, 1, F_ATTN); fwrite(&n_kv, 4, 1, F_ATTN);
    for (int h = 0; h < n_head; h++) {
        size_t off = (size_t) h * t->nb[2] + (size_t) (n_tok - 1) * t->nb[1];
        ggml_backend_tensor_get(t, row, off, sizeof(float) * n_kv);
        fwrite(row, sizeof(float), n_kv, F_ATTN);
    }
    free(row);
    return true;
}

static char * slurp(const char * dir, const char * name) {
    char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE * f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char * s = malloc(n + 1); fread(s, 1, n, f); s[n] = 0; fclose(f); return s;
}

static int tokenize(const struct llama_vocab * v, const char * s, llama_token ** out) {
    int n = -llama_tokenize(v, s, (int) strlen(s), NULL, 0, false, true);
    *out = malloc(sizeof(llama_token) * n);
    int m = llama_tokenize(v, s, (int) strlen(s), *out, n, false, true);
    if (m != n) { fprintf(stderr, "tokenize mismatch\n"); exit(1); }
    return n;
}

// decode tokens at positions [pos0, pos0+n); request logits for the last `n_out` tokens
static void decode(struct llama_context * c, const llama_token * t, int n, int pos0, int n_out) {
    struct llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        b.token[i] = t[i]; b.pos[i] = pos0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
        b.logits[i] = i >= n - n_out;
    }
    b.n_tokens = n;
    if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
}

static float * get_logits(struct llama_context * c, int n_out) {  // copy logits of the last n_out outputs
    float * l = malloc(sizeof(float) * (size_t) N_VOCAB * n_out);
    for (int j = 0; j < n_out; j++) memcpy(l + (size_t) j * N_VOCAB, llama_get_logits_ith(c, j - n_out), sizeof(float) * N_VOCAB);
    return l;
}

static void dump_state(struct llama_context * c, const char * dir, const char * name) {
    size_t n = llama_state_seq_get_size(c, 0);
    uint8_t * b = malloc(n);
    size_t w = llama_state_seq_get_data(c, b, n, 0);
    char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE * f = fopen(p, "wb"); fwrite(b, 1, w, f); fclose(f); free(b);
}

static int argmax(const float * l) { int b = 0; for (int i = 1; i < N_VOCAB; i++) if (l[i] > l[b]) b = i; return b; }

static void compare(FILE * js, const char * name, const float * a, const float * b, int n_out, int last) {
    double md = 0; int agree = 0;
    for (int j = 0; j < n_out; j++) {
        const float * x = a + (size_t) j * N_VOCAB, * y = b + (size_t) j * N_VOCAB;
        for (int i = 0; i < N_VOCAB; i++) { double d = fabs((double) x[i] - y[i]); if (d > md) md = d; }
        agree += argmax(x) == argmax(y);
    }
    fprintf(js, "    \"%s\": {\"max_abs_diff\": %.9g, \"argmax_agree\": %d, \"positions\": %d}%s\n", name, md, agree, n_out, last ? "" : ",");
}

static struct llama_context * mkctx(struct llama_model * m, int n_ctx, bool swa_full) {
    struct llama_context_params p = llama_context_default_params();
    p.n_ctx = n_ctx; p.n_batch = n_ctx; p.n_ubatch = n_ctx; p.n_seq_max = 1;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.swa_full = swa_full;
    p.cb_eval = cb_eval; p.cb_eval_user_data = NULL; p.no_perf = true;
    struct llama_context * c = llama_init_from_model(m, p);
    if (!c) { fprintf(stderr, "context failed\n"); exit(1); }
    return c;
}

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: internal <model.gguf> <in_dir> <out_dir>\n"); return 1; }
    const char * in = argv[2], * out = argv[3];
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 999;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const struct llama_vocab * v = llama_model_get_vocab(model);
    N_VOCAB = llama_vocab_n_tokens(v);

    llama_token *P, *RO, *RD, *RW, *LG;
    int np = tokenize(v, slurp(in, "prefix.txt"), &P);
    int no = tokenize(v, slurp(in, "r3_original.txt"), &RO);
    int nd = tokenize(v, slurp(in, "r3_decoy.txt"), &RD);
    int nw = tokenize(v, slurp(in, "r3_rewrite.txt"), &RW);
    int nl = tokenize(v, slurp(in, "long.txt"), &LG);

    // joint vs separate tokenisation of prefix+rewrite must agree (the boundary is a special token)
    char * joint = malloc(strlen(slurp(in, "prefix.txt")) + strlen(slurp(in, "r3_rewrite.txt")) + 1);
    strcpy(joint, slurp(in, "prefix.txt")); strcat(joint, slurp(in, "r3_rewrite.txt"));
    llama_token * J; int nj = tokenize(v, joint, &J);
    int joint_ok = nj == np + nw && !memcmp(J, P, np * sizeof(llama_token)) && !memcmp(J + np, RW, nw * sizeof(llama_token));

    char sp[4096]; snprintf(sp, sizeof sp, "%s/summary.json", out);
    FILE * js = fopen(sp, "w");
    fprintf(js, "{\n  \"n_vocab\": %d, \"n_layer\": %d, \"n_swa\": %d,\n", N_VOCAB, llama_model_n_layer(model), llama_model_n_swa(model));
    fprintf(js, "  \"tokens\": {\"prefix\": %d, \"r3_original\": %d, \"r3_decoy\": %d, \"r3_rewrite\": %d, \"long\": %d, \"joint_tokenisation_ok\": %d},\n", np, no, nd, nw, nl, joint_ok);
    fprintf(js, "  \"settings\": {\"flash_attn\": \"disabled\", \"n_gpu_layers\": 999, \"kv_type\": \"f16 (default)\", \"T1_T2_swa_full\": false, \"T3_swa_full\": true},\n");

    // ---------------- T2 ----------------
    int nctx = 4096;
    struct llama_context * c = mkctx(model, nctx, false);
    llama_memory_t mem = llama_get_memory(c);
    llama_token * PW = malloc(sizeof(llama_token) * (np + nw)); memcpy(PW, P, np * 4); memcpy(PW + np, RW, nw * 4);

    llama_memory_clear(mem, true); decode(c, PW, np + nw, 0, nw); float * L_iv = get_logits(c, nw);           // (iv) once
    llama_memory_clear(mem, true); decode(c, PW, np + nw, 0, nw); float * L_iv2 = get_logits(c, nw);          // (iv) rerun
    llama_memory_clear(mem, true); decode(c, P, np, 0, 1); decode(c, RW, nw, np, nw); float * L_iii = get_logits(c, nw);  // (iii)
    llama_memory_clear(mem, true); decode(c, P, np, 0, 1); decode(c, RO, no, np, 1);
    int rm_i = llama_memory_seq_rm(mem, 0, np, -1); decode(c, RW, nw, np, nw); float * L_i = get_logits(c, nw);           // (i)
    llama_memory_clear(mem, true); decode(c, P, np, 0, 1); decode(c, RD, nd, np, 1);
    int rm_ii = llama_memory_seq_rm(mem, 0, np, -1); decode(c, RW, nw, np, nw); float * L_ii = get_logits(c, nw);          // (ii)
    fprintf(js, "  \"T2\": {\n    \"seq_rm_ok\": [%d, %d],\n", rm_i, rm_ii);
    compare(js, "i_vs_iii", L_i, L_iii, nw, 0);
    compare(js, "ii_vs_iii", L_ii, L_iii, nw, 0);
    compare(js, "i_vs_ii", L_i, L_ii, nw, 0);
    compare(js, "i_vs_iv", L_i, L_iv, nw, 0);
    compare(js, "ii_vs_iv", L_ii, L_iv, nw, 0);
    compare(js, "iii_vs_iv", L_iii, L_iv, nw, 0);
    compare(js, "iv_vs_iv_rerun", L_iv, L_iv2, nw, 1);
    fprintf(js, "  },\n");

    // ---------------- T1 ----------------
    // prefix -> snapshot; then the original round-3 user turn + 64 greedy tokens -> snapshot
    llama_memory_clear(mem, true); decode(c, P, np, 0, 1);
    dump_state(c, out, "t1_state_prefix.bin");
    decode(c, RO, no, np, 1);
    int pos = np + no;
    char gp[4096]; snprintf(gp, sizeof gp, "%s/t1_gen_tokens.txt", out); FILE * gf = fopen(gp, "w");
    for (int i = 0; i < 64; i++) {
        llama_token t = argmax(llama_get_logits_ith(c, -1));
        fprintf(gf, "%d\n", t);
        decode(c, &t, 1, pos++, 1);
    }
    fclose(gf);
    dump_state(c, out, "t1_state_extended.bin");
    fprintf(js, "  \"T1\": {\"k\": %d, \"extended_total_positions\": %d},\n", np, pos);
    llama_free(c);

    // ---------------- T3 ----------------
    // long input; snapshot once positions 0..FAR are computed; then the remaining positions, capturing the last query's attention rows
    const int FAR = 1;
    struct llama_context * c3 = mkctx(model, nctx, true);
    llama_memory_t mem3 = llama_get_memory(c3);
    llama_memory_clear(mem3, true);
    decode(c3, LG, FAR + 1, 0, 1);
    dump_state(c3, out, "t3_state_snap.bin");
    char ap[4096]; snprintf(ap, sizeof ap, "%s/t3_attn_lastrow.bin", out);
    F_ATTN = fopen(ap, "wb");
    decode(c3, LG + FAR + 1, nl - FAR - 1, FAR + 1, 1);
    fclose(F_ATTN); F_ATTN = NULL;
    dump_state(c3, out, "t3_state_full.bin");
    fprintf(js, "  \"T3\": {\"n_tokens\": %d, \"far_position\": %d, \"query_position\": %d, \"second_batch_first_pos\": %d}\n}\n",
            nl, FAR, nl - 1, FAR + 1);
    fclose(js);
    llama_free(c3); llama_model_free(model);
    return 0;
}
