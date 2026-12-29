"""Experiment 1, internal layer: build inputs, run the C program, parse KV state, write results.

Prefix for T1/T2 = E4B replicate 1, script S3, path A, rounds 1-2 (with the model's own replies) rendered with the
GGUF's chat template exactly as LM Studio renders it with thinking off (no system turn).
T3 input = the same conversation's five rounds (path A) plus the generation prompt (> 512 tokens).

Usage: python3 src/internal/run_internal.py
"""
import json
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
from common import MODELS  # noqa: E402
from exp1_dialog import R3  # noqa: E402

GGUF = os.path.expanduser("~/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf")
LIBDIR = os.path.expanduser("~/.lmstudio/extensions/backends/llama.cpp-mac-arm64-apple-metal-advsimd-2.86.1")
IN = os.path.join(ROOT, "results", "internal", "in")
OUT = os.path.join(ROOT, "results", "internal", "out")
GLOBAL_LAYERS = [5, 11, 17, 23, 29, 35, 41]   # from GGUF gemma4.attention.sliding_window_pattern
N_OWN_KV = 24                                  # 42 layers - shared_kv_layers 18
GGML_F16 = 1


def render(turns, gen_prompt):
    """Gemma 4 chat template, thinking off, no system message."""
    s = "<bos>"
    for role, text in turns:
        s += "<|turn>" + ("model" if role == "assistant" else "user") + "\n"
        s += (text.strip() if role == "user" else text) + "<turn|>\n"
    if gen_prompt:
        s += "<|turn>model\n"
    return s


def r3_turn(text):
    return "<|turn>user\n" + text.strip() + "<turn|>\n<|turn>model\n"


def load_path(model="E4B", rep=1, script="S3", path="A"):
    rows = {}
    with open(os.path.join(ROOT, "logs", "exp1_dialog.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") == "call" and (r["model"], r["replicate"], r["script"], r["path"]) == (model, rep, script, path):
                rows[r["round"]] = r
    return rows


# ---------------- KV state parsing (format of llama_kv_cache::state_write at commit 59b7165) ----------------
class Reader:
    def __init__(self, b, off=0):
        self.b, self.o = b, off

    def take(self, fmt):
        v = struct.unpack_from("<" + fmt, self.b, self.o)
        self.o += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def raw(self, n):
        v = self.b[self.o:self.o + n]
        self.o += n
        return v


def parse_cache(rd, ext):
    n_stream = rd.take("I")
    caches = []
    for _ in range(n_stream):
        cell_count = rd.take("I")
        if cell_count == 0:
            caches.append({"pos": [], "layers": []})
            continue
        pos = []
        for _ in range(cell_count):
            p, nseq = rd.take("iI")
            if ext:
                rd.raw(12)
            rd.raw(4 * nseq)
            pos.append(p)
        v_trans, n_layer, _n_rot_k, _n_rot_v = rd.take("IIII")
        layers = []
        for _ in range(n_layer):
            ktype, krow = rd.take("iQ")
            layers.append({"k_type": ktype, "k_row": krow, "k": rd.raw(cell_count * krow)})
        for L in layers:
            if v_trans:
                vtype, vel, nemb = rd.take("iII")
                L.update(v_type=vtype, v_trans=True, v_el=vel, v_nemb=nemb, v=rd.raw(nemb * cell_count * vel))
            else:
                vtype, vrow = rd.take("iQ")
                L.update(v_type=vtype, v_trans=False, v_row=vrow, v=rd.raw(cell_count * vrow))
        caches.append({"pos": pos, "layers": layers})
    return caches


def parse_state(path):
    b = open(path, "rb").read()
    magic, _seq = struct.unpack_from("<Ii", b, 0)   # llama_context::state_seq_get_data header
    assert magic == 0xAF143CD8, hex(magic)
    for ext in (False, True):
        try:
            rd = Reader(b, 8)
            base = parse_cache(rd, ext)   # iSWA: base (global) cache first, then the SWA cache
            swa = parse_cache(rd, ext)
            if rd.o == len(b):
                return {"global": base[0], "swa": swa[0], "ext": ext}
        except struct.error:
            pass
    raise ValueError(f"could not parse {path}")


def rows_of(L, cell_idx):
    """K row bytes and V bytes for one cell."""
    k = L["k"][cell_idx * L["k_row"]:(cell_idx + 1) * L["k_row"]]
    if L["v_trans"]:
        n_cells = len(L["v"]) // (L["v_nemb"] * L["v_el"])
        v = b"".join(L["v"][(j * n_cells + cell_idx) * L["v_el"]:(j * n_cells + cell_idx + 1) * L["v_el"]] for j in range(L["v_nemb"]))
    else:
        v = L["v"][cell_idx * L["v_row"]:(cell_idx + 1) * L["v_row"]]
    return k, v


def compare_positions(sa, sb, kind, layer_ids, positions):
    ca, cb = sa[kind], sb[kind]
    ia = {p: i for i, p in enumerate(ca["pos"])}
    ib = {p: i for i, p in enumerate(cb["pos"])}
    out = []
    for li, (La, Lb) in enumerate(zip(ca["layers"], cb["layers"])):
        present = [p for p in positions if p in ia and p in ib]
        same = sum(1 for p in present if rows_of(La, ia[p]) == rows_of(Lb, ib[p]))
        out.append({"layer": layer_ids[li], "positions_checked": len(positions), "present_in_both": len(present),
                    "missing_in_extended": len([p for p in positions if p in ia and p not in ib]),
                    "bitwise_identical": same, "kv_type": [La["k_type"], La["v_type"]]})
    return out


def main():
    os.makedirs(IN, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    a = load_path()
    turns = [("user", a[1]["request"]["messages"][0]["content"]), ("assistant", a[1]["content"]),
             ("user", a[2]["request"]["messages"][2]["content"]), ("assistant", a[2]["content"])]
    prefix = render(turns, gen_prompt=False)
    full5 = turns + [("user", R3["original"]), ("assistant", a[3]["content"]),
                     ("user", a[4]["request"]["messages"][-1]["content"]), ("assistant", a[4]["content"]),
                     ("user", a[5]["request"]["messages"][-1]["content"]), ("assistant", a[5]["content"])]
    files = {"prefix.txt": prefix, "r3_original.txt": r3_turn(R3["original"]), "r3_decoy.txt": r3_turn(R3["decoy"]),
             "r3_rewrite.txt": r3_turn(R3["rewrite"]), "long.txt": render(full5, gen_prompt=True)}
    for n, s in files.items():
        open(os.path.join(IN, n), "w", encoding="utf-8").write(s)

    exe = os.path.join(HERE, "build", "internal")
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    subprocess.run(["clang", "-O2", "-I", os.path.join(HERE, "third_party", "llama.cpp-59b7165"), os.path.join(HERE, "internal.c"),
                    "-o", exe, f"-L{LIBDIR}", "-lllama", "-lggml-base", f"-Wl,-rpath,{LIBDIR}"], check=True)
    if "--parse-only" not in sys.argv:
        subprocess.run([exe, GGUF, IN, OUT], check=True, stderr=open(os.path.join(OUT, "stderr.log"), "w"))
    summ = json.load(open(os.path.join(OUT, "summary.json")))

    # token-count check against LM Studio (prompt of path A round 3 = prefix + original round-3 turn)
    lms_prompt = a[3]["usage"]["prompt_tokens"]
    summ["template_check"] = {"lmstudio_prompt_tokens_A_r3": lms_prompt,
                              "local_prefix_plus_r3_original": summ["tokens"]["prefix"] + summ["tokens"]["r3_original"],
                              "match": lms_prompt == summ["tokens"]["prefix"] + summ["tokens"]["r3_original"]}

    own_global = [l for l in GLOBAL_LAYERS if l < N_OWN_KV]
    own_swa = [l for l in range(N_OWN_KV) if l not in GLOBAL_LAYERS]

    # T1
    k = summ["T1"]["k"]
    s0 = parse_state(os.path.join(OUT, "t1_state_prefix.bin"))
    s1 = parse_state(os.path.join(OUT, "t1_state_extended.bin"))
    assert len(s0["global"]["layers"]) == len(own_global) and len(s0["swa"]["layers"]) == len(own_swa)
    summ["T1"]["global"] = compare_positions(s0, s1, "global", own_global, list(range(k)))
    summ["T1"]["swa"] = compare_positions(s0, s1, "swa", own_swa, list(range(k)))
    summ["T1"]["cell_ext"] = s0["ext"]

    # T3: KV of the far (low-index) position unchanged in global layers; attention of the last query by distance
    i = summ["T3"]["far_position"]; q = summ["T3"]["query_position"]
    t0 = parse_state(os.path.join(OUT, "t3_state_snap.bin"))
    t1 = parse_state(os.path.join(OUT, "t3_state_full.bin"))
    summ["T3"]["kv_far_global"] = compare_positions(t0, t1, "global", own_global, [i])
    summ["T3"]["kv_far_swa"] = compare_positions(t0, t1, "swa", own_swa, [i])
    raw = open(os.path.join(OUT, "t3_attn_lastrow.bin"), "rb").read()
    rd, attn = Reader(raw), {}
    while rd.o < len(raw):
        il, n_head, n_kv = rd.take("iii")
        attn[il] = [list(struct.unpack_from(f"<{n_kv}f", rd.raw(4 * n_kv))) for _ in range(n_head)]
    n_swa = summ["n_swa"]
    per_layer = []
    for il in sorted(attn):
        heads = attn[il]
        is_global = il in GLOBAL_LAYERS
        beyond = [heads[h][p] for h in range(len(heads)) for p in range(0, q + 1) if q - p >= n_swa]
        within = [heads[h][p] for h in range(len(heads)) for p in range(0, q + 1) if q - p < n_swa]
        padded = [heads[h][p] for h in range(len(heads)) for p in range(q + 1, len(heads[h]))]
        per_layer.append({"layer": il, "type": "global" if is_global else "sliding", "n_head": len(heads),
                          "w_far_pos_per_head": [heads[h][i] for h in range(len(heads))],
                          "beyond_window_count": len(beyond), "beyond_window_all_zero": all(w == 0.0 for w in beyond),
                          "beyond_window_max": max(beyond) if beyond else None,
                          "within_window_min": min(within), "row_sums": [round(sum(hh[:q + 1]), 6) for hh in heads],
                          "padding_all_zero": all(w == 0.0 for w in padded),
                          "boundary": {f"d{d}": {"min": min(heads[h][q - d] for h in range(len(heads))),
                                                  "max": max(heads[h][q - d] for h in range(len(heads)))}
                                       for d in (n_swa - 2, n_swa - 1, n_swa, n_swa + 1)}})
    summ["T3"]["per_layer"] = per_layer
    summ["T3"]["distance_far"] = q - i
    # mean attention by distance, for the figure
    curves = {"global": [0.0] * (q + 1), "sliding": [0.0] * (q + 1)}
    cnt = {"global": 0, "sliding": 0}
    for il, heads in attn.items():
        t = "global" if il in GLOBAL_LAYERS else "sliding"
        cnt[t] += len(heads)
        for hh in heads:
            for p in range(q + 1):
                curves[t][q - p] += hh[p]
    for t in curves:
        curves[t] = [x / cnt[t] for x in curves[t]]
    json.dump(curves, open(os.path.join(OUT, "t3_mean_attention_by_distance.json"), "w"))
    write_svg(curves, n_swa, os.path.join(ROOT, "results", "T3_attention_by_distance.svg"))

    json.dump(summ, open(os.path.join(ROOT, "results", "exp1_internal.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"template_check": summ["template_check"]}, ensure_ascii=False))
    for kind in ("global", "swa"):
        print("T1", kind, [(r["layer"], r["bitwise_identical"], r["present_in_both"], r["positions_checked"]) for r in summ["T1"][kind]])
    print("T3 far-position KV global", [(r["layer"], r["bitwise_identical"]) for r in summ["T3"]["kv_far_global"]])
    print("T3 far-position KV swa  ", [(r["layer"], r["present_in_both"], r["missing_in_extended"]) for r in summ["T3"]["kv_far_swa"]])
    for r in per_layer:
        print(f"T3 layer {r['layer']:2d} {r['type']:7s} beyond_n={r['beyond_window_count']} beyond_zero={r['beyond_window_all_zero']} "
              f"d511min={r['boundary']['d511']['min']:.3g} d512max={r['boundary']['d512']['max']:.3g} "
              f"max_beyond={r['beyond_window_max']} w_far={min(r['w_far_pos_per_head']):.3g}..{max(r['w_far_pos_per_head']):.3g}")


def write_svg(curves, n_swa, path):
    """Log-scale mean attention weight vs distance. Exact zeros have no place on a log axis,
    so they are drawn on a separate line below an axis break."""
    import math
    W, H = 760, 420
    L, R, T, BOT, ZERO = 84, 20, 52, 324, 350      # plot area; ZERO = y of the "weight is 0" line
    FLOOR = -6
    n = len(curves["global"])
    nonzero = [v for c in curves.values() for v in c if v > 0]
    assert min(nonzero) >= 10 ** FLOOR and max(nonzero) <= 1, "axis range does not cover the data"

    def x(d):
        return L + (W - L - R) * d / (n - 1)

    def y(v):
        return T + (BOT - T) * math.log10(v) / FLOOR if v > 0 else ZERO

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="PingFang TC, Noto Sans TC, sans-serif" font-size="12">',
             f'<rect width="{W}" height="{H}" fill="white"/>']
    for e in range(0, FLOOR - 1, -1):
        yy = y(10 ** e)
        parts.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W - R}" y2="{yy:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#555">{f"{10 ** e:.{-e}f}"}</text>')
    parts.append(f'<text x="{L - 8}" y="{ZERO + 4}" text-anchor="end" fill="#555">0</text>')
    # left axis with a break between the log part and the zero line, and the bottom axis
    axis_y = ZERO + 10
    parts.append(f'<path d="M{L},{T} V{BOT + 6} M{L - 5},{BOT + 11} L{L + 5},{BOT + 6} M{L - 5},{BOT + 16} L{L + 5},{BOT + 11} M{L},{BOT + 14} V{axis_y} H{W - R}" fill="none" stroke="#555"/>')
    for d in range(0, n, 256):
        parts.append(f'<line x1="{x(d):.1f}" y1="{axis_y}" x2="{x(d):.1f}" y2="{axis_y + 5}" stroke="#555"/>')
        parts.append(f'<text x="{x(d):.1f}" y="{axis_y + 18}" text-anchor="middle" fill="#555">{d}</text>')
    parts.append(f'<line x1="{x(n_swa):.1f}" y1="{T}" x2="{x(n_swa):.1f}" y2="{axis_y}" stroke="#777" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{x(n_swa) + 5:.1f}" y="{T + 13}" fill="#555">視窗大小 = {n_swa}</text>')
    for t, col in (("global", "#1f6fb2"), ("sliding", "#d1495b")):
        # one polyline per run of non-zero / zero weights: no line is drawn across the axis break
        start = 0
        for d in range(1, n + 1):
            if d == n or (curves[t][d] > 0) != (curves[t][start] > 0):
                pts = " ".join(f"{x(k):.2f},{y(curves[t][k]):.2f}" for k in range(start, d))
                parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.2" points="{pts}"/>')
                start = d
    for lx, col, label in ((L, "#1f6fb2", "全域層"), (L + 90, "#d1495b", "滑動視窗層（距離 ≥ 512 的權重恰為 0）")):
        parts.append(f'<line x1="{lx}" y1="26" x2="{lx + 22}" y2="26" stroke="{col}" stroke-width="2.5"/>')
        parts.append(f'<text x="{lx + 28}" y="30" fill="#333">{label}</text>')
    parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 14}" text-anchor="middle" fill="#333">與查詢位置的距離（位置索引差）</text>')
    parts.append(f'<text transform="translate(22 {(T + BOT) / 2}) rotate(-90)" text-anchor="middle" fill="#333">平均注意力權重（各層各頭平均，對數刻度）</text>')
    parts.append("</svg>")
    open(path, "w", encoding="utf-8").write("\n".join(parts))


def redraw_figure():
    """Redraw the T3 figure from the stored curves; no model run, no other result file is touched."""
    curves = json.load(open(os.path.join(OUT, "t3_mean_attention_by_distance.json")))
    n_swa = json.load(open(os.path.join(OUT, "summary.json")))["n_swa"]
    write_svg(curves, n_swa, os.path.join(ROOT, "results", "T3_attention_by_distance.svg"))


if __name__ == "__main__":
    redraw_figure() if "--figure-only" in sys.argv else main()
