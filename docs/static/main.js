/* BasisKV project page. All numbers are from the paper (arXiv:2611.02583). */
(() => {
  "use strict";

  /* ---------- Table 1: Value compression across models ---------- */
  const T1_COLS = [
    { k: "WikiT.", g: "ppl", lower: true }, { k: "C4", g: "ppl", lower: true },
    { k: "BoolQ", g: "mcq" }, { k: "ARC-E", g: "mcq" }, { k: "ARC-C", g: "mcq" },
    { k: "WinoG.", g: "mcq" }, { k: "PIQA", g: "mcq" }, { k: "HellaS.", g: "mcq" }, { k: "OB", g: "mcq" },
    { k: "Avg.", g: "avg" }, { k: "Comm.", g: "comm", lower: true },
  ];
  const T1 = {
    qwen8: {
      dense: [7.00, 9.17, .831, .802, .569, .728, .794, .786, .420, .704, 1.00],
      75: {
        "PaLU M-LRD": [8.66, 10.75, .794, .740, .522, .719, .779, .768, .394, .674, 1.00],
        "PaLU G-LRD": [8.24, 10.40, .793, .771, .556, .718, .796, .787, .408, .690, 1.00],
        "BasisKV": [7.28, 9.34, .818, .788, .544, .730, .793, .772, .424, .696, .375],
      },
      50: {
        "PaLU M-LRD": [14.84, 16.87, .763, .626, .421, .670, .739, .700, .356, .611, 1.00],
        "PaLU G-LRD": [10.65, 12.87, .720, .698, .502, .710, .767, .754, .406, .651, 1.00],
        "BasisKV": [8.26, 10.06, .804, .771, .519, .719, .788, .735, .398, .676, .250],
      },
    },
    llama8: {
      dense: [7.22, 9.77, .841, .796, .552, .741, .810, .792, .430, .709, 1.00],
      75: {
        "PaLU M-LRD": [8.60, 11.25, .832, .778, .528, .747, .795, .775, .430, .698, 1.00],
        "PaLU G-LRD": [7.98, 10.66, .837, .779, .529, .736, .792, .782, .430, .698, 1.00],
        "BasisKV": [8.61, 10.66, .846, .787, .534, .748, .795, .776, .440, .704, .375],
      },
      50: {
        "PaLU M-LRD": [16.09, 17.16, .725, .597, .364, .702, .738, .679, .376, .597, 1.00],
        "PaLU G-LRD": [10.61, 12.90, .813, .712, .462, .710, .764, .738, .396, .656, 1.00],
        "BasisKV": [11.50, 12.45, .831, .735, .490, .721, .773, .739, .422, .673, .250],
      },
    },
    qwen32: {
      dense: [7.61, 10.81, .865, .830, .606, .739, .822, .826, .460, .735, 1.00],
      75: {
        "PaLU M-LRD": [8.48, 11.46, .859, .814, .611, .715, .808, .816, .446, .724, 1.00],
        "PaLU G-LRD": [8.24, 11.27, .866, .808, .624, .736, .805, .819, .448, .729, 1.00],
        "BasisKV": [7.76, 10.92, .864, .832, .623, .716, .808, .825, .480, .735, .600],
      },
      50: {
        "PaLU M-LRD": [10.29, 13.35, .742, .740, .521, .710, .785, .769, .430, .671, 1.00],
        "PaLU G-LRD": [9.16, 12.07, .874, .749, .574, .740, .793, .795, .434, .708, 1.00],
        "BasisKV": [8.62, 11.62, .841, .809, .593, .715, .807, .808, .446, .717, .400],
      },
    },
  };

  /* ---------- Table 2: sparse attention across models ---------- */
  const RULER_COLS = ["S1", "S2", "MK1", "MK2", "MQ", "MV", "QA1", "QA2", "VT", "FWE", "Avg."];
  const LB_COLS = ["NQA", "MQA", "HQA", "MQue", "DRead", "GRep", "SAM", "PRetr", "LCC", "Avg."];
  const T2 = {
    llama8: {
      "Full-K": [[100, 100, 99, 83, 99, 95, 74, 48, 76.8, 52.67, 82.75], [28.06, 50.25, 52.23, 31.32, 32.34, 32.76, 44.5, 99.5, 52.22, 47.02]],
      "Loki": [[79, 96, 97, 18, 55.5, 53.25, 48, 32, 25, 48.33, 55.21], [27.72, 48.48, 52.04, 31.23, 29.54, 32.36, 46.06, 99.5, 51.95, 46.54]],
      "ShadowKV": [[99, 99, 98, 61, 97, 91.75, 74, 48, 28.4, 58, 75.41], [29.22, 51.06, 52.64, 31.49, 31.12, 30.99, 43.74, 99, 51.18, 46.72]],
      "LRQK": [[100, 100, 99, 76, 99, 93.25, 75, 47, 53.6, 48.67, 79.15], [27.9, 50, 52.13, 31.46, 30.63, 31, 45.37, 99.5, 51.61, 46.62]],
      "BasisKV": [[100, 100, 98, 78, 99.25, 94.5, 75, 47, 64.8, 46.67, 80.32], [29.05, 51.02, 52.51, 30.7, 28.95, 31.47, 44.9, 99.5, 54.05, 46.91]],
    },
    qwen8: {
      "Full-K": [[100, 100, 85, 61, 93.5, 96.5, 55, 36, 93.4, 88, 80.84], [25.35, 51.47, 51.61, 27.34, 17.89, 33.53, 46.52, 100, 62.06, 46.2]],
      "Loki": [[100, 99, 85, 38, 91, 90.75, 43, 27, 78.4, 73.33, 72.55], [26.47, 51.69, 51.11, 27.69, 22.58, 32.94, 44.94, 98, 55.09, 45.61]],
      "ShadowKV": [[100, 95, 84, 44, 83.75, 86.75, 53, 28, 82, 88.67, 74.52], [26.12, 50.47, 51.94, 27.32, 19.93, 33.82, 44.67, 91, 55.1, 44.49]],
      "LRQK†": [[100, 98, 86, 57, 93.75, 96.5, 51, 36, 91.2, 81.33, 79.08], [26.76, 49.5, 52.93, 26.86, 16.36, 33.22, 46.64, 100, 59.84, 45.79]],
      "BasisKV": [[100, 99, 86, 53, 94, 94, 54, 33, 93, 80.33, 78.63], [26.97, 50.94, 51.47, 26.63, 16.68, 32.86, 44.6, 98.5, 58.8, 45.27]],
    },
    qwen359: {
      "Full-K": [[100, 100, 100, 100, 100, 100, 86, 56, 100, 100, 94.2], [33.85, 53.95, 61.71, 47.02, 24.61, 31.04, 24.27, 29.42, 65.8, 41.3]],
      "Loki": [[100, 100, 100, 97, 99.75, 100, 80, 55, 100, 98.67, 93.04], [32.52, 54.51, 61.27, 47.14, 22.96, 31.1, 24.45, 30.17, 64.15, 40.92]],
      "ShadowKV": [[100, 99, 99, 100, 99, 95, 84, 58, 94.8, 99.67, 92.85], [33.14, 54.96, 61.87, 46.46, 23.09, 31.04, 23.84, 40.75, 61.35, 41.83]],
      "LRQK": [[100, 100, 100, 100, 100, 98.75, 85, 55, 99.2, 99, 93.7], [32.89, 53.2, 61.85, 47.15, 23.98, 30.9, 24.64, 30.92, 64.17, 41.08]],
      "BasisKV": [[100, 100, 100, 100, 100, 100, 83, 56, 100, 98, 93.7], [33.02, 54.29, 61, 46.31, 24.78, 30.74, 23.77, 35.08, 62.87, 41.32]],
    },
  };

  /* ---------- Table 3: sparse decoding ---------- */
  const T3 = [
    ["24K", 5.27, 5.17, 1.02, 28.63, 28.33, 1.01],
    ["32K", 6.70, 5.85, 1.15, 30.11, 29.00, 1.04],
    ["48K", 9.61, 7.31, 1.31, 33.02, 30.43, 1.09],
    ["64K", 12.58, 8.70, 1.45, 36.01, 31.93, 1.13],
    ["96K", 18.33, 11.77, 1.56, 41.78, 34.98, 1.19],
    ["128K", 23.85, 14.67, 1.63, 47.31, 37.87, 1.25],
  ];

  /* ---------- Model shapes for the calculator ---------- */
  const SHAPES = {
    llama8: { name: "Llama-3.1-8B", d: 4096, hq: 32, hkv: 8, dh: 128 },
    qwen8: { name: "Qwen3-8B", d: 4096, hq: 32, hkv: 8, dh: 128 },
    qwen32: { name: "Qwen3-32B", d: 5120, hq: 64, hkv: 8, dh: 128 },
  };

  const state = { "t1-model": "qwen8", "t1-budget": "75", "t2-model": "llama8", "t2-bench": "ruler", "calc-model": "llama8" };

  const fmt = (v, digits) => v.toFixed(digits);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

  function bestIndex(rows, col, lower) {
    const vals = rows.map((r) => r[col]);
    const target = lower ? Math.min(...vals) : Math.max(...vals);
    return vals.map((v) => Math.abs(v - target) < 1e-9);
  }

  function renderT1() {
    const m = T1[state["t1-model"]];
    const methods = m[state["t1-budget"]];
    const names = Object.keys(methods);
    const rows = names.map((n) => methods[n]);
    const best = T1_COLS.map((c, i) => bestIndex(rows, i, c.lower));
    const digits = (i) => (i < 2 ? 2 : 3);

    let h = '<thead><tr class="group"><th></th><th colspan="2" class="sep">PPL ↓</th><th colspan="7" class="sep">General MCQ ↑</th><th class="sep">MCQ ↑</th><th class="sep">Comm. ↓</th></tr><tr><th>Method</th>';
    T1_COLS.forEach((c, i) => {
      const sep = i === 0 || i === 2 || i === 9 || i === 10 ? " sep" : "";
      h += `<th class="${sep}${c.g === "avg" ? " avg" : ""}">${c.k === "Comm." ? "Relative" : c.k}</th>`;
    });
    h += "</tr></thead><tbody>";
    const row = (label, vals, cls, mark) => {
      let r = `<tr class="${cls}"><td>${label}</td>`;
      vals.forEach((v, i) => {
        const sep = i === 0 || i === 2 || i === 9 || i === 10 ? " sep" : "";
        const b = mark && mark[i] ? " best" : "";
        r += `<td class="${sep}${i === 9 ? " avg" : ""}${b}">${fmt(v, i === 10 ? (v === 1 ? 2 : 3) : digits(i))}</td>`;
      });
      return r + "</tr>";
    };
    h += row("Dense", m.dense, "dense");
    names.forEach((n, j) => { h += row(n, rows[j], n === "BasisKV" ? "ours" : "", best.map((b) => b[j])); });
    h += "</tbody>";
    document.getElementById("t1").innerHTML = h;
  }

  function renderT2() {
    const m = T2[state["t2-model"]];
    const bi = state["t2-bench"] === "ruler" ? 0 : 1;
    const cols = bi === 0 ? RULER_COLS : LB_COLS;
    const names = Object.keys(m);
    const sparse = names.filter((n) => n !== "Full-K");
    const rows = sparse.map((n) => m[n][bi]);
    const best = cols.map((_, i) => bestIndex(rows, i, false));
    let h = "<thead><tr><th>Method</th>";
    cols.forEach((c, i) => { h += `<th class="${i === cols.length - 1 ? "sep avg" : ""}">${c}</th>`; });
    h += "</tr></thead><tbody>";
    names.forEach((n) => {
      const vals = m[n][bi];
      const j = sparse.indexOf(n);
      const cls = n === "Full-K" ? "dense" : n === "BasisKV" ? "ours" : "";
      h += `<tr class="${cls}"><td>${n}</td>`;
      vals.forEach((v, i) => {
        const b = j >= 0 && best[i][j] ? " best" : "";
        h += `<td class="${i === cols.length - 1 ? "sep avg" : ""}${b}">${fmt(v, 2)}</td>`;
      });
      h += "</tr>";
    });
    h += "</tbody>";
    document.getElementById("t2").innerHTML = h;
    document.getElementById("t2-dagger").textContent = names.some((n) => n.includes("†")) ? "† See Appendix C.1 of the paper for this LRQK configuration." : "";
  }

  function renderT3() {
    let h = '<thead><tr class="group"><th></th><th colspan="3" class="sep">Attention block</th><th colspan="3" class="sep">Full-model decoding</th></tr>' +
      '<tr><th>Context</th><th class="sep">Dense</th><th>BasisKV</th><th>×</th><th class="sep">Dense</th><th>BasisKV</th><th>×</th></tr></thead><tbody>';
    T3.forEach((r) => {
      h += `<tr><td>${r[0]}</td><td class="sep">${fmt(r[1], 2)}</td><td>${fmt(r[2], 2)}</td><td class="x">${fmt(r[3], 2)}</td>` +
        `<td class="sep">${fmt(r[4], 2)}</td><td>${fmt(r[5], 2)}</td><td class="x">${fmt(r[6], 2)}</td></tr>`;
    });
    document.getElementById("t3").innerHTML = h + "</tbody>";
  }

  function renderCalc() {
    const s = SHAPES[state["calc-model"]];
    const r = +document.getElementById("calc-r").value;
    document.getElementById("calc-r-out").textContent = r;
    // Ring AllReduce moves 2(P-1)/P * d per token; ring AllGather of per-query-head latents moves (P-1)/P * Hq*r.
    const comm = (s.hq * r) / (2 * s.d);
    const vcache = r / s.dh;
    const kvcache = (s.dh + r) / (2 * s.dh);
    const bars = [
      { label: "Dense AllReduce", sub: "full-width attention output", v: 1, cls: "blue dense-bar" },
      { label: "BasisKV AllGather", sub: `${s.hq} heads × ${r} dims vs. 2 × d = ${2 * s.d}`, v: comm, cls: "" },
      { label: "Value cache width", sub: `${r} of ${s.dh} dims per KV head`, v: vcache, cls: "green" },
      { label: "K + V cache per token", sub: "exact Keys stay full width", v: kvcache, cls: "green" },
    ];
    const box = document.getElementById("calc-bars");
    box.innerHTML = "";
    bars.forEach((b) => {
      const row = el("div", "bar-row");
      row.append(el("div", "bar-label", `${b.label}<small>${b.sub}</small>`));
      const track = el("div", "bar-track");
      const fill = el("div", "bar-fill " + b.cls);
      fill.style.width = Math.min(100, b.v * 100) + "%";
      if (b.cls.includes("dense-bar")) fill.style.background = "#9aabb8";
      track.append(fill);
      row.append(track, el("div", "bar-val", b.v.toFixed(3).replace(/0+$/, "").replace(/\.$/, "") + "×"));
      box.append(row);
    });
    const match = { 96: "75%", 64: "50%" }[r];
    document.getElementById("calc-note").textContent =
      `${s.name}: d = ${s.d}, ${s.hq} query heads, ${s.hkv} KV heads, head dim ${s.dh}. ` +
      (match ? `V${r} is the ${match} budget in the paper; this traffic ratio matches the Comm. column of Table 1. ` : "") +
      "Traffic is the ideal ring volume, independent of the TP degree. The 16-dim routing residual is additional per-token state.";
  }

  function bindSegs() {
    document.querySelectorAll(".seg").forEach((seg) => {
      const group = seg.dataset.group;
      seg.addEventListener("click", (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        state[group] = btn.dataset.v;
        if (group.startsWith("t1")) renderT1();
        else if (group.startsWith("t2")) renderT2();
        else renderCalc();
      });
    });
    document.getElementById("calc-r").addEventListener("input", renderCalc);
  }

  function bindCopy() {
    document.querySelectorAll(".copy").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const text = document.getElementById(btn.dataset.copy).innerText;
        try {
          await navigator.clipboard.writeText(text);
          btn.textContent = "Copied";
        } catch { btn.textContent = "Select to copy"; }
        setTimeout(() => (btn.textContent = "Copy"), 1600);
      });
    });
  }

  function renderMath() {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }],
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
        throwOnError: false,
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    renderT1(); renderT2(); renderT3(); renderCalc();
    bindSegs(); bindCopy();
  });
  window.addEventListener("load", renderMath);
})();
