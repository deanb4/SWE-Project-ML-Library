import './style.css';
import './library.css';
import { renderNavbar } from './navbar.js';
import { API_URL, CLASS_NAMES } from './api.js';

renderNavbar();

// Interactive explainer of the C++ library. Each block below fills one page of library.html
// (#overview, #tensor, ...). Every number is computed here with the same math as the C++ code.

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const fmt = v => { if (typeof v !== "number") return v; if (Number.isInteger(v)) return String(v); if (Math.abs(v) < 5e-4) return "0"; return v.toFixed(3); };
const count = shape => shape.reduce((a, b) => a * b, 1);
const commas = n => n.toLocaleString("en-US");

// a block of code with some lines highlighted. Text after the comment mark ("//", or "#" for
// Python) is shown as a comment; the "//" in "http://" is not a comment.
function codeBlock(lines, hl, mark) {
  hl = hl || [];
  return `<div class="code">${lines.map((l, i) => {
    const k = mark === "#" ? l.indexOf("#") : l.search(/(?<!:)\/\//);
    const body = k >= 0 ? esc(l.slice(0, k)) + `<span class="cm">${esc(l.slice(k))}</span>` : esc(l);
    return `<div class="ln${hl.includes(i) ? " hl" : ""}">${body || " "}</div>`;
  }).join("")}</div>`;
}

// matrix HTML: data 2D; o = {title, shape, rows, cols, kind:'o'|'g'|'click'|'', id, dim(i,j), lit(i,j)}
function mx(data, o) {
  o = o || {}; const k = o.kind || "";
  let h = `<div><p class="mt ${k === "o" ? "o" : k === "g" ? "g" : ""}">${o.title || ""} <span class="sh">${o.shape ? "[" + o.shape + "]" : ""}</span></p><table class="mx ${k}" ${o.id ? `data-mx="${o.id}"` : ""}>`;
  if (o.cols) h += `<tr><th></th>${o.cols.map(c => `<th>${c}</th>`).join("")}</tr>`;
  data.forEach((r, i) => {
    h += `<tr>${o.cols || o.rows ? `<th>${o.rows ? o.rows[i] : ""}</th>` : ""}` + r.map((v, j) => `<td data-i="${i}" data-j="${j}" ${k ? 'tabindex="0"' : ""} class="${o.dim && o.dim(i, j) ? "dim" : ""}${o.lit && o.lit(i, j) ? " lit" : ""}">${fmt(v)}</td>`).join("") + "</tr>";
  });
  return h + "</table></div>";
}
const sym = s => `<div class="op-sym">${s}</div>`;

// little-endian bytes of a non-negative integer, as hex strings (how x86 stores numbers)
const leBytes = (n, size) => Array.from({ length: size }, (_, i) => Math.floor(n / 256 ** i) % 256).map(b => b.toString(16).toUpperCase().padStart(2, "0"));
const byteGroup = (bytes, label, lit) => `<div class="bgrp${lit ? " lit" : ""}"><div class="bb">${bytes.map(b => `<span>${b}</span>`).join("")}</div><small>${label}</small></div>`;

// the CNN behind the digit demo (examples/mnist_cnn_model.h), in parameters() order
const CNN_PARAMS = [
  ["conv1", "weight", [8, 1, 3, 3]], ["conv1", "bias", [8]],
  ["conv2", "weight", [16, 8, 3, 3]], ["conv2", "bias", [16]],
  ["fc1", "weight", [784, 128]], ["fc1", "bias", [1, 128]],
  ["fc2", "weight", [128, 10]], ["fc2", "bias", [1, 10]]];

// set by the Ops page, so links elsewhere can open it on a given op
let selectOp = null;
document.addEventListener("click", e => {
  const link = e.target.closest("[data-op]");
  if (link && selectOp) selectOp(link.dataset.op);
});

/* ===================== ROUTING ===================== */
const VIEWS = ["overview", "tensor", "ops", "autograd", "layers", "optim", "conv", "training", "app", "request"];
let current = null;
// The sections' ids are "v-" + the view name, so no element's id equals the hash: otherwise
// the browser would jump down to the section on load and hide the navbar above it.
function show() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
  VIEWS.forEach(n => { $("v-" + n).hidden = n !== v; });
  document.querySelectorAll(".side a.nv").forEach(a => a.classList.toggle("on", a.dataset.v === v));
  if (current && current !== v) window.scrollTo(0, 0);
  current = v;
}
window.addEventListener("hashchange", show);

/* ===================== OVERVIEW ===================== */
(function () {
  const L = [
    ["Programs", [["mnist_mlp", "784 → 128 → 10 MLP, about 97.8%", "training"], ["mnist_cnn", "two convs, then an MLP, about 98.6%", "conv"], ["xor", "the first test that autograd works", "autograd"], ["web app", "cnn_api.dll + FastAPI behind the digit demo", "app"]]],
    ["Models and training", [["Module", "model(x), parameters(), save, load", "layers"], ["Sequential", "runs layers in order", "layers"], ["SGD", "p −= lr × grad, in place", "optim"], ["Adam", "a step size for every weight", "optim"], ["data", "MNIST loaders, select_rows, TextDataset", "training"]]],
    ["Layers", [["Linear", "x @ W + ones @ b", "layers"], ["Conv2d", "im2col, then one matmul", "conv"], ["Embedding", "row lookup table", "layers"], ["LayerNorm", "normalize each row", "layers"], ["ReLU", "relu as a layer, no weights", "layers"]]],
    ["Ops and autograd", [["Function", "the ops, record(), backward rules", "ops"], ["Autograd", "topological sort, backward walk", "autograd"]]],
    ["Core", [["Tensor", "shape, dtype, grad, grad_fn", "tensor"], ["Storage", "raw bytes on the CPU", "tensor"]]]];
  let h = "";
  L.forEach(([lvl, boxes], i) => {
    h += `<div class="lvl">${lvl}</div><div class="boxes">${boxes.map(b => `<button class="abox" data-go="${b[2]}"><b>${b[0]}</b><span>${b[1]}</span></button>`).join("")}</div>`;
    if (i < L.length - 1) h += `<div class="down">↓ calls</div>`;
  });
  $("ovArch").innerHTML = h;
  $("ovArch").querySelectorAll("[data-go]").forEach(b => b.addEventListener("click", () => { location.hash = b.dataset.go; }));

  const C = [
    { n: "Storage", f: "storage.cpp", fields: [["void* buffer", "new std::byte[nbytes], freed in the destructor"], ["size_t nbytes", ""], ["Device device", "CPU only for now"]], m: "get_ptr(), get_nbytes(), copy_to(Device)" },
    { n: "Tensor", f: "tensor.cpp", fields: [["shared_ptr<Storage> data", "the bytes, shared by reshapes and copies", "Storage"], ["vector<int64_t> shape", ""], ["Dtype dtype · Device device", ""], ["bool requires_grad", "true for parameters and anything computed from them"], ["shared_ptr<GradSlot> grad_slot", "where the gradient lives, shared by every copy", "GradSlot"], ["shared_ptr<Function> grad_fn", "the op that made this tensor, empty for leaves", "Function"]], m: "full(), num_elements(), backward(), get_grad(), set_grad(), to(Device)" },
    { n: "GradSlot", f: "tensor.h", fields: [["shared_ptr<Tensor> grad", "empty until backward reaches this tensor", "Tensor"]], m: "a tiny box, so copies can share one gradient" },
    { n: "Function", f: "function.cpp", fields: [["string op_type", "\"add\", \"matmul\", \"relu\", \"layernorm\", …"], ["vector<shared_ptr<Tensor>> inputs", "copies of the inputs, made by record()", "Tensor"], ["shared_ptr<Tensor> saved_tensors", "extra data for backward: cross_entropy’s targets, embedding’s ids, layernorm’s eps", "Tensor"], ["vector<int> saved_dims", "transpose’s dims, im2col’s kernel, stride, padding"]], m: "add, sub, mul, div, matmul, sum, mean, relu, reshape, transpose, cross_entropy, im2col, backward(g)" },
    { n: "Autograd", f: "autograd.cpp", fields: [["static bool grad_enabled", "off during backward and evaluation"]], m: "topological_sort(root), backward(root), set_grad_enabled()" },
    { n: "Module", f: "module.cpp", fields: [["vector<Tensor> params", "copies of every registered layer’s parameters", "Tensor"]], m: "register_module(child), forward(x), operator()(x), parameters(), save(path), load(path)" },
    { n: "Sequential", f: "sequential.cpp", fields: [["vector<shared_ptr<Module>> layers", "run in the order they were added", "Module"]], m: "add(layer), forward(x). A Module." },
    { n: "Linear", f: "linear.cpp", fields: [["Tensor weight", "(in, out), He init", "Tensor"], ["Tensor bias", "(1, out), zeros", "Tensor"]], m: "forward(x), parameters(). A Module." },
    { n: "Conv2d", f: "conv2d.cpp", fields: [["Tensor weight", "(out_ch, in_ch, k, k)", "Tensor"], ["Tensor bias", "(out_ch)", "Tensor"], ["int stride · int padding", ""]], m: "forward(x) via im2col + matmul, parameters(). A Module." },
    { n: "Embedding", f: "embedding.cpp", fields: [["Tensor weight", "(vocab, embed_dim), normal(0, 0.02)", "Tensor"]], m: "forward(ids) for ids of shape (T) or (B, T), parameters(). Records an embedding node for backward." },
    { n: "LayerNorm", f: "layernorm.cpp", fields: [["Tensor gamma", "(dim), ones", "Tensor"], ["Tensor beta", "(dim), zeros", "Tensor"], ["double eps", "1e-5 by default"]], m: "forward(x), parameters(). Records a layernorm node for backward." },
    { n: "SGD", f: "optimizer.cpp", fields: [["vector<Tensor> params", "copies of every parameter", "Tensor"], ["float lr", ""]], m: "step(), zero_grad()" },
    { n: "Adam", f: "optimizer.cpp", fields: [["vector<Tensor> params", "copies of every parameter", "Tensor"], ["float lr · beta1 · beta2 · eps", "defaults 0.001, 0.9, 0.999, 1e-8"], ["int64_t t", "steps taken so far, for the bias correction"], ["vector<vector<float>> m, v", "running averages of grad and grad², one pair per weight"]], m: "step(), zero_grad()" },
    { n: "TextDataset", f: "data.cpp", fields: [["string vocab", "every distinct byte in the file, in byte order"], ["vector<uint8_t> encoded", "the whole file as character ids"], ["mt19937 rng", "picks the random windows"]], m: "encode(s), decode(ids), get_batch(B, T) → {x, y}, where y is x shifted one character" }];
  $("ovClasses").innerHTML = C.map(c => `<div class="card" id="card-${c.n}"><h4>${c.n}</h4><div class="file">${c.f}</div><ul>${c.fields.map(f => `<li class="${f[2] ? "ptr" : ""}" ${f[2] ? `data-t="${f[2]}" tabindex="0"` : ""}>${esc(f[0])}${f[2] ? " → " + f[2] : ""}${f[1] ? `<span class="d">${esc(f[1])}</span>` : ""}</li>`).join("")}</ul><div class="meth">${esc(c.m)}</div></div>`).join("");
  $("ovClasses").querySelectorAll("li.ptr").forEach(li => {
    const go = () => { document.querySelectorAll(".card").forEach(c => c.classList.remove("hot")); const t = $("card-" + li.dataset.t); t.classList.add("hot"); t.scrollIntoView({ block: "nearest", behavior: "smooth" }); };
    li.addEventListener("click", go); li.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  });

  const F = [
    ["src/storage.cpp", "Allocates and frees the raw bytes.", "Storage"],
    ["src/tensor.cpp", "The Tensor constructor checks, full(), num_elements(), backward() entry point.", "Tensor"],
    ["src/function.cpp", "Every op’s kernel, record(), and every backward rule, including embedding’s and layernorm’s. The biggest file.", "Function"],
    ["src/autograd.cpp", "Depth-first topological sort and the backward walk.", "Autograd"],
    ["src/module.cpp", "register_module, model(x), and saving and loading weights.", "Module"],
    ["src/sequential.cpp", "Runs a list of layers in order.", "Sequential"],
    ["src/relu.cpp", "relu wrapped as a layer, for Sequential.", "ReLU"],
    ["src/linear.cpp", "Fully connected layer.", "Linear"],
    ["src/conv2d.cpp", "Convolution built from im2col and matmul.", "Conv2d"],
    ["src/embedding.cpp", "Token lookup table.", "Embedding"],
    ["src/layernorm.cpp", "Per-row normalization.", "LayerNorm"],
    ["src/optimizer.cpp", "SGD and Adam.", "SGD, Adam"],
    ["src/data.cpp", "IDX loaders for MNIST, select_rows for batching, TextDataset for the GPT.", "data"],
    ["include/mllib/attention.h", "The plan for the GPT’s attention. The code is next.", "CausalSelfAttention"],
    ["app/cnn_api.cpp", "Four plain C functions around the CNN, built as cnn_api.dll on Windows and libcnn_api.so on Linux.", "web app"],
    ["app/server.py", "The FastAPI server behind the digit demo.", "web app"]];
  $("ovFiles").innerHTML = `<tr><th>File</th><th>What’s in it</th><th>Main piece</th></tr>` + F.map(f => `<tr><td>${f[0]}</td><td>${f[1]}</td><td class="mono">${f[2]}</td></tr>`).join("");
})();

/* ===================== TENSOR ===================== */
(function () {
  const SH = [[12], [3, 4], [4, 3], [2, 6], [2, 3, 2]]; let cur = 1;
  const strides = s => { const r = new Array(s.length); let st = 1; for (let d = s.length - 1; d >= 0; d--) { r[d] = st; st *= s[d]; } return r; };
  function idxs(s) { const out = []; const n = s.reduce((a, b) => a * b, 1); for (let f = 0; f < n; f++) { let rest = f; const ix = new Array(s.length); for (let d = s.length - 1; d >= 0; d--) { ix[d] = rest % s[d]; rest = Math.floor(rest / s[d]); } out.push(ix); } return out; }
  function render() {
    const s = SH[cur], st = strides(s);
    $("tsShapes").innerHTML = SH.map((x, i) => `<button data-i="${i}" class="${i === cur ? "on" : ""}">reshape(a, {${x.join(", ")}})</button>`).join("");
    $("tsShapes").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { cur = +b.dataset.i; render(); }));
    const all = idxs(s); let h = "";
    const cellH = (f, ix) => `<div class="cell" data-f="${f}" data-ix="${ix.join(",")}" tabindex="0">${f}<small>[${ix.join("][")}]</small></div>`;
    if (s.length === 1) { h = `<div class="tgrid" style="grid-template-columns:repeat(${s[0]},44px)">${all.map((ix, f) => cellH(f, ix)).join("")}</div>`; }
    else if (s.length === 2) { h = `<div class="tgrid" style="grid-template-columns:repeat(${s[1]},44px)">${all.map((ix, f) => cellH(f, ix)).join("")}</div>`; }
    else { h = `<div class="tblocks">`; for (let b = 0; b < s[0]; b++) { h += `<div class="tblock"><div class="cap">[${b}]</div><div class="tgrid" style="grid-template-columns:repeat(${s[2]},44px)">`; all.forEach((ix, f) => { if (ix[0] === b) h += cellH(f, ix); }); h += "</div></div>"; } h += "</div>"; }
    $("tsTensor").innerHTML = h;
    $("tsStrip").innerHTML = all.map((_, f) => `<div class="cell" id="ss${f}">${f}<small>byte ${f * 4}</small></div>`).join("");
    $("tsEx").classList.remove("live");
    $("tsEx").innerHTML = `shape {${s.join(", ")}} → strides {${st.join(", ")}}: one step along dim d skips stride[d] elements.<br>The last dim always has stride 1, so neighbors in a row sit next to each other in memory.`;
    $("tsTensor").querySelectorAll(".cell").forEach(c => {
      const on = () => {
        document.querySelectorAll("#tsStrip .cell,#tsTensor .cell").forEach(e => e.classList.remove("lit"));
        c.classList.add("lit"); const f = +c.dataset.f; $("ss" + f).classList.add("lit");
        const ix = c.dataset.ix.split(",").map(Number);
        $("tsEx").classList.add("live");
        $("tsEx").innerHTML = `index [${ix.join("][")}] → flat = ${ix.map((v, d) => `${v}·${st[d]}`).join(" + ")} = <b>${f}</b><br>byte offset = flat × sizeof(float) = ${f} × 4 = <b>${f * 4}</b>   (this is the same math as ((n·C + ch)·H + h)·W + w in im2col)`;
      };
      c.addEventListener("mouseenter", on); c.addEventListener("focus", on); c.addEventListener("click", on);
    });
  }
  render();

  let S1, S2, changed;
  function reset() { S1 = [1, 2, 3, 4, 5, 6]; S2 = [1, 4, 2, 5, 3, 6]; changed = null; rA(); }
  function rA() {
    const a = [S1.slice(0, 3), S1.slice(3)], r = [S1.slice(0, 2), S1.slice(2, 4), S1.slice(4)], t = [[S2[0], S2[1]], [S2[2], S2[3]], [S2[4], S2[5]]];
    const lit = (st, flat) => changed !== null && st === "S1" && flat === changed;
    const grid = (d, st, cols) => `<div class="tgrid" style="grid-template-columns:repeat(${cols},44px)">${d.flat().map((v, f) => `<div class="cell ${lit(st, f) ? "flash" : ""}">${fmt(v)}</div>`).join("")}</div>`;
    $("tsAlias").innerHTML = `
      <div class="tbox"><div class="nm">a <span class="sh">(2, 3)</span><span class="chip s1">→ S1</span></div>${grid(a, "S1", 3)}</div>
      <div class="tbox"><div class="nm">r = reshape(a, {3, 2})<span class="chip s1">→ S1</span></div>${grid(r, "S1", 2)}</div>
      <div class="tbox"><div class="nm">t = transpose(a, 0, 1)<span class="chip s2">→ S2</span></div>${grid(t, "S2", 2)}</div>
      <div class="tbox" style="grid-column:1/-1"><div class="nm">Storage S1 <span class="chip s1">shared by a and r</span></div><div class="strip">${S1.map((v, f) => `<div class="cell ${changed === f ? "flash" : ""}">${fmt(v)}<small>[${f}]</small></div>`).join("")}</div>
      <div class="nm" style="margin-top:8px">Storage S2 <span class="chip s2">owned by t, a reordered copy</span></div><div class="strip">${S2.map((v, f) => `<div class="cell">${fmt(v)}<small>[${f}]</small></div>`).join("")}</div></div>`;
  }
  $("tsWrite").addEventListener("click", () => {
    S1[1] = +(S1[1] - 0.5).toFixed(3); changed = 1; rA();
    $("tsAliasEx").innerHTML = `S1[1] is now ${fmt(S1[1])}. Both a and r changed, because they read the same bytes. t still shows ${fmt(S2[2])}: transpose copied the values into S2 when it ran, so later writes to S1 don’t reach it.<br>This is why reshape is nearly free and transpose costs a full copy.`;
  });
  $("tsReset").addEventListener("click", () => { reset(); $("tsAliasEx").textContent = "a and r point at storage S1. t points at its own storage S2."; });
  reset();

  $("tsCopy").innerHTML = `
<svg viewBox="0 0 900 300" role="img" aria-label="Three Tensor copies sharing one Storage and one GradSlot" style="width:100%;height:auto">
  <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--ink-3)"/></marker></defs>
  ${[["layer1.weight", "inside Linear", 40], ["params[0]", "SGD’s copy", 330], ["inputs[1]", "record()’s copy in the matmul Function", 620]].map(([n, d, x]) => `
  <rect x="${x}" y="20" width="240" height="96" rx="8" fill="var(--surface)" stroke="var(--amber)" stroke-width="2"/>
  <text x="${x + 14}" y="44" font-family="var(--mono)" font-size="15" font-weight="600" fill="var(--ink)">${n}</text>
  <text x="${x + 14}" y="64" font-family="var(--sans)" font-size="12.5" fill="var(--ink-2)">${d}</text>
  <text x="${x + 14}" y="86" font-family="var(--mono)" font-size="12" fill="var(--accent)">data →</text>
  <text x="${x + 14}" y="104" font-family="var(--mono)" font-size="12" fill="var(--green)">grad_slot →</text>
  <path d="M${x + 120},116 C${x + 120},170 ${x < 400 ? 340 : x < 600 ? 400 : 460},170 ${x < 400 ? 360 : x < 600 ? 400 : 440},205" stroke="var(--accent)" stroke-width="1.5" fill="none" marker-end="url(#ah)"/>
  <path d="M${x + 200},116 C${x + 200},180 ${x < 400 ? 560 : x < 600 ? 600 : 640},180 ${x < 400 ? 580 : x < 600 ? 610 : 640},205" stroke="var(--green)" stroke-width="1.5" fill="none" marker-end="url(#ah)"/>`).join("")}
  <rect x="250" y="208" width="210" height="64" rx="8" fill="var(--accent-soft)" stroke="var(--accent)"/>
  <text x="266" y="234" font-family="var(--mono)" font-size="14" font-weight="600" fill="var(--ink)">Storage</text>
  <text x="266" y="256" font-family="var(--sans)" font-size="12.5" fill="var(--ink-2)">784 × 128 floats, one copy</text>
  <rect x="520" y="208" width="230" height="64" rx="8" fill="var(--green-soft)" stroke="var(--green)"/>
  <text x="536" y="234" font-family="var(--mono)" font-size="14" font-weight="600" fill="var(--ink)">GradSlot</text>
  <text x="536" y="256" font-family="var(--sans)" font-size="12.5" fill="var(--ink-2)">grad → (784, 128) after backward</text>
</svg>
<p style="margin-top:10px">Three Tensors, one set of weights. <code>parameters()</code> returns copies, and <code>record()</code> saves copies of each op’s inputs. When autograd calls <code>set_grad</code> on the Function’s copy, it fills the shared GradSlot, so <code>SGD::step</code> can read the gradient through its own copy and write the update into the shared Storage. The layer sees the new weights on the next forward pass.</p>
<p class="muted">The fourth pointer, <code>grad_fn</code>, is not shared that way: each copy holds its own <code>shared_ptr</code> to the same Function. That’s why autograd identifies tensors by their <code>Function*</code> when it sorts the graph.</p>`;
})();

/* ===================== OPS ===================== */
(function () {
  const Gs = [1, 0.5, -1, 2, 0.25, -0.5, 1.5, -2];
  const gFor = (r, c) => Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => Gs[(i * c + j) % 8]));
  const ew = (a, b, f) => a.map((r, i) => r.map((v, j) => f(v, b[i][j])));
  const mmul = (a, b) => a.map(r => b[0].map((_, j) => r.reduce((s, v, k) => s + v * b[k][j], 0)));
  const T = a => a[0].map((_, j) => a.map(r => r[j]));
  const flat = a => a.flat();
  const shape = a => a.length + ", " + a[0].length;
  const reshape = (a, r, c) => { const f = flat(a); return Array.from({ length: r }, (_, i) => f.slice(i * c, i * c + c)); };
  const full = (a, v) => a.map(r => r.map(() => v));
  const AB = { a: [[1, 2], [3, 4]], b: [[0.5, -1], [2, 0.5]] };
  const sm = r => { const m = Math.max(...r), e = r.map(v => Math.exp(v - m)), s = e.reduce((x, y) => x + y); return e.map(v => v / s); };

  const EMB_IDS = [2, 0, 2];
  const LN_EPS = 1e-5;
  // mean, std = sqrt(variance + eps) and x̂ for every row, as layernorm_backward_kernel recomputes them
  const lnRows = x => x.map(r => { const d = r.length, m = r.reduce((a, c) => a + c) / d, v = r.reduce((a, c) => a + (c - m) ** 2, 0) / d, s = Math.sqrt(v + LN_EPS); return { m, s, xh: r.map(c => (c - m) / s) }; });

  const OPS = {
    add: { sig: "Tensor Function::add(const Tensor& a, const Tensor& b);", what: "Element-wise a + b. Shapes, dtypes and devices must match exactly: there is no broadcasting, which is why Linear builds its bias with ones @ bias.", sym: "+",
      I: AB, fwd: I => ew(I.a, I.b, (x, y) => x + y), bwd: (I, g) => ({ a: g, b: g }), cell: (I, i, j) => `${fmt(I.a[i][j])} + ${fmt(I.b[i][j])}`,
      rule: "Nudge a by 1 and the output moves by 1. Same for b. So both inputs get the incoming gradient unchanged.", code: ["if (op_type == \"add\") {", "    return {g, g};", "}"] },
    sub: { sig: "Tensor Function::sub(const Tensor& a, const Tensor& b);", what: "Element-wise a − b.", sym: "−", I: AB, fwd: I => ew(I.a, I.b, (x, y) => x - y), bwd: (I, g) => ({ a: g, b: g.map(r => r.map(v => -v)) }), cell: (I, i, j) => `${fmt(I.a[i][j])} − ${fmt(I.b[i][j])}`,
      rule: "The output moves +1 per unit of a and −1 per unit of b. So a gets g and b gets −g, written as sub(zeros, g).", code: ["if (op_type == \"sub\") {", "    Tensor zeros = Tensor::full(g.get_shape(), 0.0, g.get_dtype());", "    return {g, sub(zeros, g)};", "}"] },
    mul: { sig: "Tensor Function::mul(const Tensor& a, const Tensor& b);", what: "Element-wise a × b.", sym: "×", I: AB, fwd: I => ew(I.a, I.b, (x, y) => x * y), bwd: (I, g) => ({ a: ew(g, I.b, (x, y) => x * y), b: ew(g, I.a, (x, y) => x * y) }), cell: (I, i, j) => `${fmt(I.a[i][j])} × ${fmt(I.b[i][j])}`,
      rule: "Freeze b and out = b·a, so the slope with respect to a is b. Freeze a and the slope with respect to b is a. Each is then multiplied by g.", code: ["if (op_type == \"mul\") {", "    const Tensor& b = *inputs[1];", "    return {mul(g, b), mul(g, a)};", "}"] },
    div: { sig: "Tensor Function::div(const Tensor& a, const Tensor& b);", what: "Element-wise a ÷ b.", sym: "÷", I: { a: [[1, 2], [3, 4]], b: [[0.5, -1], [2, 4]] }, fwd: I => ew(I.a, I.b, (x, y) => x / y), bwd: (I, g) => ({ a: ew(g, I.b, (x, y) => x / y), b: g.map((r, i) => r.map((v, j) => -v * I.a[i][j] / (I.b[i][j] * I.b[i][j]))) }), cell: (I, i, j) => `${fmt(I.a[i][j])} ÷ ${fmt(I.b[i][j])}`,
      rule: "a/b is a times the constant 1/b, so the slope for a is 1/b. As a function of b it is a·b⁻¹, whose slope is −a/b².", code: ["if (op_type == \"div\") {", "    // d(a/b)/da = 1/b, d(a/b)/db = -a/b^2", "    const Tensor& b = *inputs[1];", "    Tensor zeros = Tensor::full(b.get_shape(), 0.0, b.get_dtype());", "    return {div(g, b), sub(zeros, div(mul(g, a), mul(b, b)))};", "}"] },
    matmul: { sig: "Tensor Function::matmul(const Tensor& a, const Tensor& b);   // (M, K) @ (K, N) → (M, N)", what: "Matrix product of two 2D tensors. The kernel runs its loops in i, k, j order so the inner loop walks memory in a straight line and the compiler can vectorize it.", sym: "@",
      I: { a: [[1, 2, 0], [-1, 1, 3]], b: [[1, 0], [2, 1], [0, -1]] }, fwd: I => mmul(I.a, I.b), bwd: (I, g) => ({ a: mmul(g, T(I.b)), b: mmul(T(I.a), g) }),
      cell: (I, i, j) => I.a[i].map((v, k) => `${fmt(v)}×${fmt(I.b[k][j])}`).join(" + "),
      gcell: (I, g, name, i, j) => name === "a" ? `grad_a[${i}][${j}] = Σ_n g[${i}][n]·b[${j}][n] = ${g[i].map((v, n) => `${fmt(v)}×${fmt(I.b[j][n])}`).join(" + ")}   (that’s g @ bᵀ)` : `grad_b[${i}][${j}] = Σ_m a[m][${i}]·g[m][${j}] = ${I.a.map((r, m) => `${fmt(r[i])}×${fmt(g[m][j])}`).join(" + ")}   (that’s aᵀ @ g)`,
      rule: "Each output cell is a sum of products, so this is mul and add repeated. a[i][k] appears in every column of row i, so its gradient adds up those uses: g @ bᵀ. Likewise b[k][j] appears in every row, giving aᵀ @ g. The transposes make the shapes come out matching a and b.",
      code: ["if (op_type == \"matmul\") {", "    // out = a @ b  |  d/da = g @ b^T,  d/db = a^T @ g", "    const Tensor& b = *inputs[1];", "    return {matmul(g, transpose(b, 0, 1)), matmul(transpose(a, 0, 1), g)};", "}"] },
    sum: { sig: "Tensor Function::sum(const Tensor& a);   // any shape → (1)", what: "Adds every element. Accumulates in double to limit rounding error.", I: { a: [[1, 2, 3], [4, 5, 6]] }, fwd: I => [[flat(I.a).reduce((x, y) => x + y)]], bwd: (I, g) => ({ a: full(I.a, g[0][0]) }), cell: I => flat(I.a).map(fmt).join(" + "),
      rule: "Nudge any one element and the sum moves by exactly as much. So every element gets g.", code: ["if (op_type == \"sum\") {", "    // every element adds to the sum once, so each one gets g", "    return {Tensor::full(a.get_shape(), scalar_value(g), a.get_dtype())};", "}"] },
    mean: { sig: "Tensor Function::mean(const Tensor& a);   // any shape → (1), floats only", what: "Sum divided by the number of elements.", I: { a: [[1, 2, 3], [4, 5, 6]] }, fwd: I => [[flat(I.a).reduce((x, y) => x + y) / 6]], bwd: (I, g) => ({ a: full(I.a, g[0][0] / 6) }), cell: I => `(${flat(I.a).map(fmt).join(" + ")}) / 6`,
      rule: "Each element contributes 1/N of itself to the mean, so each gets g / N.", code: ["if (op_type == \"mean\") {", "    // every element adds 1/N of itself to the mean", "    double value = scalar_value(g) / static_cast<double>(a.num_elements());", "    return {Tensor::full(a.get_shape(), value, a.get_dtype())};", "}"] },
    relu: { sig: "Tensor Function::relu(const Tensor& a);", what: "max(0, x) element-wise. Floats only.", I: { a: [[1.5, -2, 0.5], [-0.5, 3, -1]] }, fwd: I => I.a.map(r => r.map(v => Math.max(0, v))), bwd: (I, g) => ({ a: g.map((r, i) => r.map((v, j) => I.a[i][j] > 0 ? v : 0)) }), cell: (I, i, j) => `max(0, ${fmt(I.a[i][j])})`,
      gcell: (I, g, n, i, j) => I.a[i][j] > 0 ? `a was ${fmt(I.a[i][j])} > 0, so the slope is 1 and g = ${fmt(g[i][j])} passes through` : `a was ${fmt(I.a[i][j])} ≤ 0, so the output is stuck at 0, the slope is 0, and the gradient is blocked`,
      rule: "Where the input was positive, the output equals the input (slope 1), so g passes through. Where it was negative, the output is 0 no matter what (slope 0), so the gradient stops.", code: ["if (op_type == \"relu\") {", "    // g passes through where a was positive, 0 elsewhere", "    ... relu_backward_kernel: out[i] = a[i] > 0 ? g[i] : 0", "}"] },
    reshape: { sig: "Tensor Function::reshape(const Tensor& a, const std::vector<int64_t>& shape);   // one dim may be -1", what: "Same elements, new shape. No data moves: the output points at the same Storage. One dimension may be −1, which is filled in from the element count.",
      I: { a: [[1, 2, 3], [4, 5, 6]] }, fwd: I => reshape(I.a, 3, 2), bwd: (I, g) => ({ a: reshape(g, 2, 3) }), cell: (I, i, j) => `flat element ${i * 2 + j}, same bytes as a`,
      rule: "Every element keeps its value, so the slope is 1. The gradient only needs to be read back in a’s shape.", code: ["if (op_type == \"reshape\") {", "    return {reshape(g, a.get_shape())};", "}"] },
    transpose: { sig: "Tensor Function::transpose(const Tensor& a, int dim0, int dim1);", what: "Swaps two dimensions. Unlike reshape, this allocates a new Storage and copies every element into its new position, using strides to find each source element.",
      I: { a: [[1, 2, 3], [4, 5, 6]] }, fwd: I => T(I.a), bwd: (I, g) => ({ a: T(g) }), cell: (I, i, j) => `out[${i}][${j}] = a[${j}][${i}]`,
      rule: "Values only move, so the slope is 1. Swapping the same two dims again puts the gradient back in a’s layout. saved_dims remembers which two dims.", code: ["if (op_type == \"transpose\") {", "    // swapping the same two dims again undoes it", "    return {transpose(g, saved_dims[0], saved_dims[1])};", "}"] },
    cross_entropy: { sig: "Tensor Function::cross_entropy(const Tensor& logits, const Tensor& targets);   // (N, C), INT64 (N) → (1)", what: "Mean over rows of −log softmax(row)[target]. Subtracting the row max before exp keeps large logits from overflowing without changing the result. targets is saved in saved_tensors for backward.",
      I: { logits: [[2, 1, 0.1], [0.5, 2.5, 0.3]] }, extra: { title: "targets", shape: "2 INT64", vals: [0, 2] },
      fwd: I => { const t = [0, 2]; return [[I.logits.reduce((s, r, i) => s - Math.log(sm(r)[t[i]]), 0) / 2]]; },
      bwd: (I, g) => ({ logits: I.logits.map((r, i) => sm(r).map((p, j) => (p - (j === [0, 2][i] ? 1 : 0)) / 2 * g[0][0])) }),
      cell: I => I.logits.map((r, i) => `−log ${fmt(sm(r)[[0, 2][i]])}`).join(" and ") + ", averaged",
      gcell: (I, g, n, i, j) => { const p = sm(I.logits[i])[j], y = j === [0, 2][i] ? 1 : 0; return `(softmax − onehot) / N × g = (${fmt(p)} − ${y}) / 2 × ${fmt(g[0][0])} = ${fmt((p - y) / 2 * g[0][0])}   ${y ? "negative: push the true class up" : "positive: push this class down"}`; },
      rule: "For one row, L = −z_target + log Σ e^z. Its slope with respect to z_k is softmax_k − 1 for the target and softmax_k otherwise: softmax − onehot. Divided by N because the loss is a mean.",
      code: ["if (op_type == \"cross_entropy\") {", "    // (softmax(logits) - one_hot(targets)) / N, times g", "    const int64_t* targets = ... saved_tensors ...;", "    cross_entropy_backward_kernel<T>(logits, targets, out, n, c, scalar_value(g));", "    return {Tensor(out_storage, a.get_shape(), ...)};", "}"] },
    embedding: { sig: "Tensor Embedding::forward(const Tensor& ids);   // ids (T) or (B, T) → (…, embed_dim)", what: "Not one of Function’s ops: Embedding copies the rows itself with memcpy, then records an \"embedding\" node by hand. Its only input is the table. The ids go in saved_tensors, because they are positions, not numbers, so they get no gradient.",
      I: { weight: [[0.1, -0.4, 0.3], [0.7, 0, -0.2], [-0.3, 0.6, 0.1], [0.4, -0.1, 0.6]] }, extra: { title: "ids", shape: "3 INT64", vals: EMB_IDS },
      fwd: I => EMB_IDS.map(id => I.weight[id].slice()),
      bwd: (I, g) => { const gw = I.weight.map(r => r.map(() => 0)); EMB_IDS.forEach((id, k) => g[k].forEach((v, j) => { gw[id][j] += v; })); return { weight: gw }; },
      cell: (I, i, j) => `ids[${i}] = ${EMB_IDS[i]}, so out[${i}] is a copy of table row ${EMB_IDS[i]}: weight[${EMB_IDS[i]}][${j}]`,
      gcell: (I, g, n, i, j) => { const ks = EMB_IDS.map((id, k) => id === i ? k : -1).filter(k => k >= 0); return ks.length ? `row ${i} was looked up at position${ks.length > 1 ? "s" : ""} ${ks.join(" and ")}, so it collects ${ks.map(k => `g[${k}][${j}]`).join(" + ")} = ${ks.map(k => fmt(g[k][j])).join(" + ")}` : `row ${i} was never looked up, so no gradient reaches it`; },
      rule: "out[k] = weight[ids[k]], so a table row only affects the output rows that copied it, each with slope 1. Its gradient is the sum of those rows’ gradients, and a row nobody looked up gets 0. Row 2 is looked up twice here, so it collects two.",
      code: ["if (op_type == \"embedding\") {", "    // d(table)/d(row id) = the output gradient at every position that looked up that row", "    Tensor grad_weight = Tensor::full(a.get_shape(), 0.0, a.get_dtype());", "    // embedding_backward_kernel:", "    for (size_t k = 0; k < num_ids; ++k)", "        for (size_t j = 0; j < embed_dim; ++j)", "            grad_weight[ids[k]][j] += g[k][j];", "    return {grad_weight};", "}"], hl: [6] },
    layernorm: { sig: "Tensor LayerNorm::forward(const Tensor& x);   // normalizes the last dim; gamma and beta are (dim)", what: "Also computed inside the layer, not by Function. LayerNorm records one \"layernorm\" node with inputs {x, gamma, beta} and eps in saved_tensors. Backward recomputes each row’s mean and std from the saved x instead of storing them.", sym: ",",
      I: { x: [[2, 4, 6, 8], [1, 1, 1, 5]], gamma: [[1.5, 0.5, 1, 2]], beta: [[0, 0.1, -0.2, 0.3]] }, shapes: { gamma: "4", beta: "4" },
      fwd: I => lnRows(I.x).map(st => st.xh.map((v, j) => I.gamma[0][j] * v + I.beta[0][j])),
      bwd: (I, g) => {
        const st = lnRows(I.x), d = I.x[0].length, gx = [], gg = [new Array(d).fill(0)], gb = [new Array(d).fill(0)];
        st.forEach((s, i) => {
          const dxh = g[i].map((v, j) => v * I.gamma[0][j]);
          const m1 = dxh.reduce((a, c) => a + c) / d, m2 = dxh.reduce((a, c, j) => a + c * s.xh[j], 0) / d;
          gx.push(dxh.map((v, j) => (v - m1 - s.xh[j] * m2) / s.s));
          g[i].forEach((v, j) => { gg[0][j] += v * s.xh[j]; gb[0][j] += v; });
        });
        return { x: gx, gamma: gg, beta: gb };
      },
      cell: (I, i, j) => { const s = lnRows(I.x)[i]; return `gamma[${j}] · (x − mean) / std + beta[${j}] = ${fmt(I.gamma[0][j])} · (${fmt(I.x[i][j])} − ${fmt(s.m)}) / ${fmt(s.s)} + ${fmt(I.beta[0][j])}`; },
      gcell: (I, g, n, i, j) => {
        const st = lnRows(I.x);
        if (n === "beta") return `Σ over rows of g[·][${j}] = ${g.map(r => fmt(r[j])).join(" + ")}`;
        if (n === "gamma") return `Σ over rows of g · x̂ = ${g.map((r, k) => `${fmt(r[j])}×${fmt(st[k].xh[j])}`).join(" + ")}`;
        const s = st[i]; return `(1/std) · (dx̂ − mean(dx̂) − x̂ · mean(dx̂·x̂)) with dx̂ = g · gamma. Row ${i}: std = ${fmt(s.s)}, x̂[${j}] = ${fmt(s.xh[j])}`;
      },
      rule: "beta is added to every row, so its gradient is the column sum of g. gamma multiplies x̂, so its gradient is the column sum of g·x̂. x is the tricky one: nudging one x also moves its row’s mean and std, which moves every x̂ in the row. The two mean(…) terms take exactly those side effects back out.",
      code: ["if (op_type == \"layernorm\") {", "    // layernorm_backward_kernel, for each row (mean and inv_std recomputed from x):", "    xhat[j]    = (x[j] - mean) * inv_std;", "    dxhat[j]   = g[j] * gamma[j];", "    dgamma[j] += g[j] * xhat[j];", "    dbeta[j]  += g[j];", "    grad_x[j]  = inv_std * (dxhat[j] - mean_dxhat - xhat[j] * mean_dxhat_xhat);", "    return {grad_x, grad_gamma, grad_beta};", "}"], hl: [6] }
  };
  const NAMES = Object.keys(OPS); let cur = "matmul";
  $("opList").innerHTML = NAMES.map(n => `<button data-n="${n}">${n}</button>`).join("") + `<button data-go="conv">im2col ↗</button>`;
  $("opList").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { if (b.dataset.go) { location.hash = b.dataset.go; return; } cur = b.dataset.n; render(); }));
  // the checker's loss: L = Σ g ⊙ out, so ∂L/∂out = g exactly
  function L(op, I, g) { const o = op.fwd(I); let s = 0; o.forEach((r, i) => r.forEach((v, j) => { s += v * g[i][j]; })); return s; }
  const shapeOf = (op, k, a) => (op.shapes && op.shapes[k]) || shape(a);
  function render() {
    const op = OPS[cur], I = JSON.parse(JSON.stringify(op.I)), out = op.fwd(I), g = out.length === 1 && out[0].length === 1 ? [[1]] : gFor(out.length, out[0].length), G = op.bwd(I, g);
    $("opList").querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.n === cur));
    $("opSig").textContent = op.sig; $("opWhat").textContent = op.what; $("opRule").textContent = op.rule;
    $("opCode").innerHTML = codeBlock(op.code, op.hl || [op.code.length > 2 ? op.code.length - 2 : 1]);
    const ins = Object.keys(I);
    let f = ""; ins.forEach((k, idx) => { f += mx(I[k], { title: k, shape: shapeOf(op, k, I[k]), kind: "click", id: "in-" + k }); if (idx < ins.length - 1) f += sym(op.sym); });
    if (op.extra) f += `<div><p class="mt">${op.extra.title} <span class="sh">[${op.extra.shape}]</span></p><table class="mx"><tr>${op.extra.vals.map(v => `<td>${v}</td>`).join("")}</tr></table></div>`;
    f += sym("→") + mx(out, { title: "out", shape: shape(out), kind: "o", id: "out" });
    $("opFwd").innerHTML = f;
    let b = mx(g, { title: "g = ∂L/∂out", shape: shape(g) }) + sym("→");
    ins.forEach(k => { b += mx(G[k], { title: "∂L/∂" + k, shape: shapeOf(op, k, G[k]), kind: "g", id: "g-" + k }); });
    $("opBwd").innerHTML = b;
    const ex = $("opEx"); ex.classList.remove("live"); ex.innerHTML = "Click an input number to nudge it and check the gradient. Hover an output or gradient number to see how it was computed.";
    $("opFwd").querySelectorAll('[data-mx="out"] td').forEach(td => { const on = () => { ex.classList.add("live"); const i = +td.dataset.i, j = +td.dataset.j; ex.innerHTML = `out[${i}][${j}] = ${op.cell(I, i, j)} = <b>${fmt(out[i][j])}</b>`; }; td.addEventListener("mouseenter", on); td.addEventListener("focus", on); });
    ins.forEach(k => {
      $("opBwd").querySelectorAll(`[data-mx="g-${k}"] td`).forEach(td => {
        const on = () => {
          ex.classList.add("live"); const i = +td.dataset.i, j = +td.dataset.j;
          ex.innerHTML = op.gcell ? op.gcell(I, g, k, i, j) + ` = <b>${fmt(G[k][i][j])}</b>` : `∂L/∂${k}[${i}][${j}] = <b>${fmt(G[k][i][j])}</b>   (${op.rule.split(".")[0].toLowerCase()})`;
        };
        td.addEventListener("mouseenter", on); td.addEventListener("focus", on);
      });
      $("opFwd").querySelectorAll(`[data-mx="in-${k}"] td`).forEach(td => {
        const go = () => {
          const i = +td.dataset.i, j = +td.dataset.j, e = 1e-4;
          const P = JSON.parse(JSON.stringify(I)), M = JSON.parse(JSON.stringify(I)); P[k][i][j] += e; M[k][i][j] -= e;
          const num = (L(op, P, g) - L(op, M, g)) / (2 * e);
          $("opFwd").querySelectorAll("td.sel").forEach(x => x.classList.remove("sel")); td.classList.add("sel");
          $("opBwd").querySelectorAll("td.lit").forEach(x => x.classList.remove("lit"));
          const gt = $("opBwd").querySelector(`[data-mx="g-${k}"] td[data-i="${i}"][data-j="${j}"]`); if (gt) gt.classList.add("lit");
          ex.classList.add("live");
          ex.innerHTML = `Check: L = Σ g ⊙ out. Nudge ${k}[${i}][${j}] up and down by 0.0001 and measure how L moves.<br>(L(+) − L(−)) / 0.0002 = <b>${fmt(num)}</b>     backward said ∂L/∂${k}[${i}][${j}] = <b>${fmt(G[k][i][j])}</b>   ${Math.abs(num - G[k][i][j]) < 1e-3 ? "✓ they match" : "✗ mismatch"}`;
        };
        td.addEventListener("click", go); td.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
      });
    });
  }
  selectOp = name => { if (OPS[name]) { cur = name; render(); } };
  render();
  $("opRecord").innerHTML = codeBlock([
    "void record(Tensor& out, const std::string& op_type, const std::vector<Tensor>& inputs,",
    "            std::vector<int> saved_dims = {}, std::shared_ptr<Tensor> saved_tensors = nullptr) {",
    "    if (!out.get_requires_grad() || !Autograd::is_grad_enabled()) {",
    "        return;                          // nothing to learn here, or we're inside backward",
    "    }",
    "    std::vector<std::shared_ptr<Tensor>> input_ptrs;",
    "    for (const Tensor& input : inputs) {",
    "        input_ptrs.push_back(std::make_shared<Tensor>(input));   // a copy: shares Storage and GradSlot",
    "    }",
    "    out.set_grad_fn(std::make_shared<Function>(op_type, input_ptrs, saved_tensors, saved_dims));",
    "}"], [7, 9]);
})();

/* ===================== AUTOGRAD ===================== */
(function () {
  const N = {
    x: { l: "x", s: "64, 784", k: "data", p: [70, 50] }, W1: { l: "W1", s: "784, 128", k: "param", p: [70, 130] }, ones1: { l: "ones", s: "64, 1", k: "data", p: [70, 250] }, b1: { l: "b1", s: "1, 128", k: "param", p: [70, 330] },
    mm1: { l: "mm1", op: "matmul", s: "64, 128", k: "op", in: ["x", "W1"], p: [230, 90] }, mmb1: { l: "mmb1", op: "matmul", s: "64, 128", k: "op", in: ["ones1", "b1"], p: [230, 290] },
    z1: { l: "z1", op: "add", s: "64, 128", k: "op", in: ["mm1", "mmb1"], p: [380, 190] }, h: { l: "h", op: "relu", s: "64, 128", k: "op", in: ["z1"], p: [520, 190] },
    W2: { l: "W2", s: "128, 10", k: "param", p: [520, 65] }, ones2: { l: "ones", s: "64, 1", k: "data", p: [520, 300] }, b2: { l: "b2", s: "1, 10", k: "param", p: [520, 380] },
    mm2: { l: "mm2", op: "matmul", s: "64, 10", k: "op", in: ["h", "W2"], p: [670, 130] }, mmb2: { l: "mmb2", op: "matmul", s: "64, 10", k: "op", in: ["ones2", "b2"], p: [670, 340] },
    logits: { l: "logits", op: "add", s: "64, 10", k: "op", in: ["mm2", "mmb2"], p: [805, 235] }, y: { l: "y", s: "64 INT64", k: "data", p: [805, 365] },
    loss: { l: "loss", op: "cross_entropy", s: "1", k: "op", in: ["logits"], save: "y", p: [928, 235] } };
  const OPSEQ = ["mm1", "mmb1", "z1", "h", "mm2", "mmb2", "logits", "loss"];
  const PROG = ["Tensor mm1    = F.matmul(x, W1);            // layer1.forward(x)", "Tensor mmb1   = F.matmul(ones, b1);", "Tensor z1     = F.add(mm1, mmb1);", "Tensor h      = F.relu(z1);", "Tensor mm2    = F.matmul(h, W2);            // layer2.forward(h)", "Tensor mmb2   = F.matmul(ones, b2);", "Tensor logits = F.add(mm2, mmb2);", "Tensor loss   = F.cross_entropy(logits, y);", "loss.backward();"];
  const VISIT = ["void visit(t, visited, order) {", "    Function* fn = t->get_grad_fn().get();", "    if (fn == nullptr || visited.count(fn) > 0) return;   // a leaf, or already done", "    visited.insert(fn);", "    for (auto input : fn->get_inputs()) visit(input, visited, order);", "    order.push_back(t);                                   // only after all its inputs", "}", "// topological_sort: visit(root), then std::reverse(order) so the root comes first"];
  const BACK = ["NoGrad no_grad;                                   // the grad math must not build a graph", "order = topological_sort(root);", "for (t : order) t->set_grad(none);                // clear old gradients", "accumulate_grad(*root, Tensor::full(shape, 1.0));  // dL/dL = 1", "for (t : order) {", "    if (!t->get_grad()) continue;", "    std::shared_ptr<Function> fn = t->get_grad_fn();", "    std::vector<Tensor> input_grads = fn->backward(*t->get_grad());", "    for (i = 0; i < inputs.size(); i++)", "        if (inputs[i]->get_requires_grad())", "            accumulate_grad(*inputs[i], input_grads[i]);   // grad += or grad =", "}"];
  const req = id => N[id].k !== "data";
  const steps = [];
  steps.push({ ph: 0, vis: new Set(), cur: null, code: ["prog", []], t: "Before the forward pass only the leaves exist. Parameters (amber) were created with requires_grad = true. Data (dashed) has requires_grad = false. No leaf has a grad_fn: nothing made them." });
  const vis = new Set();
  OPSEQ.forEach((id, i) => {
    vis.add(id); const n = N[id], ins = n.in.map(x => N[x].l);
    const rg = n.in.map(x => `${N[x].l}: ${req(x)}`).join(", ");
    steps.push({ ph: 0, vis: new Set(vis), cur: id, edges: n.in.map(x => [x, id]), code: ["prog", [i]],
      t: `${n.l} = ${n.op}(${ins.join(", ")}${n.save ? ", y" : ""})   shape (${n.s})<br>requires_grad = ${n.in.map(x => req(x)).join(" || ")} = true   (${rg})<br>record() stores Function{"${n.op}", inputs = [${ins.join(", ")}]${n.save ? ", saved_tensors = y" : ""}} in ${n.l}.grad_fn. Each input is saved as a copy that shares its Storage and GradSlot.` });
  });
  const order = [], stack = [], visited = new Set(), all = new Set(OPSEQ);
  steps.push({ ph: 1, vis: all, cur: "loss", stack: [], order: [], code: ["visit", []], t: "loss.backward() calls Autograd::backward(root = loss). First it sorts the graph so that every tensor comes before the tensors it was computed from. It uses a depth-first walk from the loss." });
  function visit(id) {
    const n = N[id];
    if (n.k !== "op") { steps.push({ ph: 1, vis: all, cur: id, stack: [...stack, id], order: [...order], code: ["visit", [1, 2]], t: `visit(${n.l}): no grad_fn, it’s a leaf, so return. Leaves never go in order: backward writes their gradients when it processes the op that used them.` }); return; }
    if (visited.has(id)) return;
    stack.push(id); visited.add(id);
    steps.push({ ph: 1, vis: all, cur: id, stack: [...stack], order: [...order], code: ["visit", [1, 3, 4]], t: `visit(${n.l}): has grad_fn ${n.op}, not visited yet. Mark it, then visit its inputs first: ${n.in.map(x => N[x].l).join(", ")}.` });
    n.in.forEach(visit);
    order.push(id);
    steps.push({ ph: 1, vis: all, cur: id, stack: [...stack], order: [...order], code: ["visit", [5]], t: `All of ${n.l}’s inputs are done, so push ${n.l} onto order. A tensor is only pushed after everything it depends on.` });
    stack.pop();
  }
  visit("loss");
  const rev = [...order].reverse();
  steps.push({ ph: 1, vis: all, cur: null, stack: [], order: rev, code: ["visit", [7]], rev: true, t: `Reverse it: order = [${rev.map(x => N[x].l).join(", ")}]. Now the loss is first and every tensor appears before its inputs, so when backward reaches a tensor, all of its gradient has already arrived.` });
  const grads = {};
  steps.push({ ph: 2, vis: all, cur: null, order: rev, grads: {}, code: ["back", [0, 1, 2]], t: "Grad mode is switched off (NoGrad), so the ops inside the backward rules don’t record anything. Every tensor in order gets its old gradient cleared." });
  grads.loss = "1";
  steps.push({ ph: 2, vis: all, cur: "loss", order: rev, grads: { ...grads }, code: ["back", [3]], t: "The loss gets gradient 1: nudging the loss by 1 changes the loss by 1. Every other gradient is built from this." });
  const RULE = {
    loss: "cross_entropy backward: (softmax(logits) − onehot(y)) / 64 × g → logits gets a (64, 10) gradient.",
    logits: "add backward: {g, g} → mm2 and mmb2 both get the same (64, 10) gradient.",
    mmb2: "matmul backward: ones gets g @ b2ᵀ, but ones has requires_grad = false, so it is skipped. b2 gets onesᵀ @ g = (1, 64) @ (64, 10) = (1, 10): the column sums of g.",
    mm2: "matmul backward: h gets g @ W2ᵀ = (64, 10) @ (10, 128) = (64, 128). W2 gets hᵀ @ g = (128, 64) @ (64, 10) = (128, 10).",
    h: "relu backward: g passes through where z1 > 0 and becomes 0 elsewhere → z1 gets (64, 128).",
    z1: "add backward: {g, g} → mm1 and mmb1 both get (64, 128).",
    mmb1: "matmul backward: ones is skipped again. b1 gets onesᵀ @ g = (1, 128).",
    mm1: "matmul backward: x has requires_grad = false, so its gradient is thrown away. W1 gets xᵀ @ g = (784, 64) @ (64, 128) = (784, 128)." };
  rev.forEach(id => {
    const n = N[id]; const got = n.in.filter(req); got.forEach(x => { grads[x] = N[x].s; });
    steps.push({ ph: 2, vis: all, cur: id, edges: n.in.map(x => [x, id]), back: true, order: rev, grads: { ...grads }, code: ["back", [4, 5, 6, 7, 8, 9, 10]], t: `t = ${n.l}: has a gradient, so call ${n.l}.grad_fn->backward(g).<br>${RULE[id]}<br>${n.in.filter(x => !req(x)).length ? "Skipped (requires_grad false): " + n.in.filter(x => !req(x)).map(x => N[x].l).join(", ") + "." : "Both inputs receive gradients through accumulate_grad."}` });
  });
  steps.push({ ph: 2, vis: all, cur: null, order: rev, grads: { ...grads }, done: true, code: ["back", []], t: "Done. W1, b1, W2 and b2 each hold a gradient with exactly their own shape. They were stored in the shared GradSlots, so optimizer.step() can read them through its own copies and update the weights in place." });

  let i = 0, timer = null;
  const PH = ["1. Forward: record() builds the graph", "2. topological_sort", "3. backward walk"];
  function box(id, st) {
    const n = N[id], [cx, cy] = n.p, w = n.k === "op" && n.op === "cross_entropy" ? 136 : 108, h = 46, x = cx - w / 2, y = cy - h / 2;
    const visible = n.k !== "op" || st.vis.has(id); if (!visible) return "";
    const isCur = st.cur === id, hasG = st.grads && st.grads[id];
    const stroke = n.k === "data" ? "var(--ink-3)" : n.k === "param" ? "var(--amber)" : "var(--accent)";
    const fill = hasG ? "var(--green-soft)" : "var(--surface)";
    const ordIx = st.order ? st.order.indexOf(id) : -1;
    return `<g><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="${fill}" stroke="${isCur ? "var(--ink)" : hasG && n.k !== "op" ? "var(--green)" : stroke}" stroke-width="${isCur ? 3 : n.k === "data" ? 1.4 : 2}" ${n.k === "data" ? 'stroke-dasharray="5 4"' : ""}/>
      <text x="${cx}" y="${cy - 4}" text-anchor="middle" font-family="var(--mono)" font-size="13.5" font-weight="600" fill="var(--ink)">${n.l}${n.op ? ` <tspan font-weight="400" fill="var(--ink-2)" font-size="11">${n.op}</tspan>` : ""}</text>
      <text x="${cx}" y="${cy + 13}" text-anchor="middle" font-family="var(--mono)" font-size="11" fill="var(--ink-3)">(${n.s})</text>
      ${ordIx >= 0 ? `<circle cx="${x + w - 2}" cy="${y + 2}" r="10" fill="var(--accent)"/><text x="${x + w - 2}" y="${y + 6}" text-anchor="middle" font-size="11" font-family="var(--mono)" fill="var(--surface)">${ordIx}</text>` : ""}
      ${hasG ? `<text x="${cx}" y="${y + h + 14}" text-anchor="middle" font-family="var(--mono)" font-size="10.5" fill="var(--green)">grad (${st.grads[id]})</text>` : ""}</g>`;
  }
  function edge(a, b, st) {
    const A = N[a], B = N[b]; if (B.k === "op" && !st.vis.has(b)) return "";
    const x1 = A.p[0] + (A.op === "cross_entropy" ? 68 : 54), y1 = A.p[1], x2 = B.p[0] - (B.op === "cross_entropy" ? 68 : 54), y2 = B.p[1];
    const hl = st.edges && st.edges.some(e => e[0] === a && e[1] === b);
    const col = hl ? (st.back ? "var(--green)" : "var(--accent)") : "var(--ink-3)";
    return `<path d="M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}" fill="none" stroke="${col}" stroke-width="${hl ? 2.5 : 1.2}" opacity="${hl ? 1 : .6}" marker-end="url(#${hl ? (st.back ? "agG" : "agB") : "agA"})"/>`;
  }
  function render() {
    const st = steps[i];
    $("agPhase").innerHTML = PH.map((p, k) => `<button data-k="${k}" class="${st.ph === k ? "on" : ""}">${p}</button>`).join("");
    $("agPhase").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { stop(); i = steps.findIndex(s => s.ph === +b.dataset.k); render(); }));
    let s = `<defs>${[["agA", "var(--ink-3)"], ["agB", "var(--accent)"], ["agG", "var(--green)"]].map(([id, c]) => `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${c}"/></marker>`).join("")}</defs>`;
    Object.keys(N).forEach(id => (N[id].in || []).forEach(a => { s += edge(a, id, st); }));
    if (st.vis.has("loss")) { s += `<path d="M${N.y.p[0] + 54},${N.y.p[1]} C${N.y.p[0] + 90},${N.y.p[1]} ${N.loss.p[0]},${N.loss.p[1] + 60} ${N.loss.p[0]},${N.loss.p[1] + 24}" fill="none" stroke="var(--ink-3)" stroke-dasharray="4 4" stroke-width="1.2"/><text x="${N.y.p[0] + 70}" y="${N.y.p[1] - 6}" font-size="10.5" font-family="var(--mono)" fill="var(--ink-3)">saved_tensors</text>`; }
    Object.keys(N).forEach(id => { s += box(id, st); });
    $("agSvg").innerHTML = s;
    $("agText").innerHTML = st.t;
    $("agCount").textContent = `step ${i + 1} of ${steps.length}`;
    $("agL1").textContent = st.ph === 1 ? "Call stack (visit)" : st.ph === 2 ? "Gradients so far" : "Graph so far";
    $("agL2").textContent = st.ph === 0 ? "Functions recorded" : "order";
    $("agStack").innerHTML = st.ph === 1 ? (st.stack && st.stack.length ? st.stack.map(x => `visit(${N[x].l})`).join(" → ") : "empty") : st.ph === 2 ? (Object.keys(st.grads || {}).map(x => `${N[x].l}`).join(", ") || "none yet") : (OPSEQ.filter(x => st.vis.has(x)).map(x => N[x].l).join(", ") || "leaves only");
    $("agOrder").innerHTML = st.ph === 0 ? (OPSEQ.filter(x => st.vis.has(x)).map(x => `${N[x].l}.grad_fn = ${N[x].op}`).join("<br>") || "none") : (st.order && st.order.length ? `[${st.order.map(x => N[x].l === N[st.cur]?.l && st.ph === 2 ? `<b>${N[x].l}</b>` : N[x].l).join(", ")}]` + (st.rev ? "   ← reversed" : "") : "[ ]");
    const [which, hl] = st.code; $("agCode").innerHTML = codeBlock(which === "prog" ? PROG : which === "visit" ? VISIT : BACK, hl);
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; $("agPlay").textContent = "Play"; } }
  $("agNext").addEventListener("click", () => { stop(); i = Math.min(steps.length - 1, i + 1); render(); });
  $("agPrev").addEventListener("click", () => { stop(); i = Math.max(0, i - 1); render(); });
  $("agPlay").addEventListener("click", () => { if (timer) { stop(); return; } if (i >= steps.length - 1) i = 0; $("agPlay").textContent = "Pause"; timer = setInterval(() => { if (i >= steps.length - 1) { stop(); return; } i++; render(); }, 1100); });
  render();
})();

/* ===================== LAYERS AND MODULE ===================== */
(function () {
  // Module: step through the CNN's constructor
  const CODE = [
    "struct Cnn : Module {",
    "    Conv2d conv1{1, 8, 3, 2, 1};     // members are built first,",
    "    Conv2d conv2{8, 16, 3, 2, 1};    // each with its own random weights",
    "    Linear fc1{16 * 7 * 7, 128};",
    "    Linear fc2{128, 10};",
    "",
    "    Cnn() {",
    "        register_module(conv1);      // params.push_back(p) for each p in conv1.parameters()",
    "        register_module(conv2);",
    "        register_module(fc1);",
    "        register_module(fc2);",
    "    }",
    "    Tensor forward(const Tensor& images) const override;   // reshape, conv, relu, ..., fc2",
    "};",
    "",
    "Cnn model;",
    "SGD optimizer(model.parameters(), 0.1f);   // all 8 tensors at once",
    "Tensor logits = model(x);                    // Module::operator() just calls forward(x)"];
  const STEPS = [
    { lab: "members built", hl: [1, 2, 3, 4], n: 0 },
    { lab: "register_module(conv1)", hl: [7], n: 2 },
    { lab: "register_module(conv2)", hl: [8], n: 4 },
    { lab: "register_module(fc1)", hl: [9], n: 6 },
    { lab: "register_module(fc2)", hl: [10], n: 8 },
    { lab: "use the model", hl: [15, 16, 17], n: 8 }];
  let s = 0;
  function render() {
    const st = STEPS[s], prev = s > 0 ? STEPS[s - 1].n : 0, adding = s > 0 && s < STEPS.length - 1;
    $("mdSteps").innerHTML = STEPS.map((x, i) => `<button data-i="${i}" class="${i === s ? "on" : ""}">${x.lab}</button>`).join("");
    $("mdSteps").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { s = +b.dataset.i; render(); }));
    $("mdCode").innerHTML = codeBlock(CODE, st.hl);
    let h = `<tr><th>params[i]</th><th>copy of</th><th>shape</th><th>numbers</th></tr>`;
    CNN_PARAMS.forEach((p, i) => { if (i < st.n) h += `<tr class="${adding && i >= prev ? "lit" : ""}"><td>params[${i}]</td><td class="mono">${p[0]}.${p[1]}</td><td class="mono">(${p[2].join(", ")})</td><td class="num">${commas(count(p[2]))}</td></tr>`; });
    if (st.n === 0) h += `<tr><td colspan="4" class="muted">empty</td></tr>`;
    $("mdTable").innerHTML = h;
    const total = CNN_PARAMS.slice(0, st.n).reduce((a, p) => a + count(p[2]), 0);
    $("mdEx").innerHTML = s === 0 ? "conv1, conv2, fc1 and fc2 exist and hold their own weights, but Module’s params list is still empty.<br>model.parameters() would return nothing yet."
      : adding ? `${CNN_PARAMS[st.n - 2][0]}.parameters() returns {weight, bias}. The copies share Storage and GradSlot with the layer’s own tensors.<br>params now holds ${st.n} tensors, ${commas(total)} numbers.`
      : `model.parameters() returns all 8 copies, ${commas(total)} numbers. SGD updates the layers through them, and save() writes them to disk in this order.`;
  }
  render();
  $("mdSeqCode").innerHTML = codeBlock([
    "Sequential model;",
    "model.add(std::make_shared<Linear>(784, 128));   // add() calls register_module(*layer)",
    "model.add(std::make_shared<ReLU>());             // no parameters, so it registers nothing",
    "model.add(std::make_shared<Linear>(128, 10));",
    "",
    "SGD optimizer(model.parameters(), 0.1f);         // 4 tensors: both Linears' weight and bias",
    "Tensor logits = model(x);                        // out = layer->forward(out), layer by layer"], []);

  // Linear
  const x = [[1, 2], [0, 1], [2, -1]], W = [[0.5, -1], [1, 0.5]], b = [[0.1, 0.2]];
  const xw = x.map(r => [0, 1].map(j => r[0] * W[0][j] + r[1] * W[1][j])), ob = x.map(() => [0.1, 0.2]), out = xw.map((r, i) => r.map((v, j) => v + ob[i][j]));
  $("lyLin").innerHTML = mx(x, { title: "x", shape: "3, 2", rows: ["s0", "s1", "s2"] }) + sym("@") + mx(W, { title: "weight", shape: "2, 2" }) + sym("+") +
    mx([[1], [1], [1]], { title: "ones", shape: "3, 1" }) + sym("@") + mx(b, { title: "bias", shape: "1, 2" }) + sym("=") +
    mx(xw, { title: "x @ W", shape: "3, 2" }) + sym("+") + mx(ob, { title: "ones @ bias", shape: "3, 2" }) + sym("=") + mx(out, { title: "out", shape: "3, 2", kind: "o", id: "lin" });
  $("lyLinEx").textContent = "Hover an output number.";
  $("lyLin").querySelectorAll('[data-mx="lin"] td').forEach(td => {
    const on = () => {
      const i = +td.dataset.i, j = +td.dataset.j; $("lyLinEx").classList.add("live");
      $("lyLinEx").innerHTML = `out[s${i}][${j}] = x[s${i}] · W[:,${j}] + bias[${j}] = ${x[i][0]}×${W[0][j]} + ${x[i][1]}×${W[1][j]} + ${b[0][j]} = <b>${fmt(out[i][j])}</b><br>Backward: d bias = onesᵀ @ g sums g down the rows, because the same bias value was added to all ${x.length} rows.`;
    };
    td.addEventListener("mouseenter", on); td.addEventListener("focus", on);
  });
  $("lyLinCode").innerHTML = codeBlock(["Tensor Linear::forward(const Tensor& x) const {", "    Function F(\"linear\", {}, nullptr);", "    int64_t n = x.get_shape()[0];", "    Tensor ones = Tensor::full({n, 1}, 1.0, Dtype::FLOAT32);", "    return F.add(F.matmul(x, weight), F.matmul(ones, bias));", "}"], [3, 4]);

  // Embedding
  const E = [[0.12, -0.40, 0.33, 0.05], [0.71, 0.02, -0.18, 0.44], [-0.25, 0.56, 0.09, -0.31], [0.38, -0.07, 0.62, 0.15], [-0.52, 0.29, -0.11, 0.48], [0.04, 0.83, -0.36, -0.22]];
  const ids = [2, 0, 5, 2]; let sel = 0;
  function rE() {
    $("lyIds").innerHTML = `<span class="muted" style="font-size:14px">ids (4) INT64:</span>` + ids.map((v, k) => `<button data-k="${k}" class="mono${k === sel ? " on" : ""}">ids[${k}] = ${v}</button>`).join("");
    $("lyIds").querySelectorAll("button").forEach(btn => btn.addEventListener("click", () => { sel = +btn.dataset.k; rE(); }));
    const o = ids.map(v => E[v]);
    $("lyEmb").innerHTML = mx(E, { title: "weight", shape: "vocab 6, dim 4", rows: ["0", "1", "2", "3", "4", "5"], lit: i => i === ids[sel] }) + sym("→") + mx(o, { title: "out", shape: "4, 4", rows: ids.map((v, k) => `ids[${k}]`), kind: "o", lit: i => i === sel });
    const uses = ids.map((v, k) => v === ids[sel] ? k : -1).filter(k => k >= 0);
    $("lyEmbEx").classList.add("live");
    $("lyEmbEx").innerHTML = `token_id = ${ids[sel]} → weight_offset = ${ids[sel]} × embed_dim = ${ids[sel] * 4}, output_offset = ${sel} × 4 = ${sel * 4}<br>memcpy(out + ${sel * 4}, weight + ${ids[sel] * 4}, 4 × sizeof(float))<br>backward: grad_weight[${ids[sel]}] += ${uses.map(k => `g[${k}]`).join(" + ")}${uses.length > 1 ? `   (token ${ids[sel]} was looked up ${uses.length} times, so its row collects ${uses.length} gradients)` : ""}`;
  }
  rE();

  // LayerNorm
  const X = [[2, 4, 6, 8], [1, 1, 1, 5]];
  function rL() {
    const g = +$("lyG").value, bb = +$("lyB").value; $("lyGo").textContent = g.toFixed(2); $("lyBo").textContent = bb.toFixed(2);
    let h = `<tr><th>step</th><th>row 0</th><th>row 1</th></tr>`;
    const st = X.map(r => { const m = r.reduce((a, c) => a + c) / 4, v = r.reduce((a, c) => a + (c - m) ** 2, 0) / 4, sd = Math.sqrt(v + 1e-5), n = r.map(c => (c - m) / sd), o = n.map(c => g * c + bb); return { m, v, s: sd, n, o }; });
    const rowF = (lab, f) => `<tr><td>${lab}</td>${st.map((r, i) => `<td class="mono">${f(r, i)}</td>`).join("")}</tr>`;
    h += rowF("x", (r, i) => X[i].join(", "));
    h += rowF("mean", r => fmt(r.m));
    h += rowF("variance (population)", r => fmt(r.v));
    h += rowF("std = √(var + eps)", r => fmt(r.s));
    h += rowF("normalized = (x − mean) / std", r => r.n.map(fmt).join(", "));
    h += rowF("out = gamma · normalized + beta", r => `<b>${r.o.map(fmt).join(", ")}</b>`);
    $("lyLn").innerHTML = h;
  }
  $("lyG").addEventListener("input", rL); $("lyB").addEventListener("input", rL); rL();
})();

/* ===================== OPTIMIZERS ===================== */
(function () {
  $("opSgdCode").innerHTML = codeBlock(["void SGD::step() {", "    for (Tensor& p : params) {", "        if (!p.get_grad()) continue;", "        float* data = static_cast<float*>(p.get_data()->get_ptr());", "        const float* grad = static_cast<const float*>(p.get_grad()->get_data()->get_ptr());", "        for (size_t i = 0; i < p.num_elements(); ++i) {", "            data[i] -= lr * grad[i];       // writes into the shared Storage", "        }", "    }", "}"], [3, 4, 6]);
  $("opAdamCode").innerHTML = codeBlock([
    "void Adam::step() {",
    "    t++;",
    "    // m and v start at zero, so early on they are too small; dividing by these undoes that",
    "    const float correction1 = 1.0f - std::pow(beta1, static_cast<float>(t));",
    "    const float correction2 = 1.0f - std::pow(beta2, static_cast<float>(t));",
    "    for (size_t i = 0; i < params.size(); i++) {",
    "        // skip params without a grad; data and grad point into p's Storage, as in SGD",
    "        for (size_t j = 0; j < p.num_elements(); j++) {",
    "            m[i][j] = beta1 * m[i][j] + (1.0f - beta1) * grad[j];",
    "            v[i][j] = beta2 * v[i][j] + (1.0f - beta2) * grad[j] * grad[j];",
    "            float m_hat = m[i][j] / correction1;",
    "            float v_hat = v[i][j] / correction2;",
    "            data[j] -= lr * m_hat / (std::sqrt(v_hat) + eps);",
    "        }",
    "    }",
    "}"], [8, 9, 10, 11, 12]);

  // L = 50·a² + 0.005·b²: a's gradient is 10,000 times larger than b's at the same value
  const LR_SGD = 0.009, LR = 0.1, B1 = 0.9, B2 = 0.999, EPS = 1e-8, MAX_STEPS = 50;
  const grad = w => [100 * w[0], 0.01 * w[1]];
  const f4 = v => (v === 0 ? "0" : Math.abs(v) < 1e-3 ? v.toExponential(2) : v.toFixed(4));
  let sgd, adam, m, v, t, rows, last;
  function reset() { sgd = [1, 1]; adam = [1, 1]; m = [0, 0]; v = [0, 0]; t = 0; rows = [[0, 1, 1, 1, 1]]; last = null; render(); }
  function step() {
    if (t >= MAX_STEPS) return;
    t++;
    const gs = grad(sgd);
    const sgdStepB = LR_SGD * gs[1];
    sgd = sgd.map((w, i) => w - LR_SGD * gs[i]);
    const ga = grad(adam), c1 = 1 - Math.pow(B1, t), c2 = 1 - Math.pow(B2, t);
    last = { g: ga[1], b: adam[1], c1, c2, sgdStepB };
    for (let i = 0; i < 2; i++) {
      m[i] = B1 * m[i] + (1 - B1) * ga[i];
      v[i] = B2 * v[i] + (1 - B2) * ga[i] * ga[i];
      const mh = m[i] / c1, vh = v[i] / c2, upd = LR * mh / (Math.sqrt(vh) + EPS);
      adam[i] -= upd;
      if (i === 1) Object.assign(last, { m: m[1], v: v[1], mh, vh, upd });
    }
    rows.push([t, sgd[0], sgd[1], adam[0], adam[1]]);
  }
  function render() {
    const shown = rows.length > 9 ? [rows[0], null, ...rows.slice(-7)] : rows;
    $("adTable").innerHTML = `<tr><th>step</th><th>SGD a</th><th>SGD b</th><th>Adam a</th><th>Adam b</th></tr>` +
      shown.map(r => r ? `<tr class="${r[0] === t && t > 0 ? "lit" : ""}"><td>${r[0]}</td>${r.slice(1).map(x => `<td class="num">${x.toFixed(4)}</td>`).join("")}</tr>` : `<tr><td>…</td><td></td><td></td><td></td><td></td></tr>`).join("");
    $("adEx").innerHTML = !last ? "Press Step. Watch b: SGD barely moves it, because its gradient is tiny."
      : `step ${t}, weight b (the one with the tiny gradient):<br>grad = 0.01 × b = 0.01 × ${f4(last.b)} = ${f4(last.g)}<br>m = 0.9 × m + 0.1 × grad = ${f4(last.m)}      v = 0.999 × v + 0.001 × grad² = ${f4(last.v)}<br>m̂ = m / ${f4(last.c1)} = ${f4(last.mh)}      v̂ = v / ${f4(last.c2)} = ${f4(last.vh)}<br>Adam moves b by 0.1 × m̂ / (√v̂ + 1e-8) = <b>${f4(last.upd)}</b>.  SGD moves it by 0.009 × grad = <b>${f4(last.sgdStepB)}</b>.` + (t >= MAX_STEPS ? "<br>That’s 50 steps. Press Reset to start again." : "");
  }
  $("adStep").addEventListener("click", () => { step(); render(); });
  $("adTen").addEventListener("click", () => { for (let k = 0; k < 10; k++) step(); render(); });
  $("adReset").addEventListener("click", reset);
  reset();
})();

/* ===================== CONV ===================== */
(function () {
  $("cvT1").addEventListener("click", () => { $("cvP1").hidden = false; $("cvP2").hidden = true; $("cvT1").classList.add("on"); $("cvT2").classList.remove("on"); });
  $("cvT2").addEventListener("click", () => { $("cvP1").hidden = true; $("cvP2").hidden = false; $("cvT2").classList.add("on"); $("cvT1").classList.remove("on"); });
  const X = [[1, 2, 3], [4, 5, 6], [7, 8, 9]], K0 = [[1, 0], [0, 1]], K1 = [[1, 1], [1, 1]], B = [10, 20], WIN = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const cols = WIN.map(([oh, ow]) => [X[oh][ow], X[oh][ow + 1], X[oh + 1][ow], X[oh + 1][ow + 1]]);
  const W2 = [[1, 0, 0, 1], [1, 1, 1, 1]], Wt = [[1, 1], [0, 1], [0, 1], [1, 1]];
  const mm = cols.map(r => [0, 1].map(k => r.reduce((s, v, i) => s + v * Wt[i][k], 0)));
  const Bm = WIN.map(() => [10, 20]), out = mm.map((r, i) => r.map((v, k) => v + Bm[i][k]));
  const tr = [[0, 1, 2, 3].map(i => out[i][0]), [0, 1, 2, 3].map(i => out[i][1])];
  const RL = ["(0,0)", "(0,1)", "(1,0)", "(1,1)"], CL = ["0,0", "0,1", "1,0", "1,1"], KR = ["ki0", "ki1"], KC = ["kj0", "kj1"];
  const M = (name, shape, data, rows, cl, o) => Object.assign({ name, shape, data, rows, cols: cl }, o || {});
  const mX = () => M("x", "1, 1, 3, 3", X, ["h0", "h1", "h2"], ["w0", "w1", "w2"], { isX: true });
  const mCols = o => M("cols", "4 × 4", cols, RL, CL, Object.assign({ win: i => i }, o));
  const mWt = o => M("W, flattened", "4 × 2", Wt, CL, ["k0", "k1"], o);
  const mMM = o => M("cols @ W", "4 × 2", mm, RL, ["k0", "k1"], Object.assign({ win: i => i }, o));
  const mOut = o => M("out", "4 × 2", out, RL, ["k0", "k1"], Object.assign({ win: i => i }, o));
  const winTxt = i => { const [oh, ow] = WIN[i]; return `window (oh=${oh}, ow=${ow}) = ${X[oh][ow]} ${X[oh][ow + 1]} / ${X[oh + 1][ow]} ${X[oh + 1][ow + 1]}`; };
  const ST = [
    { n: "Setup", f: "Input x: 1 image, 1 channel, 3×3 → shape (1, 1, 3, 3)<br>Weight: 2 kernels, 1 input channel, 2×2 → shape (2, 1, 2, 2)<br>Bias: one value per kernel → shape (2). Stride 1, padding 0.", m: [mX(), M("k0", "2 × 2", K0, KR, KC), M("k1", "2 × 2", K1, KR, KC), M("bias", "2", [B], [""], ["k0", "k1"])] },
    { n: "1 Output size", f: "H_out = (H + 2·padding − kernel) / stride + 1 = (3 + 0 − 2) / 1 + 1 = <b>2</b>, and W_out = <b>2</b><br>A 2×2 kernel fits in 4 positions. Each position is a window.", m: [mX(), ...WIN.map(([oh, ow], i) => M("window " + RL[i], "2 × 2", [[X[oh][ow], X[oh][ow + 1]], [X[oh + 1][ow], X[oh + 1][ow + 1]]], ["", ""], ["", ""], { out: true, win: () => i, ex: () => winTxt(i) }))] },
    { n: "2 im2col", f: "cols = im2col(x): each window becomes one row<br>shape (N·H_out·W_out, C·k·k) = (4, 4)", m: [mX(), mCols({ out: true, ex: (i, j) => `row ${RL[i]} = ${winTxt(i)}<br>column ${CL[j]} = position (ki=${j >> 1}, kj=${j & 1}) inside the window → x[${WIN[i][0] + (j >> 1)}][${WIN[i][1] + (j & 1)}] = ${cols[i][j]}` })] },
    { n: "3 Flatten kernels", f: "reshape(weight, {2, −1}) → (2, 4), then transpose(…, 0, 1) → (4, 2)<br>Each kernel is now one column, lined up with the columns of cols.", m: [M("k0", "2 × 2", K0, KR, KC), M("k1", "2 × 2", K1, KR, KC), M("reshape → (2, 4)", "2 × 4", W2, ["k0", "k1"], CL), mWt({ out: true, ex: (i, k) => `W[${CL[i]}][k${k}] = kernel k${k} at (ki=${i >> 1}, kj=${i & 1}) = ${Wt[i][k]}` })] },
    { n: "4 Matmul", f: "cols (4×4) @ W (4×2) → (4×2)<br>Each cell is one window · one kernel: the convolution at that spot.", m: [mX(), mCols(), mWt(), mMM({ out: true, ex: (i, k) => `${RL[i]}, k${k}: ${cols[i].map((v, j) => `${v}×${Wt[j][k]}`).join(" + ")} = <b>${mm[i][k]}</b>` })] },
    { n: "5 Bias", f: "ones (4×1) @ reshape(bias, {1, 2}) → (4×2): the bias row copied to every window<br>out = (cols @ W) + that", m: [M("ones", "4 × 1", [[1], [1], [1], [1]], RL, [""]), M("bias", "1 × 2", [B], [""], ["k0", "k1"]), M("ones @ bias", "4 × 2", Bm, RL, ["k0", "k1"]), mMM(), mOut({ out: true, ex: (i, k) => `out[${RL[i]}][k${k}] = ${mm[i][k]} + ${B[k]} = <b>${out[i][k]}</b>` })] },
    { n: "6 Reshape", f: "reshape → (1, 4, 2), transpose(1, 2) → (1, 2, 4), reshape → (1, 2, 2, 2)<br>Each channel’s row of 4 folds into a 2×2 feature map.", m: [mOut(), M("transpose → (1, 2, 4)", "2 × 4", tr, ["k0", "k1"], RL),
      M("feature map k0", "2 × 2", [[tr[0][0], tr[0][1]], [tr[0][2], tr[0][3]]], ["oh0", "oh1"], ["ow0", "ow1"], { out: true, win: (i, j) => i * 2 + j, ex: (i, j) => { const w = i * 2 + j; return `k0 at (oh=${i}, ow=${j}): ${winTxt(w)} → ${cols[w][0]} + ${cols[w][3]} = ${mm[w][0]}, plus bias 10 = <b>${out[w][0]}</b>`; } }),
      M("feature map k1", "2 × 2", [[tr[1][0], tr[1][1]], [tr[1][2], tr[1][3]]], ["oh0", "oh1"], ["ow0", "ow1"], { out: true, win: (i, j) => i * 2 + j, ex: (i, j) => { const w = i * 2 + j; return `k1 at (oh=${i}, ow=${j}): ${winTxt(w)} → ${cols[w].join(" + ")} = ${mm[w][1]}, plus bias 20 = <b>${out[w][1]}</b>`; } }), mX()] }];
  let fs = 0;
  function lightX(w) { document.querySelectorAll("#fMats td.xc").forEach(td => { const [h, c] = td.dataset.hc.split(",").map(Number); td.classList.toggle("lit", w != null && h >= WIN[w][0] && h <= WIN[w][0] + 1 && c >= WIN[w][1] && c <= WIN[w][1] + 1); }); }
  function fR() {
    const st = ST[fs];
    $("fRail").innerHTML = ST.map((s, i) => `<button data-i="${i}" class="${i === fs ? "on" : ""}">${s.n}</button>`).join("");
    $("fRail").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { fs = +b.dataset.i; fR(); }));
    $("fFormula").innerHTML = st.f; const box = $("fMats"); box.innerHTML = "";
    st.m.forEach((m, mi) => {
      const d = document.createElement("div"); let h = `<p class="mt ${m.out ? "o" : ""}">${m.name} <span class="sh">[${m.shape}]</span></p><table class="mx ${m.out ? "o" : ""}">`;
      if (m.cols.some(c => c)) h += `<tr><th></th>${m.cols.map(c => `<th>${c}</th>`).join("")}</tr>`;
      m.data.forEach((r, i) => { h += `<tr>${m.rows.some(x => x) ? `<th>${m.rows[i]}</th>` : ""}` + r.map((v, j) => `<td ${m.isX ? `class="xc" data-hc="${i},${j}"` : ""} ${m.out ? 'tabindex="0"' : ""} data-m="${mi}" data-i="${i}" data-j="${j}">${v}</td>`).join("") + "</tr>"; });
      d.innerHTML = h + "</table>"; box.appendChild(d);
    });
    const ex = $("fEx"); ex.classList.remove("live"); ex.innerHTML = st.m.some(m => m.out) ? "Hover or tap a number in the outlined matrix." : "Press Next to start.";
    box.querySelectorAll("td[data-m]").forEach(td => {
      const m = st.m[+td.dataset.m]; if (!m.win && !m.ex) return;
      const on = () => { const i = +td.dataset.i, j = +td.dataset.j; box.querySelectorAll("td.sel").forEach(e => e.classList.remove("sel")); if (m.win) lightX(m.win(i, j)); if (m.ex && m.out) { td.classList.add("sel"); ex.classList.add("live"); ex.innerHTML = m.ex(i, j); } };
      td.addEventListener("mouseenter", on); td.addEventListener("click", on); td.addEventListener("focus", on);
      td.addEventListener("mouseleave", () => { if (!td.classList.contains("sel")) lightX(null); });
    });
  }
  $("fNext").addEventListener("click", () => { fs = Math.min(ST.length - 1, fs + 1); fR(); });
  $("fPrev").addEventListener("click", () => { fs = Math.max(0, fs - 1); fR(); });
  document.addEventListener("keydown", e => {
    if ($("v-conv").hidden || $("cvP1").hidden || /SELECT|INPUT/.test(document.activeElement.tagName)) return;
    if (e.key === "ArrowRight") { fs = Math.min(ST.length - 1, fs + 1); fR(); } if (e.key === "ArrowLeft") { fs = Math.max(0, fs - 1); fR(); }
  });
  fR();

  const H = 4, W = 4; let K, S, P, C, mode, steps, pos, Ho, Wo, timer = null;
  const val = (ch, h, w) => ch * 16 + h * 4 + w + 1;
  function build() {
    K = +$("lK").value; S = +$("lS").value; P = +$("lP").value; C = +$("lC").value; mode = $("lMode").value;
    Ho = Math.floor((H + 2 * P - K) / S) + 1; Wo = Math.floor((W + 2 * P - K) / S) + 1; steps = [];
    for (let oh = 0; oh < Ho; oh++) for (let ow = 0; ow < Wo; ow++) for (let ch = 0; ch < C; ch++) for (let ki = 0; ki < K; ki++) for (let kj = 0; kj < K; kj++) {
      const h = oh * S + ki - P, w = ow * S + kj - P, inside = h >= 0 && h < H && w >= 0 && w < W; steps.push({ oh, ow, ch, ki, kj, h, w, inside, idx: (ch * H + h) * W + w, row: oh * Wo + ow, col: (ch * K + ki) * K + kj });
    }
    pos = -1; stop(); lR();
  }
  function lR() {
    const cur = steps[pos]; const grad = new Array(C * H * W).fill(0);
    if (mode === "b") for (let i = 0; i <= pos; i++) if (steps[i].inside) grad[steps[i].idx] += 1;
    let html = ""; for (let ch = 0; ch < C; ch++) {
      html += `<div class="lg" style="grid-template-columns:repeat(${W + 2 * P},32px)"><div class="cap">channel ${ch}</div>`;
      for (let r = -P; r < H + P; r++) for (let q = -P; q < W + P; q++) {
        const isPad = r < 0 || r >= H || q < 0 || q >= W; let cls = "lc" + (isPad ? " pad" : "");
        if (cur && cur.ch === ch) { const h0 = cur.oh * S - P, w0 = cur.ow * S - P; if (r >= h0 && r < h0 + K && q >= w0 && q < w0 + K) cls += " win"; if (r === cur.h && q === cur.w) cls += " now"; }
        html += `<div class="${cls}">${isPad ? "0" : (mode === "f" ? val(ch, r, q) : grad[(ch * H + r) * W + q])}</div>`;
      }
      html += "</div>";
    }
    $("lImg").innerHTML = html;
    $("lImgLab").innerHTML = mode === "f" ? "<b>x</b>: input image 4×4. Dashed cells are padding (not stored, read as 0). Amber is the current window, blue outline the current pixel." : "<b>Gradient of x</b>: starts at 0, each pixel collects += from every slot it was copied to. When finished, each value is how many windows used that pixel.";
    let t = "<tr><th></th>"; for (let ch = 0; ch < C; ch++) for (let ki = 0; ki < K; ki++) for (let kj = 0; kj < K; kj++) t += `<th>${C > 1 ? ch + ":" : ""}${ki}${kj}</th>`; t += "</tr>";
    const filled = {}; steps.forEach((s, i) => { if (mode === "b" || i <= pos) filled[s.row * C * K * K + s.col] = s; });
    for (let r = 0; r < Ho * Wo; r++) {
      t += `<tr><th style="min-width:46px;text-align:right;padding-right:4px">(${Math.floor(r / Wo)},${r % Wo})</th>`;
      for (let c = 0; c < C * K * K; c++) { const s = filled[r * C * K * K + c], now = cur && cur.row === r && cur.col === c; t += `<td class="${s ? (s.inside ? "" : "p") : "e"}${now ? " now" : ""}">${s ? (mode === "f" ? (s.inside ? val(s.ch, s.h, s.w) : 0) : 1) : "."}</td>`; }
      t += "</tr>";
    }
    $("lCols").innerHTML = t;
    $("lColLab").innerHTML = mode === "f" ? `<b>cols</b>: ${Ho * Wo} rows, one per window (oh, ow), × ${C * K * K} columns, one per value in a window. Filled in order by <code>*out++</code>.` : `<b>g</b>: the gradient arriving for every slot of cols, all 1 here so you can count. Read in order by <code>in++</code>.`;
    if (!cur) { $("lState").innerHTML = `H_out = (${H} + 2·${P} − ${K}) / ${S} + 1 = <b>${Ho}</b>, W_out = <b>${Wo}</b><br>cols shape = (N·H_out·W_out, C·k·k) = (<b>${Ho * Wo}</b>, <b>${C * K * K}</b>), ${steps.length} runs of the innermost loop<br>Press Step to run the loops one iteration at a time.`; return; }
    const act = mode === "f" ? (cur.inside ? `*out++ = x_ptr[${cur.idx}] = <b>${val(cur.ch, cur.h, cur.w)}</b>` : "*out++ = <b>0</b>   (outside the image, so padding)") : (cur.inside ? `x_ptr[${cur.idx}] += *in   → gradient is now <b>${grad[cur.idx]}</b>;  in++` : "skip (padding slot has no pixel);  in++ anyway");
    $("lState").innerHTML = `iteration ${pos + 1} of ${steps.length}   n=0  <b>oh=${cur.oh} ow=${cur.ow}</b> (which window → row ${cur.row})   <b>ch=${cur.ch} ki=${cur.ki} kj=${cur.kj}</b> (which value → column ${cur.col})<br>h = oh·stride + ki − padding = ${cur.oh}·${S} + ${cur.ki} − ${P} = <b>${cur.h}</b><br>w = ow·stride + kj − padding = ${cur.ow}·${S} + ${cur.kj} − ${P} = <b>${cur.w}</b><br>inside = ${cur.inside}${cur.inside ? `   index = ((n·C + ch)·H + h)·W + w = ((0·${C} + ${cur.ch})·${H} + ${cur.h})·${W} + ${cur.w} = <b>${cur.idx}</b>` : ""}<br>${act}`;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; $("lPlay").textContent = "Play"; } }
  $("lStep").addEventListener("click", () => { stop(); if (pos < steps.length - 1) pos++; lR(); });
  $("lPlay").addEventListener("click", () => { if (timer) { stop(); return; } if (pos >= steps.length - 1) pos = -1; $("lPlay").textContent = "Pause"; timer = setInterval(() => { if (pos >= steps.length - 1) { stop(); return; } pos++; lR(); }, 320); });
  $("lFin").addEventListener("click", () => { stop(); pos = steps.length - 1; lR(); });
  $("lRst").addEventListener("click", () => { stop(); pos = -1; lR(); });
  ["lMode", "lK", "lS", "lP", "lC"].forEach(id => $(id).addEventListener("change", build));
  build();
})();

/* ===================== TRAINING ===================== */
(function () {
  const CODE = [
    "Tensor train_images = load_images(dir + \"/train-images.idx3-ubyte\");",
    "Tensor train_labels = load_labels(dir + \"/train-labels.idx1-ubyte\");",
    "Linear layer1(784, 128);",
    "Linear layer2(128, 10);",
    "std::vector<Tensor> params = layer1.parameters();",
    "for (const Tensor& p : layer2.parameters()) params.push_back(p);",
    "SGD optimizer(params, 0.1f);",
    "",
    "for (int epoch = 1; epoch <= epochs; ++epoch) {",
    "    std::shuffle(order.begin(), order.end(), generator);",
    "    for (int64_t start = 0; start < n; start += batch_size) {",
    "        std::vector<int64_t> rows(order.begin() + start, order.begin() + end);",
    "        Tensor x = select_rows(train_images, rows);",
    "        Tensor y = select_rows(train_labels, rows);",
    "",
    "        Tensor logits = layer2.forward(F.relu(layer1.forward(x)));",
    "        Tensor loss = F.cross_entropy(logits, y);",
    "",
    "        optimizer.zero_grad();",
    "        loss.backward();",
    "        optimizer.step();",
    "    }",
    "    Autograd::set_grad_enabled(false);       // no graph needed for testing",
    "    Tensor test_logits = layer2.forward(F.relu(layer1.forward(test_images)));",
    "    Autograd::set_grad_enabled(true);",
    "    accuracy(test_logits, test_labels);       // max_element(row, row + 10) - row",
    "}"];
  const ORDER = [7, 2, 10, 0, 5, 11, 3, 8, 1, 9, 4, 6], LAB = [5, 0, 4, 1, 9, 2, 1, 3, 1, 4, 3, 5];
  const STEPS = [
    { n: "Load data", hl: [0, 1], v: () => `<h3 style="margin-top:0">Reading an IDX file</h3><p>Every IDX file starts with a magic number, then its sizes as 4-byte big-endian integers, then the raw bytes.</p>
      <p class="mt">train-images.idx3-ubyte</p><div class="bytes">${byteGroup(["00", "00", "08", "03"], "magic: 08 = unsigned bytes, 03 = 3 dims")}${byteGroup(["00", "00", "EA", "60"], "0xEA60 = 60000 images")}${byteGroup(["00", "00", "00", "1C"], "0x1C = 28 rows")}${byteGroup(["00", "00", "00", "1C"], "28 cols")}${byteGroup(["00", "00", "…"], "47,040,000 pixel bytes")}</div>
      <p class="mt">train-labels.idx1-ubyte</p><div class="bytes">${byteGroup(["00", "00", "08", "01"], "magic: 1 dim")}${byteGroup(["00", "00", "EA", "60"], "60000 labels")}${byteGroup(["05", "00", "04", "…"], "one byte per label")}</div>
      <p>Bytes are combined with shifts: <code>(b0 &lt;&lt; 24) | (b1 &lt;&lt; 16) | (b2 &lt;&lt; 8) | b3</code>. Pixels become floats in [0, 1] by dividing by 255. Images come out as <b>(60000, 784) FLOAT32</b>, labels as <b>(60000) INT64</b>.</p>` },
    { n: "Build the model", hl: [2, 3, 4, 5, 6], v: () => `<h3 style="margin-top:0">Four parameter tensors</h3><div class="flow"><span class="fb p">W1 (784, 128)</span><span class="fb p">b1 (1, 128)</span><span class="fb p">W2 (128, 10)</span><span class="fb p">b2 (1, 10)</span></div>
      <p style="margin-top:12px">101,770 numbers in total. <code>parameters()</code> returns copies of these Tensors, so <code>params</code> holds four more Tensors that share the same Storage and GradSlot. That sharing is how the optimizer can update the layers it doesn’t own. <a href="#tensor">See the diagram</a>. With <a href="#layers">Module</a>, a model class collects this list for you.</p>` },
    { n: "Shuffle", hl: [9], v: () => `<h3 style="margin-top:0">A new random order every epoch</h3><p>order starts as 0, 1, 2, … (std::iota) and is shuffled each epoch so batches differ every time. Here with 12 images instead of 60,000:</p>
      <div class="drows">${ORDER.map(i => `<div class="drow">${i}</div>`).join("")}</div>` },
    { n: "Pick a batch", hl: [11, 12, 13], v: () => `<h3 style="margin-top:0">select_rows copies the chosen rows</h3><p>The next 4 indices from order are <b>${ORDER.slice(0, 4).join(", ")}</b>. select_rows memcpys those rows of images and labels into new, contiguous tensors. Using the same indices for both keeps every image paired with its label.</p>
      <p class="mt">Dataset (index : label)</p><div class="drows">${LAB.map((l, i) => `<div class="drow ${ORDER.slice(0, 4).includes(i) ? "pick" : ""}">${i} : ${l}</div>`).join("")}</div>
      <p class="mt">Batch</p><div class="drows">${ORDER.slice(0, 4).map(i => `<div class="drow pick">${i} : ${LAB[i]}</div>`).join("")}</div><p class="muted">With the real settings: x is (64, 784) and y is (64).</p>` },
    { n: "Forward", hl: [15], v: () => `<h3 style="margin-top:0">Shapes through the network</h3><div class="flow"><span class="fb">x (64, 784)</span><span class="ar">@</span><span class="fb p">W1 (784, 128)</span><span class="ar">+ bias →</span><span class="fb">(64, 128)</span><span class="ar">relu →</span><span class="fb">h (64, 128)</span><span class="ar">@</span><span class="fb p">W2 (128, 10)</span><span class="ar">+ bias →</span><span class="fb">logits (64, 10)</span></div>
      <p style="margin-top:12px">Every op records a Function, so this one line builds the 8-node graph that backward will walk. <a href="#autograd">Step through it</a>.</p>` },
    { n: "Loss", hl: [16], v: () => `<h3 style="margin-top:0">One number for the whole batch</h3><div class="flow"><span class="fb">logits (64, 10)</span><span class="ar">+</span><span class="fb">y (64)</span><span class="ar">cross_entropy →</span><span class="fb">loss (1)</span></div>
      <p style="margin-top:12px">For each image: softmax the 10 scores, take −log of the probability given to the true digit, then average over the 64 images. Random weights give about −log(1/10) = 2.30. A loss stuck at exactly 2.3026 means every score is equal, which usually means the input is all zeros.</p>` },
    { n: "zero_grad", hl: [18], v: () => `<h3 style="margin-top:0">Clear the old gradients</h3><div class="flow">${["W1", "b1", "W2", "b2"].map(p => `<span class="fb p">${p}.grad = none</span>`).join("")}</div><p style="margin-top:12px">accumulate_grad adds to whatever gradient is already there. Without this, gradients from every previous batch would pile up.</p>` },
    { n: "backward", hl: [19], v: () => `<h3 style="margin-top:0">Gradients for every parameter</h3><div class="flow">${[["W1", "784, 128"], ["b1", "1, 128"], ["W2", "128, 10"], ["b2", "1, 10"]].map(([p, s]) => `<span class="fb" style="border-color:var(--green)">${p}.grad (${s})</span>`).join("")}</div><p style="margin-top:12px">Sort the graph, then walk it from the loss back, calling each op’s backward rule. Each gradient has the same shape as its parameter. <a href="#autograd">The full walk is here</a>.</p>` },
    { n: "step", hl: [20], v: () => { const w = [0.2, -0.4, 0.1], g = [0.05, -0.2, 0.3]; return `<h3 style="margin-top:0">Move every weight downhill</h3><p>For each element: <code>data[i] -= lr * grad[i]</code> with lr = 0.1. Three elements of W1:</p>
      <div style="overflow-x:auto"><table class="files"><tr><th>before</th><th>grad</th><th>after</th></tr>${w.map((v, i) => `<tr><td>${fmt(v)}</td><td>${fmt(g[i])}</td><td class="mono">${fmt(v)} − 0.1 × ${fmt(g[i])} = <b>${fmt(v - 0.1 * g[i])}</b></td></tr>`).join("")}</table></div><p>A positive gradient means increasing the weight would raise the loss, so it goes down, and the reverse. The write goes straight into the shared Storage. <a href="#optim">Adam does this differently</a>.</p>`; } },
    { n: "Evaluate", hl: [22, 23, 24, 25], v: () => { const s = [0.1, 2.3, -1, 5.7, 0.2, 0, -0.4, 1.1, 0.3, -2]; return `<h3 style="margin-top:0">The prediction is the biggest score</h3><p>Grad mode is off, so no graph is built for the 10,000 test images. For each row of 10 scores:</p>
      <div class="drows" style="grid-template-columns:repeat(10,1fr)">${s.map((v, i) => `<div class="drow ${i === 3 ? "pick" : ""}" style="text-align:center">[${i}]<br>${v}</div>`).join("")}</div>
      <p><code>std::max_element(row, row + 10)</code> returns a pointer to 5.7. Subtracting <code>row</code> gives how many floats past the start it sits: <b>3</b>, so the guess is digit 3. Accuracy is the fraction of guesses that match the labels.</p>`; } }];
  let k = 0;
  function r() {
    $("trRail").innerHTML = STEPS.map((s, i) => `<button data-i="${i}" class="${i === k ? "on" : ""}">${i + 1} ${s.n}</button>`).join("");
    $("trRail").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { k = +b.dataset.i; r(); }));
    $("trCode").innerHTML = codeBlock(CODE, STEPS[k].hl); $("trVis").innerHTML = STEPS[k].v();
  }
  $("trNext").addEventListener("click", () => { k = Math.min(STEPS.length - 1, k + 1); r(); });
  $("trPrev").addEventListener("click", () => { k = Math.max(0, k - 1); r(); });
  r();
})();

/* ===================== SAVING AND THE APP ===================== */
(function () {
  // where each tensor sits in cnn.bin: 4 magic bytes + 8-byte count, then per tensor
  // 8 bytes of ndim, 8 per dim of shape, 4 per float
  let offset = 12;
  const T = CNN_PARAMS.map(([layer, kind, shape]) => {
    const n = count(shape), header = 8 + 8 * shape.length, row = { name: `${layer}.${kind}`, shape, n, start: offset, header, data: 4 * n };
    offset += header + 4 * n;
    return row;
  });
  const fileSize = offset;   // 412,292 bytes, the size of cnn.bin
  let sel = 0;
  function render() {
    const t = T[sel];
    $("svHeader").innerHTML =
      byteGroup(["4D", "4C", "4C", "42"], "magic: the letters MLLB") +
      byteGroup(leBytes(T.length, 8), `tensor count = ${T.length} (uint64)`) +
      byteGroup(leBytes(t.shape.length, 8), `${t.name}: ndim = ${t.shape.length}`, true) +
      t.shape.map((d, i) => byteGroup(leBytes(d, 8), `shape[${i}] = ${d}`, true)).join("") +
      byteGroup(["…"], `${commas(t.n)} floats, ${commas(t.data)} bytes`, true);
    $("svTable").innerHTML = `<tr><th>tensor</th><th>shape</th><th>starts at byte</th><th>header</th><th>floats</th></tr>` +
      T.map((r, i) => `<tr class="${i === sel ? "lit" : ""}" data-i="${i}" tabindex="0" style="cursor:pointer"><td>${r.name}</td><td class="mono">(${r.shape.join(", ")})</td><td class="num">${commas(r.start)}</td><td class="num">${r.header} B</td><td class="num">${commas(r.data)} B</td></tr>`).join("") +
      `<tr><td>end of file</td><td></td><td class="num"><b>${commas(fileSize)}</b></td><td></td><td></td></tr>`;
    $("svTable").querySelectorAll("tr[data-i]").forEach(tr => {
      const go = () => { sel = +tr.dataset.i; render(); };
      tr.addEventListener("click", go); tr.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
    });
    $("svEx").innerHTML = `${t.name} starts at byte ${commas(t.start)}: 8 bytes of ndim, ${t.shape.length} × 8 bytes of shape, then ${commas(t.n)} floats × 4 bytes.<br>load() reads ndim and the shape, checks them against the model’s own ${t.name}, and only then reads the floats straight into that tensor’s Storage.<br>Numbers are written as raw memory, which on x86 is little-endian: lowest byte first, the reverse of the IDX files MNIST comes in. Windows and Linux on x86-64 agree on byte order and on the sizes of these types, so the cnn.bin trained on Windows loads unchanged on the Linux server.<br>The file ends at byte ${commas(fileSize)}, which is exactly the size of cnn.bin.`;
  }
  render();
  $("svCode").innerHTML = codeBlock([
    "void Module::load(const std::string& path) {",
    "    std::ifstream file(path, std::ios::binary);",
    "    char magic[4] = {};",
    "    uint64_t count = 0;",
    "    read_raw(file, magic, 4);",
    "    read_raw(file, &count, 1);",
    "    // throws unless the file opened and starts with \"MLLB\"",
    "    std::vector<Tensor> tensors = parameters();",
    "    // throws if count != tensors.size(): the file came from a different model",
    "    for (Tensor& p : tensors) {",
    "        // reads ndim and the shape; throws if either differs from p's",
    "        read_raw(file, static_cast<float*>(p.get_data()->get_ptr()), p.num_elements());",
    "    }",
    "}"], [11]);

  const FLOW = [
    ["canvas", "Your drawing. canvas.toBlob turns it into a PNG, and fetch sends it to the server as form data in a field named <code>file</code>."],
    ["POST /predict", "app/server.py, a FastAPI app. FastAPI matches the form field to the parameter in <code>predict(file: UploadFile)</code>. The handler is <code>async def</code>, so two predictions never run at the same time: the library’s grad on/off switch is one global, and a prediction takes well under a millisecond anyway."],
    ["image_to_pixels", "app/digit_model.py, with Pillow and numpy. Turns any image into 784 floats that look like an MNIST digit (the steps are below). An empty canvas raises ValueError, which the server turns into a 400: “no digit found in the image”."],
    ["ctypes", "Python’s built-in way to call C. <code>ctypes.CDLL</code> loads cnn_api.dll (libcnn_api.so on the Linux server), then each function’s argument and return types are declared. <code>restype = c_void_p</code> matters: by default ctypes assumes an int return and would cut the 64-bit model pointer in half. The DLL runs inside the Python process, so it can read the numpy array’s memory directly."],
    ["cnn_predict", "app/cnn_api.cpp. <code>extern \"C\"</code> keeps the name exactly as written, so ctypes can find it. It copies the 784 floats into a (1, 784) Tensor, normalizes them, runs the model and copies the 10 logits out. Every exception is caught and saved for <code>cnn_last_error()</code>, because a C++ exception reaching Python would crash the server."],
    ["Cnn::forward", "The same model class training used (examples/mnist_cnn_model.h), filled from cnn.bin by <code>cnn_load</code> once at startup. Grad mode is off, so no graph is recorded."],
    ["softmax", "Back in numpy: <code>exp(logits − max) / sum</code> turns the 10 scores into probabilities that add up to 1."],
    ["JSON", "<code>{\"prediction\": 7, \"probabilities\": [10 numbers]}</code>. The demo page sorts them and draws the bars."]];
  let f = 0;
  function renderFlow() {
    $("apFlow").innerHTML = FLOW.map((s, i) => `${i ? '<span class="ar">→</span>' : ""}<button class="fb${i === f ? " on" : ""}" data-i="${i}">${s[0]}</button>`).join("");
    $("apFlow").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { f = +b.dataset.i; renderFlow(); }));
    $("apEx").innerHTML = `<b>${FLOW[f][0]}</b>: ${FLOW[f][1]}`;
  }
  renderFlow();
})();

/* ===================== ONE PREDICTION, END TO END ===================== */
(function () {
  // ---- a drawing pad that sends a real request, so the steps can show real numbers ----
  const canvas = $("rqCanvas"), ctx = canvas.getContext("2d");
  ctx.lineWidth = 18; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "#000";
  let lastPoint = null, hasDrawing = false, busy = false;
  let live = null;   // what the last real request produced, or null
  function clearPad() { ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height); hasDrawing = false; }
  clearPad();
  const padPoint = e => { const b = canvas.getBoundingClientRect(); return { x: (e.clientX - b.left) * canvas.width / b.width, y: (e.clientY - b.top) * canvas.height / b.height }; };
  const padLine = (a, b) => { ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); };
  canvas.addEventListener("pointerdown", e => { if (busy) return; canvas.setPointerCapture(e.pointerId); lastPoint = padPoint(e); padLine(lastPoint, lastPoint); });
  canvas.addEventListener("pointermove", e => { if (!lastPoint) return; const p = padPoint(e); padLine(lastPoint, p); lastPoint = p; });
  const stopDrawing = () => { if (lastPoint) { lastPoint = null; hasDrawing = true; } };
  canvas.addEventListener("pointerup", stopDrawing); canvas.addEventListener("pointercancel", stopDrawing);
  $("rqClear").addEventListener("click", () => { if (!busy) clearPad(); });

  // a canvas showing gray pixels (0-255, or 0-1 when unit is true)
  function grayCanvas(w, h, data, unit) {
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const g = c.getContext("2d"), img = g.createImageData(w, h);
    for (let i = 0; i < w * h; i++) { const v = unit ? data[i] * 255 : data[i]; img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = v; img.data[4 * i + 3] = 255; }
    g.putImageData(img, 0, 0);
    return c;
  }
  function showCanvas(id, c, width) {
    c.style.width = width + "px"; c.style.imageRendering = "pixelated"; c.className = "stagecv";
    $(id).replaceChildren(c);
  }

  // The server's image_to_pixels, redone in the browser so each stage can be shown. The server
  // resizes with Pillow's Lanczos filter and the browser with its own, so pixels differ slightly.
  function preprocess() {
    const W = canvas.width, H = canvas.height, d = ctx.getImageData(0, 0, W, H).data;
    const gray = new Uint8ClampedArray(W * H); let total = 0;
    for (let i = 0; i < W * H; i++) { gray[i] = (d[4 * i] * 299 + d[4 * i + 1] * 587 + d[4 * i + 2] * 114) / 1000; total += gray[i]; }
    const mean = total / (W * H), inverted = mean > 127;
    if (inverted) for (let i = 0; i < W * H; i++) gray[i] = 255 - gray[i];
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (gray[y * W + x] > 50) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const res = { W, H, mean, inverted, gray };
    if (x1 < 0) return res;
    const cw = x1 - x0 + 1, ch = y1 - y0 + 1, crop = new Uint8ClampedArray(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) crop[y * cw + x] = gray[(y + y0) * W + x + x0];
    // ImageOps.contain: the longer side becomes 20, the other keeps the shape
    const fw = cw >= ch ? 20 : Math.max(1, Math.round(cw / ch * 20)), fh = ch >= cw ? 20 : Math.max(1, Math.round(ch / cw * 20));
    const dst = document.createElement("canvas"); dst.width = fw; dst.height = fh;
    const dc = dst.getContext("2d"); dc.imageSmoothingEnabled = true; dc.imageSmoothingQuality = "high";
    dc.drawImage(grayCanvas(cw, ch, crop), 0, 0, fw, fh);
    const fd = dc.getImageData(0, 0, fw, fh).data, fit = new Float32Array(fw * fh);
    for (let i = 0; i < fw * fh; i++) fit[i] = fd[4 * i] / 255;
    let s = 0, sr = 0, sc = 0;
    for (let r = 0; r < fh; r++) for (let c = 0; c < fw; c++) { const v = fit[r * fw + c]; s += v; sr += r * v; sc += c * v; }
    const comR = s ? sr / s : fh / 2, comC = s ? sc / s : fw / 2;
    const top = Math.min(Math.max(Math.round(14 - comR), 0), 28 - fh), left = Math.min(Math.max(Math.round(14 - comC), 0), 28 - fw);
    const px = new Float32Array(784);
    for (let r = 0; r < fh; r++) for (let c = 0; c < fw; c++) px[(r + top) * 28 + c + left] = fit[r * fw + c];
    return Object.assign(res, { box: [x0, y0, x1 + 1, y1 + 1], cw, ch, crop, fw, fh, fit, comR, comC, top, left, px });
  }

  // the same request the demo page sends (see classifyImage in api.js), timed
  $("rqRun").addEventListener("click", async () => {
    if (busy) return;
    if (!hasDrawing) { $("rqStatus").textContent = "Draw a digit first."; return; }
    busy = true; $("rqRun").disabled = true; $("rqStatus").textContent = "Sending…";
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (live && live.url) URL.revokeObjectURL(live.url);
    live = { blob, url: URL.createObjectURL(blob), pre: preprocess() };
    const body = new FormData();
    body.append("file", blob);
    const start = performance.now();
    try {
      const response = await fetch(API_URL, { method: "POST", body });
      live.ms = performance.now() - start;
      live.status = response.status;
      live.json = await response.json().catch(() => null);
      if (response.ok) {
        live.ranked = live.json.probabilities.map((p, i) => ({ label: CLASS_NAMES[i], prob: p })).sort((a, b) => b.prob - a.prob);
        $("rqStatus").innerHTML = `Sent a ${commas(blob.size)}-byte PNG. The server answered in ${live.ms.toFixed(0)} ms: <b>${live.json.prediction}</b> with probability ${live.ranked[0].prob.toFixed(4)}.<br>Every step below now shows your numbers.`;
      } else {
        $("rqStatus").innerHTML = `The server answered ${response.status}: ${esc(live.json && live.json.detail ? live.json.detail : "no details")}. The steps below show how far it got.`;
      }
    } catch (problem) {
      live.failed = true;
      $("rqStatus").innerHTML = `Couldn’t reach the server at ${esc(API_URL)}. Start it from the app folder with <code>python -m uvicorn server:app</code>, then try again.`;
    }
    busy = false; $("rqRun").disabled = false;
    render();
  });

  // ---- the steps ----
  const NEED = `<p class="muted">Draw a digit above and press Classify image to see your own numbers here.</p>`;
  const ok = () => live && live.json && live.ranked;
  // API_URL is a full address in development and just "/predict" when deployed
  const apiUrl = new URL(API_URL, location.href);
  const host = apiUrl.host, sameOrigin = apiUrl.origin === location.origin;
  const bars = list => list.map(r => `<div style="margin:6px 0"><div class="mono" style="display:flex;justify-content:space-between;font-size:13px"><span>${esc(r.label)}</span><span>${r.prob.toFixed(4)}</span></div><div style="height:8px;background:var(--rule);border-radius:99px;overflow:hidden"><div style="height:100%;width:${Math.min(100, r.prob * 100)}%;background:var(--accent)"></div></div></div>`).join("");
  const norm = p => (p - 0.1307) / 0.3081;
  const PY = "#";

  const STEPS = [
    { n: "Server starts", where: "server · Python, once", file: "app/server.py and app/digit_model.py", mark: PY, hl: [1, 6, 11],
      code: [
        "# app/server.py: runs once, when uvicorn imports this file",
        "model = DigitModel(DLL_PATH, WEIGHTS_PATH)",
        "",
        "# app/digit_model.py",
        "class DigitModel:",
        "    def __init__(self, dll_path, weights_path):",
        "        self.lib = ctypes.CDLL(str(dll_path))          # load the compiled model into this process",
        "        self.lib.cnn_load.argtypes = [ctypes.c_char_p]",
        "        self.lib.cnn_load.restype = ctypes.c_void_p     # a 64-bit pointer, not the default int",
        "        # ... the same for cnn_predict, cnn_free and cnn_last_error",
        "",
        "        self.model = self.lib.cnn_load(str(weights_path).encode())",
        "        if not self.model:",
        "            raise RuntimeError(self.lib.cnn_last_error().decode())"],
      v: () => `<h3 style="margin-top:0">Before anyone clicks anything</h3><p>This happens once, when you start the server with <code>python -m uvicorn server:app</code>. Importing <code>server.py</code> runs its top-level code, which builds one <code>DigitModel</code>.</p>
        <div class="flow"><span class="fb">uvicorn</span><span class="ar">imports →</span><span class="fb">server.py</span><span class="ar">→</span><span class="fb">DigitModel()</span><span class="ar">→</span><span class="fb">ctypes.CDLL</span><span class="ar">→</span><span class="fb p">cnn_load</span></div>
        <p style="margin-top:12px"><code>ctypes.CDLL</code> asks the operating system to load the compiled model, with the whole library linked inside it, into the Python process: <code>cnn_api.dll</code> on Windows, <code>libcnn_api.so</code> on Linux, where the deployed server runs. From then on the C++ functions are just addresses in the same memory as Python. The <code>argtypes</code> and <code>restype</code> lines tell ctypes how to convert values at the border, because the DLL itself doesn’t say.</p>` },
    { n: "cnn_load", where: "server · C++, once", file: "app/cnn_api.cpp", hl: [2, 3, 4, 5],
      code: [
        "CNN_API void* cnn_load(const char* path) {",
        "    try {",
        "        Autograd::set_grad_enabled(false);       // this DLL only predicts: never build a graph",
        "        auto model = std::make_unique<Cnn>();    // layers made with random weights...",
        "        model->load(path);                       // ...then overwritten from cnn.bin",
        "        return model.release();                  // Python keeps this pointer for every request",
        "    } catch (const std::exception& e) {",
        "        last_error = e.what();                   // an exception must never reach Python",
        "        return nullptr;",
        "    }",
        "}"],
      v: () => `<h3 style="margin-top:0">The model is built once and kept</h3><p><code>Cnn</code> is the same class training used (<code>examples/mnist_cnn_model.h</code>). <code>load()</code> checks the file and fills its 8 parameter tensors with the ${commas(CNN_PARAMS.reduce((a, p) => a + count(p[2]), 0))} trained weights from <code>cnn.bin</code> (<a href="#app">the file format</a>).</p>
        <p><code>release()</code> gives up ownership, so the model is not deleted when the function returns. It stays on the C++ heap for as long as the server runs, and Python keeps only its address, a plain integer, in <code>self.model</code>.</p>` },
    { n: "Click", where: "browser", file: "web/src/showcase.js", hl: [0, 1, 5, 8, 14, 15],
      code: [
        "classifyButton.addEventListener('click', async () => {",
        "    if(!hasInput()) return;               // nothing drawn yet: do nothing",
        "",
        "    clearError();",
        "    clearResults();",
        "    isClassifying = true;                 // drawing and switching tabs are ignored until done",
        "    fileInput.disabled = true;",
        "    clearButton.disabled = true;",
        "    classifyButton.disabled = true;       // no double clicks while waiting",
        "    classifyButton.textContent = 'Classifying...';",
        "    status.textContent = 'Waiting for model response...';",
        "",
        "    try {",
        "        // a drawing is sent exactly like an uploaded file: as a PNG image",
        "        const image = mode === 'draw' ? await canvasToPng() : selectedFile;",
        "        const rankedPredictions = await classifyImage(image);",
        "        renderResults(rankedPredictions);",
        "        ..."],
      v: () => `<h3 style="margin-top:0">The click handler</h3><p>The handler is an <code>async</code> function. Each <code>await</code> pauses it until the result is ready, without freezing the page: the browser keeps drawing the “Classifying…” text and responding to the mouse in the meantime.</p>
        <p>Locking the buttons first matters. The request takes a few milliseconds locally but could take seconds over a real network, and a second click would send a second request.</p>` },
    { n: "Canvas to PNG", where: "browser", file: "web/src/showcase.js", hl: [1],
      code: [
        "function canvasToPng() {",
        "    return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));",
        "}",
        "",
        "// set up once when the page loads: what the strokes look like",
        "ctx.lineWidth = 18;        // about as thick as MNIST's pen strokes once shrunk to 28x28",
        "ctx.lineCap = 'round';",
        "ctx.strokeStyle = '#000';  // black ink on the white background clearCanvas() painted"],
      v: () => `<h3 style="margin-top:0">The drawing becomes a file</h3><p>The canvas holds 280 × 280 pixels of 4 bytes each (red, green, blue, alpha): ${commas(280 * 280 * 4)} bytes. <code>toBlob</code> compresses them into a PNG, which shrinks all that white to almost nothing. It hands back the result through a callback, and the Promise around it is what lets the click handler <code>await</code> it.</p>` +
        (live ? `<p>Your PNG: <b>${commas(live.blob.size)} bytes</b>, ${Math.round(280 * 280 * 4 / live.blob.size)} times smaller than the raw pixels.</p><img src="${live.url}" alt="Your drawing as it was sent" style="width:140px;border:1px solid var(--rule);border-radius:6px">` : NEED) },
    { n: "Send it", where: "browser", file: "web/src/api.js", hl: [4, 5, 7],
      code: [
        "export async function classifyImage(file) {",
        "    if (USE_MOCK) return mockPredict();",
        "",
        "    // the field name must match the parameter name in server.py: predict(file: UploadFile)",
        "    const body = new FormData();",
        "    body.append('file', file);",
        "",
        "    const response = await fetch(API_URL, { method: 'POST', body });",
        "    ..."],
      v: () => `<h3 style="margin-top:0">An HTTP request</h3><p><code>fetch</code> turns the FormData into a multipart body: parts separated by a random boundary string the browser picks, each with its own small header. This is what goes over the wire:</p>
        <div class="sig">POST /predict HTTP/1.1
Host: ${esc(host)}
Origin: ${esc(location.origin)}
Content-Type: multipart/form-data; boundary=----RandomBoundary

------RandomBoundary
Content-Disposition: form-data; name="file"; filename="blob"
Content-Type: image/png

‰PNG… ${live ? `(your ${commas(live.blob.size)} bytes)` : "(the PNG’s bytes)"}
------RandomBoundary--</div>
        <p style="margin-top:12px">` + (sameOrigin
          ? `Here the page and the API come from the same address, <code>${esc(host)}</code>, because FastAPI serves both, so the browser has no CORS rules to apply. During development they don’t: Vite serves the page on port 5173 and uvicorn the API on 8000. A different port is a different origin, so then the browser only lets this code read the answer if the server replies with <code>Access-Control-Allow-Origin</code>, which CORSMiddleware adds.`
          : `This page comes from <code>${esc(location.host)}</code> and the server is <code>${esc(host)}</code>. A different port is a different origin, so the browser applies CORS. A POST of form data counts as a “simple” request, so the browser sends it right away with an <code>Origin</code> header. It will only let this code read the answer if the server replies with <code>Access-Control-Allow-Origin</code>.`) + `</p>` },
    { n: "FastAPI", where: "server · Python", file: "app/server.py", mark: PY, hl: [1, 3, 4, 6],
      code: [
        "app = FastAPI(title=\"CNN Model\")",
        "app.add_middleware(CORSMiddleware, allow_origins=[\"*\"], allow_methods=[\"*\"], allow_headers=[\"*\"])",
        "",
        "@app.post(\"/predict\")",
        "async def predict(file: UploadFile):",
        "    try:",
        "        pixels = image_to_pixels(await file.read())",
        "    except ValueError as error:",
        "        raise HTTPException(status_code=400, detail=str(error))",
        "    ..."],
      v: () => `<h3 style="margin-top:0">Before predict() runs</h3><table class="files">
        <tr><td>1</td><td><b>uvicorn</b> reads the request off the network socket and hands it to the app.</td></tr>
        <tr><td>2</td><td><b>CORSMiddleware</b> sees the <code>Origin</code> header and will add <code>Access-Control-Allow-Origin: *</code> to the answer.</td></tr>
        <tr><td>3</td><td><b>FastAPI</b> matches <code>POST</code> + <code>/predict</code> to the <code>predict</code> function.</td></tr>
        <tr><td>4</td><td>It parses the multipart body and makes the part named <code>file</code> into an <code>UploadFile</code>, because that’s the parameter’s name. With no such part, FastAPI answers 422 itself and <code>predict</code> never runs.</td></tr>
        <tr><td>5</td><td><code>predict</code> runs. <code>await file.read()</code> gives the PNG’s bytes${live ? `, all ${commas(live.blob.size)} of them` : ""}.</td></tr></table>
        <p style="margin-top:12px">It’s <code>async def</code>, so it runs on uvicorn’s single event loop. The model call has no <code>await</code> in it, so two predictions can never overlap. That matters because the library’s grad on/off switch is one global, and C++ code not written for threads shouldn’t be run on several at once.</p>` },
    { n: "Decode", where: "server · Python", file: "app/digit_model.py, image_to_pixels", mark: PY, hl: [2, 3, 7, 8, 9, 11, 12],
      code: [
        "def image_to_pixels(data):",
        "    try:",
        "        image = Image.open(io.BytesIO(data))           # reads the header: format and size",
        "        image.load()                                   # decodes the pixels",
        "    except (UnidentifiedImageError, OSError) as error:",
        "        raise ValueError(\"the upload is not an image\") from error",
        "",
        "    image = image.convert(\"RGBA\")",
        "    white = Image.new(\"RGBA\", image.size, \"white\")",
        "    gray = Image.alpha_composite(white, image).convert(\"L\")",
        "",
        "    if np.asarray(gray).mean() > 127:                  # mostly light: dark ink on paper",
        "        gray = ImageOps.invert(gray)"],
      v: () => `<h3 style="margin-top:0">One brightness per pixel, ink bright</h3><p>Laying the image on white first handles transparent canvases: a transparent pixel still has a color, usually black, so without this a transparent background would turn black. <code>convert("L")</code> keeps one brightness per pixel: 0.299·R + 0.587·G + 0.114·B. MNIST digits are bright ink on a black background, so a mostly light image is flipped.</p>` +
        (live ? `<p>Your drawing’s average brightness was <b>${live.pre.mean.toFixed(1)}</b> out of 255, so it ${live.pre.inverted ? "<b>was inverted</b>" : "was <b>not</b> inverted"}:</p><div class="stages"><div><p class="mt">gray${live.pre.inverted ? ", inverted" : ""} <span class="sh">[280 × 280]</span></p><div id="rqGray"></div></div></div>` : NEED),
      after: () => { if (live) showCanvas("rqGray", grayCanvas(live.pre.W, live.pre.H, live.pre.gray), 140); } },
    { n: "Crop, fit, center", where: "server · Python", file: "app/digit_model.py, image_to_pixels", mark: PY, hl: [0, 3, 5, 8, 9, 12, 13, 15],
      code: [
        "    box = gray.point(lambda p: 255 if p > 50 else 0).getbbox()",
        "    if box is None:",
        "        raise ValueError(\"no digit found in the image\")",
        "    digit = gray.crop(box)",
        "",
        "    digit = ImageOps.contain(digit, (20, 20), Image.LANCZOS)",
        "    digit = np.asarray(digit, dtype=np.float32) / 255.0",
        "",
        "    rows, cols = np.indices(digit.shape)",
        "    center_row = (rows * digit).sum() / digit.sum()",
        "    center_col = (cols * digit).sum() / digit.sum()",
        "    height, width = digit.shape",
        "    top = min(max(round(14 - center_row), 0), 28 - height)",
        "    left = min(max(round(14 - center_col), 0), 28 - width)",
        "",
        "    pixels = np.zeros((28, 28), dtype=np.float32)",
        "    pixels[top:top + height, left:left + width] = digit",
        "    return pixels.reshape(784)"],
      v: () => {
        let h = `<h3 style="margin-top:0">Make it look like MNIST</h3><p>MNIST digits were fitted into a 20×20 box and placed in 28×28 so their center of mass is in the middle. Doing the same here means it doesn’t matter where on the canvas, or how big, you drew.</p>`;
        if (!live) return h + NEED;
        const p = live.pre;
        if (!p.box) return h + `<p>No pixel in your drawing is brighter than 50, so <code>getbbox()</code> returns None and the server answers 400: “no digit found in the image”.</p>`;
        return h + `<table class="files"><tr><td>ink box</td><td class="mono">x ${p.box[0]}–${p.box[2]}, y ${p.box[1]}–${p.box[3]}: ${p.cw} × ${p.ch} pixels</td></tr>
          <tr><td>fitted</td><td class="mono">${p.fw} × ${p.fh}, the longer side is 20</td></tr>
          <tr><td>center of mass</td><td class="mono">row ${p.comR.toFixed(2)}, column ${p.comC.toFixed(2)}</td></tr>
          <tr><td>placed at</td><td class="mono">top = round(14 − ${p.comR.toFixed(2)}) = ${p.top}, left = round(14 − ${p.comC.toFixed(2)}) = ${p.left}</td></tr></table>
          <div class="stages" style="margin-top:12px"><div><p class="mt">cropped <span class="sh">[${p.cw} × ${p.ch}]</span></p><div id="rqCrop"></div></div><div><p class="mt">fitted <span class="sh">[${p.fw} × ${p.fh}]</span></p><div id="rqFit"></div></div><div><p class="mt o">what the model sees <span class="sh">[28 × 28]</span></p><div id="rqPx"></div></div></div>
          <p class="muted" style="margin-top:8px">Computed in your browser with the same steps. The server resizes with Pillow’s Lanczos filter, so its pixels differ slightly from these.</p>`;
      },
      after: () => {
        if (!live || !live.pre.box) return;
        const p = live.pre, scale = 120 / Math.max(p.cw, p.ch);
        showCanvas("rqCrop", grayCanvas(p.cw, p.ch, p.crop), Math.round(p.cw * scale));
        showCanvas("rqFit", grayCanvas(p.fw, p.fh, p.fit, true), p.fw * 6);
        showCanvas("rqPx", grayCanvas(28, 28, p.px, true), 168);
      } },
    { n: "Into C++", where: "server · Python", file: "app/digit_model.py, DigitModel.predict", mark: PY, hl: [2, 3, 5, 6],
      code: [
        "    def predict(self, pixels):",
        "        # The C function reads 784 floats in a row",
        "        pixels = np.ascontiguousarray(pixels, dtype=np.float32).reshape(784)",
        "        logits = np.zeros(10, dtype=np.float32)",
        "",
        "        status = self.lib.cnn_predict(self.model, pixels.ctypes.data_as(FLOAT_PTR),",
        "                                        logits.ctypes.data_as(FLOAT_PTR))"],
      v: () => `<h3 style="margin-top:0">Crossing from Python to C++</h3><p>ctypes converts each argument to what <code>argtypes</code> declared and calls the function at its address in the DLL. Nothing is copied across: the DLL runs inside the Python process, so C++ reads numpy’s memory directly through the pointers.</p>
        <div style="overflow-x:auto"><table class="files"><tr><th>argument</th><th>from Python</th><th>C++ gets</th><th>register: Windows / Linux</th></tr>
        <tr><td>model</td><td class="mono">self.model</td><td>const void*: where the Cnn lives</td><td class="mono">RCX / RDI</td></tr>
        <tr><td>pixels</td><td class="mono">pixels.ctypes.data_as(…)</td><td>const float*: numpy’s 784 × 4 = 3,136-byte buffer</td><td class="mono">RDX / RSI</td></tr>
        <tr><td>logits</td><td class="mono">logits.ctypes.data_as(…)</td><td>float*: 40 bytes of zeros for C++ to fill</td><td class="mono">R8 / RDX</td></tr>
        <tr><td>return</td><td class="mono">status</td><td>int: 0 for success, −1 for an error</td><td class="mono">EAX / EAX</td></tr></table></div>
        <p style="margin-top:12px">Which registers carry the arguments is the platform’s calling convention: Windows x64 uses RCX, RDX, R8, R9, and Linux (where the deployed server runs) uses RDI, RSI, RDX, RCX, R8, R9. ctypes knows the convention of the machine it’s on. <code>ascontiguousarray</code> makes sure the 784 floats sit in one unbroken block, because C++ walks them with a pointer.</p>` },
    { n: "cnn_predict", where: "server · C++", file: "app/cnn_api.cpp", hl: [5, 7, 8, 9, 11, 12],
      code: [
        "CNN_API int cnn_predict(const void* model, const float* pixels, float* logits) {",
        "    try {",
        "        if (model == nullptr || pixels == nullptr || logits == nullptr) {",
        "            throw std::invalid_argument(\"cnn_predict: got a null pointer\");",
        "        }",
        "        const Cnn& cnn = *static_cast<const Cnn*>(model);    // the pointer cnn_load returned",
        "",
        "        Tensor image = Tensor::full({1, 784}, 0.0, Dtype::FLOAT32);   // a batch of one image",
        "        std::memcpy(image.get_data()->get_ptr(), pixels, 784 * sizeof(float));",
        "        normalize(image);                                    // (p - 0.1307) / 0.3081, in place",
        "",
        "        Tensor out = cnn(image);                             // Module::operator() -> forward",
        "        std::memcpy(logits, out.get_data()->get_ptr(), 10 * sizeof(float));",
        "        return 0;",
        "    } catch (const std::exception& e) {",
        "        last_error = e.what();",
        "        return -1;",
        "    }",
        "}"],
      v: () => {
        const ink = live && live.pre.px ? live.pre.px.reduce((a, v) => a + (v > 0.2 ? 1 : 0), 0) : null;
        return `<h3 style="margin-top:0">Back to Tensors</h3><p><code>Tensor::full</code> allocates a Storage of 3,136 bytes, and <code>memcpy</code> copies numpy’s floats into it. Training only ever saw normalized pixels, so <code>normalize</code> applies the same shift here, writing straight into the Storage:</p>
        <div style="overflow-x:auto"><table class="files"><tr><th>pixel</th><th>after normalize</th></tr><tr><td>0 (background)</td><td class="mono">${norm(0).toFixed(4)}</td></tr><tr><td>0.5</td><td class="mono">${norm(0.5).toFixed(4)}</td></tr><tr><td>1 (full ink)</td><td class="mono">${norm(1).toFixed(4)}</td></tr></table></div>` +
        (ink !== null ? `<p style="margin-top:12px">In the 28×28 version of your drawing, ${ink} of the 784 pixels are clearly ink. The other ${784 - ink} are close to ${norm(0).toFixed(4)}.</p>` : "") +
        `<p style="margin-top:12px">The <code>try</code>/<code>catch</code> wraps everything: a C++ exception can’t cross into Python, so any error becomes a return value of −1 plus a message for <code>cnn_last_error()</code>.</p>`;
      } },
    { n: "Cnn::forward", where: "server · C++", file: "examples/mnist_cnn_model.h", hl: [4, 5, 6, 7, 8],
      code: [
        "Tensor forward(const Tensor& images) const override {",
        "    Function F(\"cnn\", {}, nullptr);",
        "    int64_t n = images.get_shape()[0];               // 1",
        "    Tensor x = F.reshape(images, {n, 1, 28, 28});    // same bytes, image shape",
        "    x = F.relu(conv1(x));                            // (1, 8, 14, 14)",
        "    x = F.relu(conv2(x));                            // (1, 16, 7, 7)",
        "    x = F.relu(fc1(F.reshape(x, {n, -1})));          // (1, 784) -> (1, 128)",
        "    return fc2(x);                                   // (1, 10)",
        "}"],
      v: () => `<h3 style="margin-top:0">The forward pass</h3><div style="overflow-x:auto"><table class="files"><tr><th>op</th><th>output shape</th><th>multiply-adds</th></tr>
        <tr><td>reshape</td><td class="mono">(1, 1, 28, 28)</td><td class="num">0, no copy</td></tr>
        <tr><td>conv1, relu</td><td class="mono">(1, 8, 14, 14)</td><td class="num">15,680</td></tr>
        <tr><td>conv2, relu</td><td class="mono">(1, 16, 7, 7)</td><td class="num">57,232</td></tr>
        <tr><td>reshape</td><td class="mono">(1, 784)</td><td class="num">0, no copy</td></tr>
        <tr><td>fc1, relu</td><td class="mono">(1, 128)</td><td class="num">100,480</td></tr>
        <tr><td>fc2</td><td class="mono">(1, 10)</td><td class="num">1,290</td></tr>
        <tr><td><b>total</b></td><td></td><td class="num"><b>174,682</b></td></tr></table></div>
        <p style="margin-top:12px">The counts include the small <code>ones @ bias</code> matmuls. Every op still calls <code>record()</code>, but grad mode has been off since <code>cnn_load</code>, so <code>record()</code> returns at once. No graph is built, and each intermediate Tensor’s Storage is freed as soon as <code>x</code> is reassigned and nothing points at it any more.</p>` },
    { n: "Inside a conv", where: "server · C++", file: "src/conv2d.cpp, Conv2d::forward", hl: [1, 2, 3, 5, 6, 7],
      code: [
        "Function F(\"conv2d\", {}, nullptr);",
        "Tensor cols = F.im2col(x, kernel, stride, padding);                  // every 3x3 window -> a row",
        "Tensor w = F.transpose(F.reshape(weight, {out_channels, -1}), 0, 1); // every kernel -> a column",
        "Tensor out = F.matmul(cols, w);                                      // all windows x all kernels",
        "Tensor ones = Tensor::full({out.get_shape()[0], 1}, 1.0, Dtype::FLOAT32);",
        "out = F.add(out, F.matmul(ones, F.reshape(bias, {1, out_channels})));",
        "out = F.transpose(F.reshape(out, {n, h_out * w_out, out_channels}), 1, 2);",
        "return F.reshape(out, {n, out_channels, h_out, w_out});"],
      v: () => `<h3 style="margin-top:0">Both convolutions are one matmul each</h3><div style="overflow-x:auto"><table class="files"><tr><th></th><th>conv1</th><th>conv2</th></tr>
        <tr><td>input</td><td class="mono">(1, 1, 28, 28)</td><td class="mono">(1, 8, 14, 14)</td></tr>
        <tr><td>H_out = (H + 2 − 3) / 2 + 1</td><td class="mono">14</td><td class="mono">7</td></tr>
        <tr><td>cols = im2col(x)</td><td class="mono">(196, 9)</td><td class="mono">(49, 72)</td></tr>
        <tr><td>w, one kernel per column</td><td class="mono">(9, 8)</td><td class="mono">(72, 16)</td></tr>
        <tr><td>cols @ w, + bias</td><td class="mono">(196, 8)</td><td class="mono">(49, 16)</td></tr>
        <tr><td>back to image shape</td><td class="mono">(1, 8, 14, 14)</td><td class="mono">(1, 16, 7, 7)</td></tr></table></div>
        <p style="margin-top:12px">196 rows because a 3×3 window with stride 2 fits in 14 × 14 positions, and 9 columns because each window holds 3 × 3 values of 1 channel. <a href="#conv">Step through im2col with small numbers</a>.</p>` },
    { n: "Softmax", where: "server · Python", file: "app/digit_model.py, DigitModel.predict", mark: PY, hl: [0, 4, 5],
      code: [
        "        if status != 0:",
        "            raise RuntimeError(self.lib.cnn_last_error().decode())",
        "",
        "        # softmax",
        "        exp = np.exp(logits - logits.max())",
        "        return exp / exp.sum()"],
      v: () => `<h3 style="margin-top:0">Scores into probabilities</h3><p>cnn_predict’s last <code>memcpy</code> wrote the 10 logits straight into numpy’s <code>logits</code> array, so Python sees them with no conversion. A logit can be any number. Softmax makes them positive and adding up to 1: <code>exp(z − max) / Σ exp(z − max)</code>. Subtracting the largest logit first keeps <code>exp</code> from overflowing and doesn’t change the result.</p>` +
        (ok() ? `<p>Your three most likely digits:</p>${bars(live.ranked.slice(0, 3))}` : live && live.status ? `<p>Your request stopped before this step, with status ${live.status}.</p>` : NEED) },
    { n: "Response", where: "server · Python", file: "app/server.py", mark: PY, hl: [1, 2, 3],
      code: [
        "    probabilities = model.predict(pixels)",
        "    return {",
        "        \"prediction\": int(probabilities.argmax()),",
        "        \"probabilities\": [round(float(p),4) for p in probabilities]",
        "    }"],
      v: () => `<h3 style="margin-top:0">JSON back to the browser</h3><p>numpy’s own number types aren’t JSON, so <code>int()</code> and <code>float()</code> turn them into plain Python numbers. <code>round(…, 4)</code> keeps the response short. FastAPI turns the dict into JSON, and CORSMiddleware adds the header that lets the page read it:</p>
        <div class="sig">HTTP/1.1 200 OK
content-type: application/json
access-control-allow-origin: *

${ok() ? esc(JSON.stringify(live.json)) : `{"prediction": 7, "probabilities": [10 numbers]}`}</div>` + (ok() ? `<p style="margin-top:12px">From sending the request to receiving this answer took <b>${live.ms.toFixed(0)} ms</b>, network included.</p>` : "") },
    { n: "Read the answer", where: "browser", file: "web/src/api.js", hl: [1, 7, 8, 12, 13],
      code: [
        "    const response = await fetch(API_URL, { method: 'POST', body });",
        "    if (!response.ok) {",
        "        // for a bad image the server explains why, e.g. {\"detail\": \"no digit found in the image\"}",
        "        const problem = await response.json().catch(() => ({}));",
        "        ...",
        "        throw new Error(message);",
        "    }",
        "    const { probabilities } = await response.json();",
        "    return toRanked(probabilities);",
        "}",
        "",
        "function toRanked(probs) {",
        "    return probs.map((p, i) => ({ label: CLASS_NAMES[i], prob: p }))",
        "                .sort((a, b) => b.prob - a.prob);",
        "}"],
      v: () => `<h3 style="margin-top:0">From JSON to a ranked list</h3><p><code>fetch</code> resolves as soon as the response headers arrive; <code>response.json()</code> waits for the body and parses it. The probabilities arrive in digit order, 0 to 9. <code>toRanked</code> pairs each one with its label and sorts from most to least likely:</p>` +
        (ok() ? `<div class="sig">[\n${live.ranked.slice(0, 4).map(r => `  { label: '${esc(r.label)}', prob: ${r.prob} },`).join("\n")}\n  … 6 more\n]</div>` : NEED) },
    { n: "Draw the bars", where: "browser", file: "web/src/showcase.js", hl: [0, 5, 12, 17],
      code: [
        "        renderResults(rankedPredictions);",
        "        status.textContent = 'Classification complete.';",
        "    } catch(problem) {",
        "        const message = problem instanceof Error ? problem.message : 'An unexpected error occured.';",
        "        showError(message);                  // a 400's detail, or 'Failed to fetch'",
        "    } finally {",
        "        isClassifying = false;               // runs whether it worked or not",
        "        clearButton.disabled = false;",
        "        classifyButton.disabled = !hasInput();",
        "        classifyButton.textContent = 'Classify image';",
        "    }",
        "",
        "function renderResults(predictions) {",
        "    predictions.forEach((prediction, index) => {",
        "        // one <li> per digit: the label, the probability, and a bar",
        "        ...",
        "        const safeProbability = Math.min(1.0, Math.max(0.0, prediction.prob));",
        "        bar.style.width = `${safeProbability * 100}%`;",
        "        results.append(item);",
        "    });",
        "}"],
      v: () => `<h3 style="margin-top:0">The answer on screen</h3><p><code>renderResults</code> builds one list item per digit; the first gets the “Top prediction” tag, and each bar’s width is its probability as a percentage. <code>finally</code> runs whether the request worked or failed, so the buttons always come back.</p>` +
        (ok() ? `${bars(live.ranked.slice(0, 3))}<p class="muted">and 7 more, each close to 0.</p>` : NEED) }];

  let k = 0;
  function render() {
    const st = STEPS[k];
    $("rqRail").innerHTML = STEPS.map((s, i) => `<button data-i="${i}" class="${i === k ? "on" : ""}">${i + 1} ${s.n}</button>`).join("");
    $("rqRail").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { k = +b.dataset.i; render(); }));
    $("rqFile").innerHTML = `<span class="pill">${st.where}</span> <span class="mono">${esc(st.file)}</span>`;
    $("rqCode").innerHTML = codeBlock(st.code, st.hl, st.mark);
    $("rqVis").innerHTML = st.v();
    if (st.after) st.after();
  }
  $("rqNext").addEventListener("click", () => { k = Math.min(STEPS.length - 1, k + 1); render(); });
  $("rqPrev").addEventListener("click", () => { k = Math.max(0, k - 1); render(); });
  render();
})();

show();
