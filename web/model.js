// The GPT of src/scratchgpt/nn.py in plain JavaScript, for inference only: GPT-2 or the modern
// block (RMSNorm, SwiGLU, rotary embeddings, grouped-query attention), with a KV cache.
// Weights come from scratchgpt.export: int8 matrices with a float32 scale per output channel.

export function loadModel(meta, buffer) {
  const W = {};
  for (const [name, t] of Object.entries(meta.tensors)) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    if (t.dtype === "int8") {
      const codes = new Int8Array(buffer, t.offset, n);
      const scale = new Float32Array(buffer, t.scale_offset, t.scale_count);
      const cols = t.shape[1];
      const w = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const r = Math.floor(i / cols), c = i % cols;
        w[i] = codes[i] * scale[t.scale_axis === 1 ? c : r];
      }
      W[name] = w;
    } else {
      W[name] = new Float32Array(buffer, t.offset, n).slice();
    }
  }
  return new GPT(meta.config, W);
}

export class Cache {
  constructor() {
    this.layers = []; // per layer: { k: [per kv head: array of vectors], v: same }
    this.length = 0;
  }
}

function linear(x, w, b, nIn, nOut) {
  const y = new Float32Array(nOut);
  for (let j = 0; j < nOut; j++) y[j] = b ? b[j] : 0;
  for (let i = 0; i < nIn; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const row = i * nOut;
    for (let j = 0; j < nOut; j++) y[j] += xi * w[row + j];
  }
  return y;
}

function layerNorm(x, w, b, eps) {
  const d = x.length;
  let mean = 0;
  for (let i = 0; i < d; i++) mean += x[i];
  mean /= d;
  let v = 0;
  for (let i = 0; i < d; i++) v += (x[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(v / d + eps);
  const y = new Float32Array(d);
  for (let i = 0; i < d; i++) y[i] = (x[i] - mean) * inv * w[i] + b[i];
  return y;
}

function rmsNorm(x, w, eps) {
  const d = x.length;
  let ms = 0;
  for (let i = 0; i < d; i++) ms += x[i] * x[i];
  const inv = 1 / Math.sqrt(ms / d + eps);
  const y = new Float32Array(d);
  for (let i = 0; i < d; i++) y[i] = x[i] * inv * w[i];
  return y;
}

function gelu(x) {
  const k = Math.sqrt(2 / Math.PI);
  return 0.5 * x * (1 + Math.tanh(k * (x + 0.044715 * x * x * x)));
}

function silu(x) {
  return x / (1 + Math.exp(-x));
}

// rotate the pairs (x[i], x[i + D/2]) of one head's vector by position * 10000^(-2i/D), in place
function rope(x, offset, pos, D) {
  const half = D / 2;
  for (let i = 0; i < half; i++) {
    const angle = pos * Math.pow(10000, -(2 * i) / D);
    const c = Math.cos(angle), s = Math.sin(angle);
    const a = x[offset + i], b = x[offset + half + i];
    x[offset + i] = a * c - b * s;
    x[offset + half + i] = a * s + b * c;
  }
}

export class GPT {
  constructor(config, weights) {
    this.config = config;
    this.W = weights;
    const d = config.d_model;
    this.hidden = config.mlp_hidden || (config.mlp === "swiglu" ? Math.floor((8 * d) / 3) : 4 * d);
    this.kvHeads = config.n_kv_head || config.n_head;
  }

  norm(x, prefix) {
    const eps = 1e-5;
    return this.config.norm === "rms"
      ? rmsNorm(x, this.W[`${prefix}.weight`], eps)
      : layerNorm(x, this.W[`${prefix}.weight`], this.W[`${prefix}.bias`], eps);
  }

  lin(x, prefix, nIn, nOut) {
    return linear(x, this.W[`${prefix}.weight`], this.W[`${prefix}.bias`], nIn, nOut);
  }

  attention(x, l, pos, cache) {
    const { d_model: C, n_head: H } = this.config;
    const KV = this.kvHeads, hs = C / H;
    const qkv = this.lin(x, `blocks.${l}.attn.qkv`, C, C + 2 * KV * hs);
    if (this.config.pos === "rope") {
      for (let h = 0; h < H + KV; h++) rope(qkv, h * hs, pos, hs); // the queries and the keys
    }
    if (!cache.layers[l]) cache.layers[l] = { k: Array.from({ length: KV }, () => []), v: Array.from({ length: KV }, () => []) };
    const layer = cache.layers[l];
    for (let g = 0; g < KV; g++) {
      layer.k[g].push(qkv.slice((H + g) * hs, (H + g + 1) * hs));
      layer.v[g].push(qkv.slice((H + KV + g) * hs, (H + KV + g + 1) * hs));
    }
    const out = new Float32Array(C);
    const scale = 1 / Math.sqrt(hs);
    for (let h = 0; h < H; h++) {
      const g = Math.floor(h / (H / KV)); // query head h reads key/value head g
      const keys = layer.k[g], values = layer.v[g], T = keys.length;
      const scores = new Float64Array(T);
      let max = -Infinity;
      for (let t = 0; t < T; t++) {
        let s = 0;
        for (let i = 0; i < hs; i++) s += qkv[h * hs + i] * keys[t][i];
        scores[t] = s * scale;
        if (scores[t] > max) max = scores[t];
      }
      let total = 0;
      for (let t = 0; t < T; t++) total += (scores[t] = Math.exp(scores[t] - max));
      for (let t = 0; t < T; t++) {
        const w = scores[t] / total;
        for (let i = 0; i < hs; i++) out[h * hs + i] += w * values[t][i];
      }
    }
    return this.lin(out, `blocks.${l}.attn.proj`, C, C);
  }

  mlp(x, l) {
    const C = this.config.d_model, h = this.hidden, p = `blocks.${l}.mlp`;
    if (this.config.mlp === "swiglu") {
      const gate = this.lin(x, `${p}.gate`, C, h), up = this.lin(x, `${p}.up`, C, h);
      for (let i = 0; i < h; i++) gate[i] = silu(gate[i]) * up[i];
      return this.lin(gate, `${p}.down`, h, C);
    }
    const a = this.lin(x, `${p}.layers.0`, C, h);
    for (let i = 0; i < h; i++) a[i] = gelu(a[i]);
    return this.lin(a, `${p}.layers.1`, h, C);
  }

  // Feed one token at the cache's next position; returns its logits over the vocabulary.
  step(token, cache) {
    const { d_model: C, vocab_size: V, block_size } = this.config;
    const pos = cache.length;
    if (pos >= block_size) throw new Error(`position ${pos} is past block_size=${block_size}`);
    let x = this.W["wte.weight"].slice(token * C, (token + 1) * C);
    if (this.config.pos !== "rope") {
      const wpe = this.W["wpe.weight"];
      for (let i = 0; i < C; i++) x[i] += wpe[pos * C + i];
    }
    for (let l = 0; l < this.config.n_layer; l++) {
      const a = this.attention(this.norm(x, `blocks.${l}.ln1`), l, pos, cache);
      for (let i = 0; i < C; i++) x[i] += a[i];
      const m = this.mlp(this.norm(x, `blocks.${l}.ln2`), l);
      for (let i = 0; i < C; i++) x[i] += m[i];
    }
    cache.length = pos + 1;
    const y = this.norm(x, "ln_f"), wte = this.W["wte.weight"];
    const logits = new Float32Array(V);
    for (let v = 0; v < V; v++) {
      let s = 0;
      for (let i = 0; i < C; i++) s += y[i] * wte[v * C + i];
      logits[v] = s;
    }
    return logits;
  }

  // The logits after each token of `tokens`, fed one at a time into `cache`.
  forward(tokens, cache = new Cache()) {
    return tokens.map((t) => this.step(t, cache));
  }
}

// Sample the next token from logits at a temperature, keeping only the top_k most likely.
export function sampleToken(logits, temperature, topK, random = Math.random) {
  const order = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  const keep = order.slice(0, Math.max(1, Math.min(topK || logits.length, logits.length)));
  if (temperature <= 0) return keep[0];
  const max = logits[keep[0]];
  const weights = keep.map((i) => Math.exp((logits[i] - max) / temperature));
  let r = random() * weights.reduce((a, b) => a + b, 0);
  for (let j = 0; j < keep.length; j++) {
    r -= weights[j];
    if (r <= 0) return keep[j];
  }
  return keep[keep.length - 1];
}

// Generate n tokens after `prompt`, calling onToken(id) for each one. When the context is full,
// a new cache is built from the last half of it. Rebuilding from block_size - 1 tokens (as
// sample.generate does) would cost a whole pass per token; half a window costs one pass every
// block_size / 2 tokens, at the price of a shorter context just after each slide.
export async function generate(model, prompt, n, { temperature = 0.8, topK = 0, onToken, random } = {}) {
  const block = model.config.block_size;
  const all = [...prompt];
  let seq = prompt.slice(-block);
  let cache = new Cache();
  let logits = model.forward(seq, cache).at(-1);
  for (let i = 0; i < n; i++) {
    const next = sampleToken(logits, temperature, topK, random);
    seq.push(next);
    all.push(next);
    if (onToken) await onToken(next);
    if (cache.length === block) {
      seq = seq.slice(-Math.floor(block / 2));
      cache = new Cache();
      logits = model.forward(seq, cache).at(-1);
    } else {
      logits = model.step(next, cache);
    }
  }
  return all; // the prompt and every generated token
}
