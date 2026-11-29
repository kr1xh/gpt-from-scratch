// node web/parity.mjs <export dir> '<token ids as JSON>' <split>
// Prints the logits after every token, fed in one go ("full") and as the first `split` tokens
// then the rest into the same cache ("cached"). tests/test_web.py compares them with Python.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Cache, loadModel } from "./model.js";

const [dir, tokensJson, split] = process.argv.slice(2);
const meta = JSON.parse(readFileSync(join(dir, "model.json"), "utf8"));
const bin = readFileSync(join(dir, "model.bin"));
const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const model = loadModel(meta, buffer);
const tokens = JSON.parse(tokensJson);
const k = Number(split);

const full = model.forward(tokens);
const cache = new Cache();
const cached = [...model.forward(tokens.slice(0, k), cache), ...model.forward(tokens.slice(k), cache)];
const plain = (rows) => rows.map((r) => Array.from(r));
process.stdout.write(JSON.stringify({ full: plain(full), cached: plain(cached) }));
