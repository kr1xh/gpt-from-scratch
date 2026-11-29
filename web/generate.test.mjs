// node web/generate.test.mjs <export dir>: generation runs past the context window and is
// reproducible with a seeded random source. Prints "ok" or throws.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { generate, loadModel, sampleToken } from "./model.js";

const dir = process.argv[2];
const meta = JSON.parse(readFileSync(join(dir, "model.json"), "utf8"));
const bin = readFileSync(join(dir, "model.bin"));
const model = loadModel(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const seeded = (seed) => () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const n = 3 * meta.config.block_size; // three windows' worth: the cache is rebuilt several times
const streamed = [];
const a = await generate(model, [0, 1], n, { temperature: 1, random: seeded(7), onToken: (t) => streamed.push(t) });
const b = await generate(model, [0, 1], n, { temperature: 1, random: seeded(7) });
if (streamed.length !== n) throw new Error(`streamed ${streamed.length} of ${n} tokens`);
if (a.join() !== b.join()) throw new Error("the same seed gave different text");
if (a.length !== 2 + n || a.slice(2).join() !== streamed.join()) throw new Error("generate must return the prompt and every token");
if (sampleToken(new Float32Array([0.1, 3, -2]), 0) !== 1) throw new Error("temperature 0 must pick the largest logit");
if (sampleToken(new Float32Array([5, 3, -2]), 1, 1, () => 0.99) !== 0) throw new Error("top-k 1 must keep only the best");
process.stdout.write("ok");
