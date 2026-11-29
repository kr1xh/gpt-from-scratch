import { generate, loadModel } from "./model.js";

const $ = (id) => document.getElementById(id);
const status = $("status"), out = $("out"), go = $("go"), stop = $("stop");
let model, chars, index, stopped = false;

for (const id of ["temperature", "topk", "length"]) {
  const show = () => ($(`${id}-value`).textContent = id === "topk" && $(id).value === "0" ? "all" : $(id).value);
  $(id).addEventListener("input", show);
  show();
}

async function load() {
  const [meta, bin] = await Promise.all([
    fetch("weights/model.json").then((r) => r.json()),
    fetch("weights/model.bin").then((r) => r.arrayBuffer()),
  ]);
  model = loadModel(meta, bin);
  chars = meta.tokenizer.chars;
  index = new Map(chars.map((c, i) => [c, i]));
  const c = meta.config;
  status.textContent = `${c.n_layer} layers, width ${c.d_model}, ${(bin.byteLength / 1024).toFixed(0)} KB of weights. Ready.`;
  go.disabled = false;
}

go.addEventListener("click", async () => {
  const text = [...$("prompt").value].filter((ch) => index.has(ch)).join("") || "\n";
  out.innerHTML = "";
  const shown = document.createElement("span");
  shown.className = "prompt";
  shown.textContent = text;
  out.append(shown);
  const generated = document.createTextNode("");
  out.append(generated);
  go.disabled = true;
  stop.disabled = false;
  stopped = false;
  const start = performance.now();
  let count = 0;
  try {
    await generate(model, [...text].map((ch) => index.get(ch)), Number($("length").value), {
      temperature: Number($("temperature").value),
      topK: Number($("topk").value),
      onToken: async (id) => {
        if (stopped) throw new Error("stopped");
        generated.textContent += chars[id];
        count++;
        if (count % 8 === 0) {
          status.textContent = `${count} characters, ${(count / ((performance.now() - start) / 1000)).toFixed(0)} per second`;
          await new Promise((resolve) => setTimeout(resolve)); // let the page repaint
        }
      },
    });
  } catch (e) {
    if (e.message !== "stopped") throw e;
  }
  status.textContent = `${count} characters, ${(count / ((performance.now() - start) / 1000)).toFixed(0)} per second`;
  go.disabled = false;
  stop.disabled = true;
});

stop.addEventListener("click", () => (stopped = true));

load().catch((e) => (status.textContent = `Couldn't load the model: ${e.message}`));
