// Runs Qwen3-0.6B (public ONNX build) with transformers.js inside a Web Worker, so the page stays responsive.
// Approach from ~/q2f-web: transformers.js 3.7.5, WebGPU when available else the CPU (wasm), a short warm-up run after
// loading, Qwen's chat template. A worker that fails is thrown away and a fresh one starts on the next device.
import * as T from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5";

const MODEL = "onnx-community/Qwen3-0.6B-ONNX";
const REVISION = "79346d370dfae34801d26993fda9ae2372900fd0";
T.env.allowLocalModels = false;

let tok = null, model = null, stopper = null;
const post = (type, data = {}) => self.postMessage({ type, ...data });

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data.device, data.dtype);
    else if (data.type === "generate") await generate(data);
    else if (data.type === "stop") { if (stopper) stopper.interrupt(); }
  } catch (e) {
    post("error", { where: data.type, message: String((e && e.message) || e) });
  }
};

async function load(device, dtype) {
  const progress_callback = p => {
    if (p.status === "progress" && p.total) post("progress", { file: p.file, loaded: p.loaded, total: p.total });
  };
  tok = await T.AutoTokenizer.from_pretrained(MODEL, { revision: REVISION, progress_callback });
  model = await T.AutoModelForCausalLM.from_pretrained(MODEL, { revision: REVISION, dtype, device, progress_callback });
  post("status", { phase: "warming" });
  const warm = tok.apply_chat_template([{ role: "user", content: "Hi" }],
    { add_generation_prompt: true, return_dict: true, enable_thinking: false });
  await model.generate({ ...warm, max_new_tokens: 2, do_sample: false });
  post("ready", { device, dtype });
}

async function generate({ messages, think, maxNew, maxPrompt }) {
  // drop the oldest exchanges until the prompt fits
  let msgs = messages.slice(), inputs;
  for (;;) {
    inputs = tok.apply_chat_template(msgs, { add_generation_prompt: true, return_dict: true, enable_thinking: !!think });
    const first = msgs[0] && msgs[0].role === "system" ? 1 : 0;
    if (inputs.input_ids.dims[1] <= maxPrompt || msgs.length - first <= 1) break;
    msgs.splice(first, 2);
  }
  stopper = new T.InterruptableStoppingCriteria();
  const streamer = new T.TextStreamer(tok, { skip_prompt: true, skip_special_tokens: true,
    callback_function: text => post("token", { text }) });
  const sampling = think ? { temperature: 0.6, top_p: 0.95, top_k: 20 } : { temperature: 0.7, top_p: 0.8, top_k: 20 };
  const t0 = performance.now();
  const out = await model.generate({ ...inputs, max_new_tokens: maxNew, do_sample: true, ...sampling,
    repetition_penalty: 1.05, streamer, stopping_criteria: stopper });
  const tokens = out.dims[1] - inputs.input_ids.dims[1];
  stopper = null;
  post("done", { tokens, seconds: (performance.now() - t0) / 1000, dropped: messages.length - msgs.length });
}
