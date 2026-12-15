// Lawje worker: runs a multimodal model (text and images) with transformers.js inside a Web Worker, so the page
// stays responsive. The page says which model to load. Generation streams the thinking and the answer separately
// and enforces the thinking budget: if the model is still thinking when its budget runs out, it is told to answer now.
import * as T from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

T.env.allowLocalModels = false;
const FORCE = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n";
const SPECIAL = /<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>/g;

let processor = null, model = null, stopper = null, stopped = false, closeId = -1;
const post = (type, data = {}) => self.postMessage({ type, ...data });

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "generate") await generate(data);
    else if (data.type === "complete") await complete(data);
    else if (data.type === "stop") { stopped = true; if (stopper) stopper.interrupt(); }
  } catch (e) {
    post("error", { where: data.type, id: data.id, message: String((e && e.message) || e) });
  }
};

async function load({ id, revision, dtype, device }) {
  const progress_callback = p => {
    if (p.status === "progress" && p.total) post("progress", { file: p.file, loaded: p.loaded, total: p.total });
  };
  processor = await T.AutoProcessor.from_pretrained(id, { revision, progress_callback });
  model = await T.Qwen3_5ForConditionalGeneration.from_pretrained(id, { revision, dtype, device, progress_callback });
  closeId = processor.tokenizer.encode("</think>", { add_special_tokens: false })[0];
  post("status", { phase: "warming" });
  const warm = await processor(processor.apply_chat_template([{ role: "user", content: "Hi" }],
    { add_generation_prompt: true, enable_thinking: false }));
  await model.generate({ ...warm, max_new_tokens: 2, do_sample: false });
  post("ready", { device });
}

async function images(blobs) {
  const out = [];
  for (const b of blobs || []) out.push(await T.RawImage.fromBlob(b));
  return out;
}

// One pass of generation. onToken gets each new token id, onText the decoded text (special tokens removed).
async function pass(text, imgs, opts, onToken, onText) {
  const inputs = imgs.length ? await processor(text, imgs) : await processor(text);
  const nIn = inputs.input_ids.dims.at(-1);
  stopper = new T.InterruptableStoppingCriteria();
  let first = 0;
  const streamer = new T.TextStreamer(processor.tokenizer, {
    skip_prompt: true, skip_special_tokens: false,
    token_callback_function: ids => { if (!first) first = performance.now(); for (const t of ids) onToken(Number(t)); },
    callback_function: s => { const c = s.replace(SPECIAL, ""); if (c) onText(c); },
  });
  const out = await model.generate({ ...inputs, max_new_tokens: opts.maxNew, do_sample: true, temperature: opts.temperature,
    top_p: opts.top_p, top_k: 20, streamer, stopping_criteria: stopper });   // no repetition penalty: it also
  // penalizes words from the prompt, so the model avoids repeating what the user said earlier or what the sources say
  stopper = null;
  const n = out.dims.at(-1) - nIn;
  const raw = processor.batch_decode(out.slice(null, [nIn, null]), { skip_special_tokens: false })[0].replace(SPECIAL, "");
  return { n, raw, ms: first ? performance.now() - first : 0 };
}

async function generate({ messages, images: blobs, budget, maxNew }) {
  stopped = false;
  const think = budget > 0, imgs = await images(blobs);
  const prompt = processor.apply_chat_template(messages, { add_generation_prompt: true, enable_thinking: think });
  const sampling = think ? { temperature: 0.6, top_p: 0.95 } : { temperature: 0.7, top_p: 0.8 };
  let phase = think ? "think" : "answer", thought = 0, forced = false, carry = "";
  // text side: route streamed text to the thinking box until "</think>" shows up, then to the answer
  const onText = s => {
    if (phase === "answer") { post("token", { text: s.replace(/<\/?think>/g, ""), phase }); return; }
    carry += s;
    const i = carry.indexOf("</think>");
    if (i !== -1) {
      if (i > 0) post("token", { text: carry.slice(0, i), phase: "think" });
      phase = "answer";
      const rest = carry.slice(i + 8);
      carry = "";
      if (rest) post("token", { text: rest, phase });
    } else if (carry.length > 16) { post("token", { text: carry.slice(0, -16), phase: "think" }); carry = carry.slice(-16); }
  };
  // token side: count thinking tokens and stop at the budget
  let closed = !think;
  const onToken = id => {
    if (closed) return;
    if (id === closeId) { closed = true; return; }
    if (++thought >= budget && !forced) { forced = true; if (stopper) stopper.interrupt(); }
  };
  const t0 = performance.now();
  const a = await pass(prompt, imgs, { maxNew: think ? budget + maxNew : maxNew, ...sampling }, onToken, onText);
  if (carry && phase === "think") { post("token", { text: carry, phase: "think" }); carry = ""; }
  let tokens = a.n, ms = a.ms;
  if (forced && !closed && !stopped) {
    post("forced", { budget });
    phase = "answer";
    const b = await pass(prompt + a.raw + FORCE, imgs, { maxNew, ...sampling }, () => {}, onText);
    tokens += b.n; ms += b.ms;
  }
  post("done", { tokens, thought, forced: forced && !closed, ms, seconds: (performance.now() - t0) / 1000 });
}

// Short, non-streamed completion (used to write web search queries).
async function complete({ id, messages, maxNew }) {
  const prompt = processor.apply_chat_template(messages, { add_generation_prompt: true, enable_thinking: false });
  const r = await pass(prompt, [], { maxNew, temperature: 0.7, top_p: 0.8 }, () => {}, () => {});
  post("completed", { id, text: r.raw.replace(/<\/?think>/g, "").trim() });
}
