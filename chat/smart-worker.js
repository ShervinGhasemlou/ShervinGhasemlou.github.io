// Runs WebLLM (MLC) in a Web Worker for the "Smart" model (Qwen3-8B). The page talks to it through
// CreateWebWorkerMLCEngine, so downloading and running the model never block the page.
import { WebWorkerMLCEngineHandler } from "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm";

const handler = new WebWorkerMLCEngineHandler();
self.onmessage = msg => handler.onmessage(msg);
