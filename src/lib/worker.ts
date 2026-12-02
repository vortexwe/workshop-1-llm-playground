/// <reference lib="webworker" />
import * as engine from './engine.ts';
import type { ModelKey } from './models.ts';

export type WorkerRequest =
  | { type: 'init'; device?: engine.Device; qwenDtype?: engine.QwenDtype }
  | { type: 'abort' }
  | { type: 'call'; id: number; method: Method; args: unknown[] };

export type WorkerResponse =
  | { type: 'ready'; device: engine.Device; qwenDtype: engine.QwenDtype }
  | { type: 'progress'; key: ModelKey; loaded: number; total: number }
  | { type: 'loaded'; key: ModelKey }
  | { type: 'step'; id: number; step: engine.Step }
  | { type: 'result'; id: number; value: unknown }
  | { type: 'error'; id: number; message: string };

const methods = {
  load: (key: ModelKey) =>
    engine.load(key, (p) => post({ type: 'progress', ...p })).then(() => {
      post({ type: 'loaded', key });
      return true;
    }),
  gpt2Forward: engine.gpt2Forward,
  embed: engine.embed,
  encode: engine.encode,
  decode: engine.decode,
  chatTemplate: engine.chatTemplate,
  nextTokenLogits: engine.nextTokenLogits,
};

export type Method = keyof typeof methods | 'generate';

const scope = self as unknown as DedicatedWorkerGlobalScope;

function post(message: WorkerResponse): void {
  scope.postMessage(message);
}

async function detect(): Promise<engine.Device> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  try {
    return gpu && (await gpu.requestAdapter()) ? 'webgpu' : 'wasm';
  } catch {
    return 'wasm';
  }
}

scope.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (msg.type === 'init') {
    const device = msg.device ?? (await detect());
    engine.configure({ device, localModelPath: '/models/', qwenDtype: msg.qwenDtype });
    post({ type: 'ready', device, qwenDtype: engine.qwenDtype() });
    return;
  }
  if (msg.type === 'abort') {
    engine.abort();
    return;
  }
  try {
    let value: unknown;
    if (msg.method === 'generate') {
      const [key, req] = msg.args as [ModelKey, engine.GenerateRequest];
      value = await engine.generate(key, req, (step) => post({ type: 'step', id: msg.id, step }));
    } else {
      const fn = methods[msg.method] as (...args: unknown[]) => Promise<unknown>;
      value = await fn(...msg.args);
    }
    post({ type: 'result', id: msg.id, value });
  } catch (err) {
    post({ type: 'error', id: msg.id, message: err instanceof Error ? err.message : String(err) });
  }
};
