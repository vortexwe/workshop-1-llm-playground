import { useSyncExternalStore } from 'react';
import type { Device, GenerateRequest, Gpt2Result, Step } from './engine.ts';
import { MODELS, QWEN_SIZE_MB, type ModelKey } from './models.ts';
import type { QwenDtype } from './engine.ts';
import type { Method, WorkerRequest, WorkerResponse } from './worker.ts';

export type LoadState =
  | { state: 'idle' }
  | { state: 'loading'; loaded: number; total: number }
  | { state: 'ready' }
  | { state: 'error'; message: string };

interface Snapshot {
  device: Device | null;
  qwenDtype: QwenDtype | null;
  models: Record<ModelKey, LoadState>;
}

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
let nextId = 1;
const pending = new Map<number, { resolve(v: unknown): void; reject(e: Error): void; onStep?(s: Step): void }>();
const listeners = new Set<() => void>();
let snapshot: Snapshot = {
  device: null,
  qwenDtype: null,
  models: { gpt2: { state: 'idle' }, minilm: { state: 'idle' }, qwenBase: { state: 'idle' }, qwenInstruct: { state: 'idle' } },
};

function setModel(key: ModelKey, value: LoadState): void {
  snapshot = { ...snapshot, models: { ...snapshot.models, [key]: value } };
  listeners.forEach((l) => l());
}

worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
  const msg = event.data;
  switch (msg.type) {
    case 'ready':
      snapshot = { ...snapshot, device: msg.device, qwenDtype: msg.qwenDtype };
      listeners.forEach((l) => l());
      break;
    case 'progress':
      setModel(msg.key, { state: 'loading', loaded: msg.loaded, total: msg.total });
      break;
    case 'loaded':
      setModel(msg.key, { state: 'ready' });
      break;
    case 'step':
      pending.get(msg.id)?.onStep?.(msg.step);
      break;
    case 'result':
      pending.get(msg.id)?.resolve(msg.value);
      pending.delete(msg.id);
      break;
    case 'error':
      pending.get(msg.id)?.reject(new Error(msg.message));
      pending.delete(msg.id);
      break;
  }
};
// ?device=wasm forces CPU, ?qwen=q4|q4f16|fp16|q8 picks the Qwen weights. Useful when a GPU misbehaves.
const params = new URLSearchParams(window.location.search);
worker.postMessage({
  type: 'init',
  device: params.get('device') === 'wasm' ? 'wasm' : undefined,
  qwenDtype: (['q8', 'q4', 'q4f16', 'fp16'] as const).find((d) => d === params.get('qwen')),
} satisfies WorkerRequest);

function call<T>(method: Method, args: unknown[], onStep?: (s: Step) => void): Promise<T> {
  const id = nextId++;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: resolve as (v: unknown) => void, reject, onStep });
    worker.postMessage({ type: 'call', id, method, args } satisfies WorkerRequest);
  });
}

export const engine = {
  load(key: ModelKey): Promise<void> {
    const current = snapshot.models[key];
    if (current.state === 'ready') return Promise.resolve();
    if (current.state !== 'loading') setModel(key, { state: 'loading', loaded: 0, total: sizeMb(key) * 1e6 });
    return call<boolean>('load', [key]).then(
      () => undefined,
      (err: Error) => {
        setModel(key, { state: 'error', message: err.message });
        throw err;
      },
    );
  },
  gpt2Forward: (text: string) => call<Gpt2Result | null>('gpt2Forward', [text]),
  embed: (texts: string[]) => call<Float32Array[]>('embed', [texts]),
  encode: (key: ModelKey, text: string) => call<{ ids: number[]; tokens: string[] }>('encode', [key, text]),
  decode: (key: ModelKey, ids: number[]) => call<string>('decode', [key, ids]),
  chatTemplate: (key: ModelKey, messages: { role: string; content: string }[], addGenerationPrompt = true) =>
    call<string>('chatTemplate', [key, messages, addGenerationPrompt]),
  nextTokenLogits: (key: ModelKey, ids: number[]) => call<Float32Array>('nextTokenLogits', [key, ids]),
  generate: (key: ModelKey, req: GenerateRequest, onStep: (s: Step) => void) =>
    call<Step[]>('generate', [key, req], onStep),
  abort(): void {
    worker.postMessage({ type: 'abort' } satisfies WorkerRequest);
  },
};

/** Download size, which for Qwen depends on the weights variant the worker picked. */
export function sizeMb(key: ModelKey): number {
  return MODELS[key].qwen && snapshot.qwenDtype ? QWEN_SIZE_MB[snapshot.qwenDtype] : MODELS[key].sizeMb;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useEngineStatus(): Snapshot {
  return useSyncExternalStore(subscribe, () => snapshot);
}

export function useModelReady(key: ModelKey): boolean {
  return useEngineStatus().models[key].state === 'ready';
}
