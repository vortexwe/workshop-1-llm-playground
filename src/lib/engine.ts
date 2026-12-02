// Model loading and inference. Runs inside the Web Worker in the browser and
// directly in Node for scripts/smoke-test.ts.
import {
  AutoModelForCausalLM,
  AutoTokenizer,
  LogitsProcessor,
  StoppingCriteria,
  Tensor,
  env,
  pipeline,
  type FeatureExtractionPipeline,
  type PreTrainedModel,
  type PreTrainedTokenizer,
} from '@huggingface/transformers';
import { GPT2_START, MODELS, type ModelKey } from './models.ts';
import { distribution, softmax, sample, topK } from './sampling.ts';

export type Device = 'webgpu' | 'wasm' | 'cpu';

export type QwenDtype = 'q8' | 'q4' | 'q4f16' | 'fp16';

export interface EngineOptions {
  device: Device;
  localModelPath: string;
  /** Forces the Qwen weights variant (from the ?qwen= URL parameter). */
  qwenDtype?: QwenDtype;
}

export interface ProgressEvent {
  key: ModelKey;
  loaded: number;
  total: number;
}

interface Loaded {
  tokenizer: PreTrainedTokenizer;
  model?: PreTrainedModel;
  extractor?: FeatureExtractionPipeline;
}

export interface Alternative {
  id: number;
  token: string;
  text: string;
  p: number;
}

export interface Step {
  id: number;
  token: string;
  text: string;
  /** Probability of the chosen token at temperature 1. */
  p: number;
  /** Probability under the temperature / top-p actually used. */
  pUsed: number;
  top: Alternative[];
}

export interface GenerateRequest {
  ids: number[];
  maxNewTokens: number;
  temperature: number;
  topP: number;
}

export interface Gpt2Result {
  ids: number[];
  tokens: string[];
  texts: string[];
  logits: Float32Array;
  /** One entry per layer, [heads, seq, seq] row-major. */
  attentions: Float32Array[];
  heads: number;
}

let options: EngineOptions = { device: 'wasm', localModelPath: '/models/' };
const loaded: Partial<Record<ModelKey, Loaded>> = {};
const loading: Partial<Record<ModelKey, Promise<Loaded>>> = {};
let queue: Promise<unknown> = Promise.resolve();
// Loads have their own queue: env.allowLocalModels is global, and a 483 MB download
// must not block runs of models that are already loaded.
let loadQueue: Promise<unknown> = Promise.resolve();
let abortFlag = false;

export function configure(next: EngineOptions): void {
  options = next;
  env.localModelPath = next.localModelPath;
}

/** Model runs share one GPU/WASM backend, so they go through one queue. Never nest calls. */
function exclusive<T>(fn: () => Promise<T>): Promise<T> {
  const run = queue.then(fn, fn);
  queue = run.catch(() => undefined);
  return run;
}

export function qwenDtype(): QwenDtype {
  if (options.qwenDtype) return options.qwenDtype;
  // q4f16 gave wrong logits on WebGPU (Apple GPU, ORT 1.31 dev) while the same weights were
  // right on CPU; q4 keeps 4-bit weights with fp32 activations and is correct.
  return options.device === 'webgpu' ? 'q4' : 'q8';
}

function dtypeFor(key: ModelKey): QwenDtype {
  return key === 'gpt2' || key === 'minilm' ? 'q8' : qwenDtype();
}

function deviceFor(key: ModelKey): Device {
  // int8 models use MatMulInteger, which the WebGPU backend does not run.
  if (key === 'gpt2' || key === 'minilm') return options.device === 'cpu' ? 'cpu' : 'wasm';
  return options.device;
}

export function isLoaded(key: ModelKey): boolean {
  return key in loaded;
}

export function load(key: ModelKey, onProgress?: (e: ProgressEvent) => void): Promise<Loaded> {
  if (loaded[key]) return Promise.resolve(loaded[key]!);
  if (loading[key]) return loading[key]!;
  const spec = MODELS[key];
  const files: Record<string, { loaded: number; total: number }> = {};
  const progress_callback = (info: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (info.status !== 'progress' || !info.file) return;
    files[info.file] = { loaded: info.loaded ?? 0, total: info.total ?? 0 };
    const all = Object.values(files);
    onProgress?.({
      key,
      loaded: all.reduce((s, f) => s + f.loaded, 0),
      total: all.reduce((s, f) => s + f.total, 0),
    });
  };

  const promise = loadQueue.then(async () => {
    env.allowLocalModels = !!spec.local;
    env.allowRemoteModels = !spec.local;
    try {
      const tokenizer = await AutoTokenizer.from_pretrained(spec.id, { progress_callback });
      const common = { dtype: dtypeFor(key), device: deviceFor(key), progress_callback } as const;
      let entry: Loaded;
      if (key === 'minilm') {
        const extractor = (await pipeline('feature-extraction', spec.id, common)) as FeatureExtractionPipeline;
        entry = { tokenizer, extractor };
      } else {
        const model = await AutoModelForCausalLM.from_pretrained(spec.id, common);
        entry = { tokenizer, model };
      }
      loaded[key] = entry;
      return entry;
    } finally {
      env.allowLocalModels = false;
      env.allowRemoteModels = true;
    }
  });
  loadQueue = promise.catch(() => undefined);
  loading[key] = promise;
  promise.catch(() => delete loading[key]);
  return promise;
}

async function get(key: ModelKey): Promise<Loaded> {
  return loaded[key] ?? load(key);
}

function idToToken(tokenizer: PreTrainedTokenizer, id: number): string {
  const inner = (tokenizer as unknown as { _tokenizer: { id_to_token(id: number): string | undefined } })._tokenizer;
  return inner.id_to_token(id) ?? '';
}

function idsTensor(ids: number[]): { input_ids: Tensor; attention_mask: Tensor } {
  return {
    input_ids: new Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
    attention_mask: new Tensor('int64', new BigInt64Array(ids.length).fill(1n), [1, ids.length]),
  };
}

function toFloat32(tensor: Tensor): Float32Array {
  const t = tensor.type === 'float32' ? tensor : tensor.to('float32');
  return t.data as Float32Array;
}

/** Encode without special tokens, returning ids and the raw byte-level token strings. */
export async function encode(key: ModelKey, text: string): Promise<{ ids: number[]; tokens: string[] }> {
  const { tokenizer } = await get(key);
  const inner = (tokenizer as unknown as { _tokenizer: { encode(t: string, o: object): { ids: number[]; tokens: string[] } } })._tokenizer;
  const enc = inner.encode(text, { add_special_tokens: false });
  return { ids: enc.ids, tokens: enc.tokens };
}

export async function decode(key: ModelKey, ids: number[]): Promise<string> {
  const { tokenizer } = await get(key);
  return tokenizer.decode(ids);
}

export async function chatTemplate(
  key: ModelKey,
  messages: { role: string; content: string }[],
  addGenerationPrompt = true,
): Promise<string> {
  const { tokenizer } = await get(key);
  return tokenizer.apply_chat_template(messages, {
    tokenize: false,
    add_generation_prompt: addGenerationPrompt,
  }) as string;
}

// ---------------------------------------------------------------- GPT-2

export async function gpt2Forward(text: string): Promise<Gpt2Result | null> {
  const { tokenizer, model } = await get('gpt2');
  return exclusive(async () => {
    const { ids: textIds } = await encode('gpt2', text);
    const ids = [GPT2_START, ...textIds.slice(0, 63)];
    const out = (await model!(idsTensor(ids))) as Record<string, Tensor>;
    const seq = ids.length;
    const logitsAll = toFloat32(out.logits);
    const vocab = logitsAll.length / seq;
    const attentions: Float32Array[] = [];
    for (let layer = 0; out[`attentions.${layer}`]; layer++) {
      attentions.push(Float32Array.from(toFloat32(out[`attentions.${layer}`])));
    }
    return {
      ids,
      tokens: ids.map((id) => idToToken(tokenizer, id)),
      texts: ids.map((id) => tokenizer.decode([id])),
      logits: logitsAll.slice((seq - 1) * vocab, seq * vocab),
      attentions,
      heads: out['attentions.0'].dims[1],
    };
  });
}

// ---------------------------------------------------------------- Embeddings

export async function embed(texts: string[]): Promise<Float32Array[]> {
  const { extractor } = await get('minilm');
  return exclusive(async () => {
    // One text per call: the int8 model quantizes activations per batch, so batching
    // would make a word's vector depend on which other words it was embedded with.
    const vectors: Float32Array[] = [];
    for (const text of texts) {
      const out = await extractor!([text], { pooling: 'mean', normalize: true });
      vectors.push(Float32Array.from(out.data as Float32Array));
    }
    return vectors;
  });
}

// ---------------------------------------------------------------- Causal LM

/** Logits for the token that follows `ids`. */
export async function nextTokenLogits(key: ModelKey, ids: number[]): Promise<Float32Array> {
  if (key === 'gpt2') {
    const { model } = await get('gpt2');
    return exclusive(async () => {
      const out = (await model!(idsTensor(ids))) as Record<string, Tensor>;
      const all = toFloat32(out.logits);
      const vocab = all.length / ids.length;
      return all.slice((ids.length - 1) * vocab);
    });
  }
  let captured: Float32Array | null = null;
  await runGenerate(key, ids, 1, (logits) => {
    captured = Float32Array.from(logits);
    return null;
  });
  return captured!;
}

/** Hook called with each step's float32 logits; returns the token to force, or null for greedy. */
type StepHook = (logits: Float32Array) => number | null;

class StepProcessor extends LogitsProcessor {
  hook: StepHook;
  constructor(hook: StepHook) {
    super();
    this.hook = hook;
  }
  _call(_inputIds: bigint[][], logits: Tensor): Tensor {
    const data = logits.data as Float32Array;
    const forced = this.hook(data);
    if (forced !== null) {
      data.fill(-Infinity);
      data[forced] = 0;
    }
    return logits;
  }
}

class AbortCriteria extends StoppingCriteria {
  _call(inputIds: number[][]): boolean[] {
    return inputIds.map(() => abortFlag);
  }
}

async function runGenerate(key: ModelKey, ids: number[], maxNewTokens: number, hook: StepHook): Promise<void> {
  const { model } = await get(key);
  return exclusive(async () => {
    abortFlag = false;
    await model!.generate({
      ...idsTensor(ids),
      max_new_tokens: maxNewTokens,
      do_sample: false,
      // Qwen's generation_config adds 1.05; keep the probabilities we show unmodified.
      repetition_penalty: 1.0,
      logits_processor: [new StepProcessor(hook)],
      stopping_criteria: [new AbortCriteria()],
    } as never);
  });
}

export function abort(): void {
  abortFlag = true;
}

/**
 * Generate with our own temperature / top-p sampling so every step's probabilities
 * can be shown. The chosen token is forced through the library's greedy decoder,
 * which keeps the KV cache.
 */
export async function generate(key: ModelKey, req: GenerateRequest, onStep: (step: Step) => void): Promise<Step[]> {
  const { tokenizer } = await get(key);
  const steps: Step[] = [];
  const hook: StepHook = (logits) => {
    const raw = softmax(logits, 1);
    const used = req.temperature === 1 && req.topP >= 1 ? { probs: raw } : distribution(logits, req.temperature, req.topP);
    const id = sample(used.probs);
    const top = topK(raw, 5).map((alt) => ({
      id: alt,
      token: idToToken(tokenizer, alt),
      text: tokenizer.decode([alt]),
      p: raw[alt],
    }));
    const step: Step = {
      id,
      token: idToToken(tokenizer, id),
      text: tokenizer.decode([id]),
      p: raw[id],
      pUsed: used.probs[id],
      top,
    };
    steps.push(step);
    onStep(step);
    return id;
  };
  if (key === 'gpt2') {
    // The attention export has no KV cache, so run the loop by hand.
    abortFlag = false;
    const ids = [...req.ids];
    for (let i = 0; i < req.maxNewTokens && !abortFlag; i++) {
      const id = hook(await nextTokenLogits('gpt2', ids))!;
      if (id === GPT2_START) break;
      ids.push(id);
    }
  } else {
    await runGenerate(key, req.ids, req.maxNewTokens, hook);
  }
  return steps;
}
