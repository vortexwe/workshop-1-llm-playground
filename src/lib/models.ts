export type ModelKey = 'gpt2' | 'minilm' | 'qwenBase' | 'qwenInstruct';

export interface ModelSpec {
  key: ModelKey;
  id: string;
  label: string;
  role: string;
  /** Download size; for Qwen see QWEN_SIZE_MB. */
  sizeMb: number;
  /** Served from /public/models instead of the Hugging Face Hub. */
  local?: boolean;
  qwen?: boolean;
}

/** onnx-community/Qwen2.5-0.5B(-Instruct) file sizes per weights variant. */
export const QWEN_SIZE_MB = { q4: 786, q4f16: 483, q8: 512, fp16: 997 } as const;

export const MODELS: Record<ModelKey, ModelSpec> = {
  gpt2: {
    key: 'gpt2',
    id: 'gpt2-attention',
    label: 'GPT-2 small',
    role: 'attention + next token',
    sizeMb: 127,
    local: true,
  },
  minilm: {
    key: 'minilm',
    id: 'Xenova/all-MiniLM-L6-v2',
    label: 'MiniLM-L6',
    role: 'embeddings',
    sizeMb: 23,
  },
  qwenBase: {
    key: 'qwenBase',
    id: 'onnx-community/Qwen2.5-0.5B',
    label: 'Qwen2.5 0.5B base',
    role: 'raw next-token model',
    sizeMb: 786,
    qwen: true,
  },
  qwenInstruct: {
    key: 'qwenInstruct',
    id: 'onnx-community/Qwen2.5-0.5B-Instruct',
    label: 'Qwen2.5 0.5B instruct',
    role: 'chat assistant',
    sizeMb: 786,
    qwen: true,
  },
};

/** GPT-2's <|endoftext|>, used as the start-of-text token. */
export const GPT2_START = 50256;

export const MODEL_ORDER: ModelKey[] = ['gpt2', 'minilm', 'qwenBase', 'qwenInstruct'];

export type TokenizerKey = 'gpt2' | 'gpt4o' | 'qwen';

export interface TokenizerSpec {
  key: TokenizerKey;
  id: string;
  label: string;
  year: number;
  vocab: number;
  local?: boolean;
}

export const TOKENIZERS: Record<TokenizerKey, TokenizerSpec> = {
  gpt2: { key: 'gpt2', id: 'gpt2-attention', label: 'GPT-2', year: 2019, vocab: 50257, local: true },
  gpt4o: { key: 'gpt4o', id: 'Xenova/gpt-4o', label: 'GPT-4o', year: 2024, vocab: 200019 },
  qwen: { key: 'qwen', id: 'onnx-community/Qwen2.5-0.5B-Instruct', label: 'Qwen2.5', year: 2024, vocab: 151665 },
};

export const TOKENIZER_ORDER: TokenizerKey[] = ['gpt2', 'gpt4o', 'qwen'];
