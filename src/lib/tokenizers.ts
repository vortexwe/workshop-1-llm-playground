// Tokenizers live on the main thread: they are small and tokenizing on every keystroke
// must not wait behind a model run in the worker.
import { AutoTokenizer, env, type PreTrainedTokenizer } from '@huggingface/transformers';
import { useEffect, useState } from 'react';
import { pieceFromToken, type TokenPiece } from './bytes.ts';
import { TOKENIZERS, type ModelKey, type TokenizerKey } from './models.ts';

const cache = new Map<TokenizerKey, Promise<PreTrainedTokenizer>>();
let chain: Promise<unknown> = Promise.resolve();

export function loadTokenizer(key: TokenizerKey): Promise<PreTrainedTokenizer> {
  let promise = cache.get(key);
  if (!promise) {
    const spec = TOKENIZERS[key];
    // allowLocalModels is global, so loads run one at a time.
    promise = chain.then(async () => {
      env.allowLocalModels = !!spec.local;
      env.allowRemoteModels = !spec.local;
      try {
        return await AutoTokenizer.from_pretrained(spec.id);
      } finally {
        env.allowLocalModels = false;
        env.allowRemoteModels = true;
      }
    });
    chain = promise.catch(() => undefined);
    promise.catch(() => cache.delete(key));
    cache.set(key, promise);
  }
  return promise;
}

export function tokenizerForModel(key: ModelKey): TokenizerKey {
  return key === 'gpt2' ? 'gpt2' : 'qwen';
}

interface Inner {
  encode(text: string, options: object): { ids: number[]; tokens: string[] };
  id_to_token(id: number): string | undefined;
}

function inner(tokenizer: PreTrainedTokenizer): Inner {
  return (tokenizer as unknown as { _tokenizer: Inner })._tokenizer;
}

export function tokenize(tokenizer: PreTrainedTokenizer, text: string): TokenPiece[] {
  const { ids, tokens } = inner(tokenizer).encode(text, { add_special_tokens: false });
  return ids.map((id, i) => pieceFromToken(id, tokens[i], tokenizer.decode([id])));
}

export function encodeIds(tokenizer: PreTrainedTokenizer, text: string): number[] {
  return inner(tokenizer).encode(text, { add_special_tokens: false }).ids;
}

export function pieceForId(tokenizer: PreTrainedTokenizer, id: number): TokenPiece {
  return pieceFromToken(id, inner(tokenizer).id_to_token(id) ?? '', tokenizer.decode([id]));
}

export function useTokenizer(key: TokenizerKey): PreTrainedTokenizer | null {
  const [tokenizer, setTokenizer] = useState<PreTrainedTokenizer | null>(null);
  useEffect(() => {
    let live = true;
    setTokenizer(null);
    // Tokenizers are callable, so wrap: React would treat a bare function as an updater.
    loadTokenizer(key).then((t) => live && setTokenizer(() => t));
    return () => {
      live = false;
    };
  }, [key]);
  return tokenizer;
}

export function useTokenizers(keys: TokenizerKey[]): Partial<Record<TokenizerKey, PreTrainedTokenizer>> {
  const [map, setMap] = useState<Partial<Record<TokenizerKey, PreTrainedTokenizer>>>({});
  const joined = keys.join(',');
  useEffect(() => {
    let live = true;
    for (const key of joined.split(',') as TokenizerKey[]) {
      loadTokenizer(key).then((t) => live && setMap((m) => ({ ...m, [key]: t })));
    }
    return () => {
      live = false;
    };
  }, [joined]);
  return map;
}
