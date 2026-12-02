import { useEffect, useState } from 'react';
import { engine, useModelReady } from './client.ts';
import type { Gpt2Result } from './engine.ts';

export function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return debounced;
}

const gpt2Cache = new Map<string, Promise<Gpt2Result | null>>();

/** GPT-2 forward pass for `text`, shared between panels that show the same sentence. */
export function useGpt2(text: string): { result: Gpt2Result | null; busy: boolean; error: string | null } {
  const ready = useModelReady('gpt2');
  const debounced = useDebounced(text, 200);
  const [state, setState] = useState<{ result: Gpt2Result | null; busy: boolean; error: string | null }>({
    result: null,
    busy: false,
    error: null,
  });
  useEffect(() => {
    if (!ready || !debounced.trim()) return;
    let live = true;
    let promise = gpt2Cache.get(debounced);
    if (!promise) {
      promise = engine.gpt2Forward(debounced);
      gpt2Cache.set(debounced, promise);
      if (gpt2Cache.size > 50) gpt2Cache.delete(gpt2Cache.keys().next().value!);
      promise.catch(() => gpt2Cache.delete(debounced));
    }
    setState((s) => ({ ...s, busy: true }));
    promise.then(
      (result) => live && setState({ result, busy: false, error: null }),
      (err: Error) => live && setState({ result: null, busy: false, error: err.message }),
    );
    return () => {
      live = false;
    };
  }, [ready, debounced]);
  return state;
}
