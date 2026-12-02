import { useEffect, useMemo, useRef, useState } from 'react';
import { Examples, ModelGate, Segmented, Slider } from '../components/ui.tsx';
import { HIGHLIGHTS, ProbBars, type Bar } from '../components/tokens.tsx';
import { labelInContext, labelTokens, visible, type TokenPiece } from '../lib/bytes.ts';
import { engine, useModelReady } from '../lib/client.ts';
import { useGpt2 } from '../lib/hooks.ts';
import { GPT2_START, MODELS, type ModelKey } from '../lib/models.ts';
import { distribution, sample, topK, type Distribution } from '../lib/sampling.ts';
import { encodeIds, pieceForId, tokenize, tokenizerForModel, useTokenizer } from '../lib/tokenizers.ts';
import type { PreTrainedTokenizer } from '@huggingface/transformers';

// The two keys examples match the deck's numbers, which were measured on GPT-2, so they switch to it.
const EXAMPLES: { label: string; text: string; model?: ModelKey }[] = [
  { label: 'Capital', text: 'The capital of France is' },
  { label: 'Keys: sure', text: 'Sarah lost her keys, so she asked John to help her find', model: 'gpt2' },
  { label: 'Keys: unsure', text: 'Sarah lost her keys, so she', model: 'gpt2' },
  { label: 'Story', text: 'Once upon a time, in a small village by the sea, there lived a' },
  { label: 'Code', text: 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n' },
  { label: 'Opinion', text: 'The best programming language for beginners is' },
];

function Controls({
  temperature,
  topP,
  setTemperature,
  setTopP,
  dist,
}: {
  temperature: number;
  topP: number;
  setTemperature(v: number): void;
  setTopP(v: number): void;
  dist: Distribution | null;
}) {
  return (
    <div className="sliders">
      <Slider
        label="Temperature"
        value={temperature}
        min={0}
        max={2}
        step={0.05}
        onChange={setTemperature}
        hint={temperature === 0 ? 'Zero: always the top token' : temperature < 1 ? 'Sharper than the model' : temperature > 1 ? 'Flatter than the model' : 'The model as trained'}
      />
      <Slider
        label="Top-p"
        value={topP}
        min={0.05}
        max={1}
        step={0.05}
        onChange={setTopP}
        hint={dist && temperature > 0 ? `${dist.kept.toLocaleString('en-US')} tokens left to choose from` : 'Ignored at temperature 0'}
      />
    </div>
  );
}

/** `context` = the tokens just before the candidates, so a byte token can be shown as part of its letter. */
function barsFor(dist: Distribution, tokenizer: PreTrainedTokenizer, context: TokenPiece[], k = 10): Bar[] {
  return topK(dist.raw, k).map((id) => {
    const label = labelInContext(context, pieceForId(tokenizer, id));
    return { id, label: visible(label.text), note: label.note, p: dist.probs[id], ghost: dist.raw[id], muted: dist.probs[id] === 0 };
  });
}

export function GeneratingPanel({ pipelineText, onAppend }: { pipelineText?: string; onAppend?(text: string): void }) {
  if (pipelineText !== undefined) {
    return (
      <ModelGate models={['gpt2']} what="This step">
        <PipelineGenerating text={pipelineText} onAppend={onAppend!} />
      </ModelGate>
    );
  }
  return <FocusGenerating />;
}

function PipelineGenerating({ text, onAppend }: { text: string; onAppend(text: string): void }) {
  const tokenizer = useTokenizer('gpt2');
  const { result } = useGpt2(text);
  const [temperature, setTemperature] = useState(1);
  const [topP, setTopP] = useState(1);
  const dist = useMemo(() => (result ? distribution(result.logits, temperature, topP) : null), [result, temperature, topP]);
  const context = useMemo(() => (tokenizer ? tokenize(tokenizer, text) : []), [tokenizer, text]);
  if (!dist || !tokenizer) return <p className="muted">Waiting for GPT-2…</p>;
  const append = (id: number) => onAppend(tokenizer.decode([id]));
  return (
    <div className="panel-body gen-grid">
      <div>
        <ProbBars bars={barsFor(dist, tokenizer, context)} onPick={append} />
        <p className="muted small">Outline: the model's own probabilities. Filled: after temperature and top-p.</p>
      </div>
      <div>
        <Controls temperature={temperature} topP={topP} setTemperature={setTemperature} setTopP={setTopP} dist={dist} />
        <button type="button" className="primary" onClick={() => append(sample(dist.probs))}>
          Pick the next token
        </button>
      </div>
    </div>
  );
}

interface Generated {
  piece: TokenPiece;
  p: number;
}

function FocusGenerating() {
  const [model, setModel] = useState<ModelKey>('qwenBase');
  const [startPrompt, setStartPrompt] = useState(EXAMPLES[0].text);
  const switchTo = (m: ModelKey, text: string) => {
    setStartPrompt(text);
    setModel(m);
  };
  return (
    <div className="panel-body">
      <div className="row-controls">
        <Segmented
          label="Model"
          value={model}
          onChange={setModel}
          options={[
            { value: 'qwenBase', label: MODELS.qwenBase.label },
            { value: 'gpt2', label: MODELS.gpt2.label },
          ]}
        />
      </div>
      <ModelGate models={[model]} what="This panel">
        <FocusGeneratingInner key={model} model={model} startPrompt={startPrompt} onSwitch={switchTo} />
      </ModelGate>
    </div>
  );
}

function FocusGeneratingInner({ model, startPrompt, onSwitch }: { model: ModelKey; startPrompt: string; onSwitch(m: ModelKey, text: string): void }) {
  const tokenizer = useTokenizer(tokenizerForModel(model));
  const ready = useModelReady(model);
  const [prompt, setPrompt] = useState(startPrompt);
  const [generated, setGenerated] = useState<Generated[]>([]);
  const [logits, setLogits] = useState<Float32Array | null>(null);
  const [temperature, setTemperature] = useState(1);
  const [topP, setTopP] = useState(1);
  const [auto, setAuto] = useState(false);
  const [samples, setSamples] = useState<string[] | null>(null);
  const [sampling, setSampling] = useState(false);
  const request = useRef(0);

  const ids = useMemo(() => {
    if (!tokenizer) return null;
    const base = encodeIds(tokenizer, prompt);
    return [...(model === 'gpt2' ? [GPT2_START] : []), ...base, ...generated.map((g) => g.piece.id)];
  }, [tokenizer, prompt, generated, model]);

  useEffect(() => {
    if (!ready || !ids || ids.length === 0) return;
    const id = ++request.current;
    const t = setTimeout(() => {
      engine.nextTokenLogits(model, ids).then((l) => id === request.current && setLogits(l));
    }, 150);
    return () => clearTimeout(t);
  }, [ready, ids, model]);

  const dist = useMemo(() => (logits ? distribution(logits, temperature, topP) : null), [logits, temperature, topP]);
  const context = useMemo(
    () => (tokenizer && ids ? ids.filter((id) => id !== GPT2_START).slice(-3).map((id) => pieceForId(tokenizer, id)) : []),
    [tokenizer, ids],
  );
  const generatedLabels = useMemo(() => {
    if (!tokenizer) return [];
    const promptTail = encodeIds(tokenizer, prompt).slice(-3).map((id) => pieceForId(tokenizer, id));
    return labelTokens([...promptTail, ...generated.map((g) => g.piece)]).slice(promptTail.length);
  }, [tokenizer, prompt, generated]);

  const append = (id: number) => {
    if (!tokenizer || !dist) return;
    setLogits(null);
    setGenerated((g) => [...g, { piece: pieceForId(tokenizer, id), p: dist.probs[id] }]);
  };

  // Auto mode: pick a token every time fresh logits arrive.
  useEffect(() => {
    if (!auto || !dist) return;
    if (generated.length >= 40) {
      setAuto(false);
      return;
    }
    const t = setTimeout(() => append(sample(dist.probs)), 250);
    return () => clearTimeout(t);
  }, [auto, dist]);

  const runSamples = async () => {
    if (!ids) return;
    setSampling(true);
    setSamples([]);
    for (let i = 0; i < 5; i++) {
      const steps = await engine.generate(model, { ids, maxNewTokens: 14, temperature, topP }, () => {});
      setSamples((s) => [...(s ?? []), steps.map((st) => st.text).join('')]);
    }
    setSampling(false);
  };

  if (!tokenizer) return <p className="muted">Loading tokenizer…</p>;

  return (
    <>
      <Examples
        items={EXAMPLES}
        onPick={(e) => {
          if (e.model && e.model !== model) return onSwitch(e.model, e.text);
          setPrompt(e.text);
          setGenerated([]);
          setSamples(null);
          setAuto(false);
        }}
      />
      <textarea
        className="input-big mono"
        rows={2}
        value={prompt}
        spellCheck={false}
        onChange={(e) => {
          setPrompt(e.target.value);
          setGenerated([]);
          setSamples(null);
        }}
      />
      {generated.length > 0 && (
        <div className="gen-text mono" aria-live="polite">
          <span className="gen-prompt">{prompt}</span>
          {generated.map((g, i) => (
            <span
              key={i}
              className={`gen-token hl-${i % HIGHLIGHTS}${generatedLabels[i]?.partial ? ' is-partial' : ''}`}
              title={[`Picked with p = ${(g.p * 100).toFixed(1)}%`, generatedLabels[i]?.note].filter(Boolean).join('. ')}
            >
              {generatedLabels[i]?.text}
            </span>
          ))}
          <span className="caret" />
        </div>
      )}

      <div className="gen-grid">
        <div>
          {dist ? <ProbBars bars={barsFor(dist, tokenizer, context)} onPick={append} /> : <p className="muted">Computing probabilities…</p>}
          <p className="muted small">
            Top 10 of {logits?.length.toLocaleString('en-US') ?? '…'} possible next tokens. Outline: the model's own
            probabilities. Filled: after temperature and top-p. Click a bar to choose that token yourself.
          </p>
        </div>
        <div>
          <Controls temperature={temperature} topP={topP} setTemperature={setTemperature} setTopP={setTopP} dist={dist} />
          <div className="button-row">
            <button type="button" className="primary" disabled={!dist || auto} onClick={() => dist && append(sample(dist.probs))}>
              Pick the next token
            </button>
            <button type="button" onClick={() => setAuto((a) => !a)}>
              {auto ? 'Stop' : 'Keep going'}
            </button>
            <button
              type="button"
              disabled={generated.length === 0}
              onClick={() => {
                setGenerated([]);
                setAuto(false);
              }}
            >
              Back to the prompt
            </button>
          </div>
        </div>
      </div>

      <section className="subsection">
        <h3>Same prompt, five answers</h3>
        <button type="button" disabled={sampling} onClick={runSamples}>
          {sampling ? 'Generating…' : `Generate 5 continuations at temperature ${temperature.toFixed(2)}`}
        </button>
        {samples && (
          <ol className="samples mono">
            {samples.map((s, i) => (
              <li key={i}>
                <span className="gen-prompt-dim">…</span>
                {s}
              </li>
            ))}
          </ol>
        )}
      </section>
    </>
  );
}
