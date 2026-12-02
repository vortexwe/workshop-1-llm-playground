import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { PIPELINE_EXAMPLES, TOPICS, type TopicKey } from './content.ts';
import { Examples, ModelGate, Segmented } from './components/ui.tsx';
import { HIGHLIGHTS } from './components/tokens.tsx';
import { labelTokens } from './lib/bytes.ts';
import { engine, sizeMb, useEngineStatus } from './lib/client.ts';
import { MODEL_ORDER, MODELS } from './lib/models.ts';
import { tokenize, useTokenizer } from './lib/tokenizers.ts';
import { AttentionPanel } from './panels/AttentionPanel.tsx';
import { BaseVsAssistantPanel } from './panels/BaseVsAssistantPanel.tsx';
import { ContextPanel } from './panels/ContextPanel.tsx';
import { EmbeddingsPanel } from './panels/EmbeddingsPanel.tsx';
import { GeneratingPanel } from './panels/GeneratingPanel.tsx';
import { HallucinationPanel } from './panels/HallucinationPanel.tsx';
import { TokenizationPanel } from './panels/TokenizationPanel.tsx';

type Mode = 'focus' | 'pipeline';

const PANELS: Record<TopicKey, () => ReactNode> = {
  tokens: () => <TokenizationPanel />,
  embeddings: () => <EmbeddingsPanel />,
  attention: () => <AttentionPanel />,
  generating: () => <GeneratingPanel />,
  context: () => <ContextPanel />,
  assistant: () => <BaseVsAssistantPanel />,
  hallucination: () => <HallucinationPanel />,
};

function readHash(): { mode: Mode; topic: TopicKey } {
  const [mode, topic] = window.location.hash.replace('#', '').split('/');
  return {
    mode: mode === 'pipeline' ? 'pipeline' : 'focus',
    topic: TOPICS.some((t) => t.key === topic) ? (topic as TopicKey) : 'tokens',
  };
}

export function App() {
  const [{ mode, topic }, setRoute] = useState(readHash);
  useEffect(() => {
    window.location.hash = mode === 'pipeline' ? 'pipeline' : `focus/${topic}`;
  }, [mode, topic]);
  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  // Presenter keys: 1-7 jump to a topic, arrows step through them.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target instanceof Element ? e.target : null;
      if (el?.closest('input, textarea, select, [contenteditable]') || e.metaKey || e.ctrlKey || e.altKey) return;
      const i = TOPICS.findIndex((t) => t.key === topic);
      if (/^[1-7]$/.test(e.key)) setRoute({ mode: 'focus', topic: TOPICS[+e.key - 1].key });
      else if (e.key === 'ArrowRight' && mode === 'focus' && i < TOPICS.length - 1) setRoute({ mode, topic: TOPICS[i + 1].key });
      else if (e.key === 'ArrowLeft' && mode === 'focus' && i > 0) setRoute({ mode, topic: TOPICS[i - 1].key });
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mode, topic]);

  return (
    <div className="app">
      <header className="topbar">
        <Wordmark />
        <Segmented
          label="Mode"
          value={mode}
          onChange={(m) => setRoute({ mode: m, topic })}
          options={[
            { value: 'focus', label: 'One concept' },
            { value: 'pipeline', label: 'Whole pipeline' },
          ]}
        />
        <ModelStatus />
      </header>
      {mode === 'focus' ? <FocusView topic={topic} onTopic={(t) => setRoute({ mode, topic: t })} /> : <PipelineView />}
    </div>
  );
}

function Wordmark() {
  const tokenizer = useTokenizer('gpt2');
  const pieces = useMemo(() => (tokenizer ? labelTokens(tokenize(tokenizer, 'LLM Playground')) : null), [tokenizer]);
  return (
    <h1 className="wordmark" title={pieces ? `${pieces.length} GPT-2 tokens` : undefined}>
      {pieces
        ? pieces.map((p, i) => (
            <span key={i} className={`chip hl-${(i + 2) % HIGHLIGHTS}`}>
              {p.text}
            </span>
          ))
        : 'LLM Playground'}
    </h1>
  );
}

function ModelStatus() {
  const status = useEngineStatus();
  const idle = MODEL_ORDER.filter((k) => status.models[k].state === 'idle' || status.models[k].state === 'error');
  const remaining = idle.reduce((s, k) => s + sizeMb(k), 0);
  return (
    <div className="status">
      <ul className="status-models">
        {MODEL_ORDER.map((k) => {
          const s = status.models[k];
          const label =
            s.state === 'ready'
              ? 'ready'
              : s.state === 'loading'
                ? s.total > 0
                  ? `${Math.round((s.loaded / s.total) * 100)}%`
                  : 'starting'
                : s.state === 'error'
                  ? 'failed'
                  : `${sizeMb(k)} MB`;
          return (
            <li key={k} className={`status-${s.state}`} title={s.state === 'error' ? s.message : MODELS[k].role}>
              <span className="status-dot" />
              {MODELS[k].label} <span className="status-note">{label}</span>
            </li>
          );
        })}
      </ul>
      <span className="device" title="Where the models run">
        {status.device === null ? 'Checking GPU…' : status.device === 'webgpu' ? 'WebGPU' : 'CPU only (WASM), slower'}
      </span>
      {idle.length > 0 && (
        <button type="button" onClick={() => idle.forEach((k) => engine.load(k).catch(() => undefined))}>
          Load all ({(remaining / 1000).toFixed(1)} GB)
        </button>
      )}
    </div>
  );
}

function FocusView({ topic, onTopic }: { topic: TopicKey; onTopic(t: TopicKey): void }) {
  const t = TOPICS.find((x) => x.key === topic)!;
  return (
    <div className="focus">
      <nav className="rail" aria-label="Concepts, in the order a prompt meets them">
        <ol>
          {TOPICS.map((x, i) => (
            <li key={x.key}>
              <button type="button" className={x.key === topic ? 'is-current' : ''} onClick={() => onTopic(x.key)} aria-current={x.key === topic}>
                <span className="rail-num">{i + 1}</span>
                {x.title}
              </button>
            </li>
          ))}
        </ol>
        <p className="rail-hint">Keys 1–7 or ← → to switch</p>
      </nav>
      <main className="topic" key={topic}>
        <h2>{t.title}</h2>
        <ul className="questions">
          {t.questions.map((q) => (
            <li key={q}>{q}</li>
          ))}
        </ul>
        <details className="points">
          <summary>Key points</summary>
          <ul>
            {t.points.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </details>
        {PANELS[topic]()}
      </main>
    </div>
  );
}

const STAGES = [
  { title: 'Tokens', note: 'Text is cut into tokens, each one an id.' },
  { title: 'Embeddings', note: 'Each id becomes a vector. Similar meaning, nearby points.' },
  { title: 'Attention', note: 'Every token looks back at the earlier ones.' },
  { title: 'Next token', note: 'Probabilities for every possible next token. One gets picked and added.' },
];

function PipelineView() {
  const [text, setText] = useState(PIPELINE_EXAMPLES[0]);
  return (
    <main className="pipeline">
      <section className="pipe-intro">
        <label htmlFor="pipe-text">One prompt, every step. Everything below follows what you type.</label>
        <Examples items={PIPELINE_EXAMPLES.map((e) => ({ label: e.length > 34 ? e.slice(0, 34) + '…' : e, text: e }))} onPick={(e) => setText(e.text)} />
      </section>
      <div className="pipe-input">
        <textarea id="pipe-text" className="input-big mono" rows={1} value={text} spellCheck={false} onChange={(e) => setText(e.target.value)} />
      </div>
      <ModelGate models={['gpt2', 'minilm']} what="The pipeline">
        {STAGES.map((s, i) => (
          <section key={s.title} className="stage">
            <header className="stage-head">
              <span className="stage-num">{i + 1}</span>
              <h2>{s.title}</h2>
              <p>{s.note}</p>
            </header>
            {i === 0 && <TokenizationPanel pipelineText={text} />}
            {i === 1 && <EmbeddingsPanel pipelineText={text} />}
            {i === 2 && <AttentionPanel pipelineText={text} />}
            {i === 3 && <GeneratingPanel pipelineText={text} onAppend={(piece) => setText((t) => t + piece)} />}
          </section>
        ))}
      </ModelGate>
    </main>
  );
}
