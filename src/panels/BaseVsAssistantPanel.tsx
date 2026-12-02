import { useState } from 'react';
import { Examples, ModelGate, Slider, Toggle } from '../components/ui.tsx';
import { engine } from '../lib/client.ts';
import { encodeIds, useTokenizer } from '../lib/tokenizers.ts';

// Checked against both models: the first two show the difference best. Qwen's base model has seen
// plenty of Q&A text, so a plain factual question ("Capital") often gets answered by both.
const EXAMPLES = [
  { label: 'Lost keys', text: 'I lost my keys. Where should I look for them?' },
  { label: 'Resume', text: 'My name is Ana and I need help with my resume.' },
  { label: 'Poem', text: 'Write a two-line poem about Mondays.' },
  { label: 'Palačinke', text: 'Kako se prave palačinke?' },
  { label: 'Capital', text: 'What is the capital of France?' },
];

/** Shows a prompt with the chat template's special tokens marked. */
export function TemplateText({ text }: { text: string }) {
  const parts = text.split(/(<\|[a-z_]+\|>)/g);
  return (
    <pre className="template">
      {parts.map((p, i) =>
        /^<\|[a-z_]+\|>$/.test(p) ? (
          <span key={i} className="special">
            {p}
          </span>
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </pre>
  );
}

interface Side {
  received: string;
  output: string;
  done: boolean;
}

export function BaseVsAssistantPanel() {
  return (
    <ModelGate models={['qwenBase', 'qwenInstruct']} what="This panel">
      <Inner />
    </ModelGate>
  );
}

function Inner() {
  const tokenizer = useTokenizer('qwen');
  const [prompt, setPrompt] = useState(EXAMPLES[0].text);
  const [useSystem, setUseSystem] = useState(false);
  const [system, setSystem] = useState('You are a pirate. Answer every question like a pirate would.');
  const [baseGetsTemplate, setBaseGetsTemplate] = useState(false);
  const [temperature, setTemperature] = useState(0);
  const [base, setBase] = useState<Side | null>(null);
  const [chat, setChat] = useState<Side | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    if (!tokenizer || busy) return;
    setBusy(true);
    try {
      const messages = [...(useSystem ? [{ role: 'system', content: system }] : []), { role: 'user', content: prompt }];
      const templated = await engine.chatTemplate('qwenInstruct', messages);
      const baseInput = baseGetsTemplate ? templated : prompt;
      setBase({ received: baseInput, output: '', done: false });
      setChat({ received: templated, output: '', done: false });

      const sides = [
        { key: 'qwenBase' as const, input: baseInput, set: setBase },
        { key: 'qwenInstruct' as const, input: templated, set: setChat },
      ];
      for (const side of sides) {
        let out = '';
        await engine.generate(side.key, { ids: encodeIds(tokenizer, side.input), maxNewTokens: 70, temperature, topP: 1 }, (step) => {
          out += step.text;
          side.set({ received: side.input, output: out, done: false });
        });
        side.set({ received: side.input, output: out, done: true });
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel-body">
      <Examples items={EXAMPLES} onPick={(e) => setPrompt(e.text)} />
      <div className="composer">
        <input className="mono" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        <button type="button" className="primary" disabled={busy || !tokenizer} onClick={run}>
          {busy ? 'Generating…' : 'Send to both models'}
        </button>
      </div>
      <div className="row-controls">
        <Toggle label="Add a system prompt" checked={useSystem} onChange={setUseSystem} />
        <Toggle label="Give the base model the chat template too" checked={baseGetsTemplate} onChange={setBaseGetsTemplate} />
        <Slider label="Temperature" value={temperature} min={0} max={1.5} step={0.05} onChange={setTemperature} />
      </div>
      {useSystem && (
        <label className="field">
          <span>System prompt</span>
          <input value={system} onChange={(e) => setSystem(e.target.value)} />
        </label>
      )}

      <div className="versus">
        <SideView title="Base model" caption="Pretrained on web text only. Continues whatever it is given." side={base} />
        <SideView title="Instruct model" caption="Same base, then fine-tuned on conversations (SFT + RLHF)." side={chat} />
      </div>
    </div>
  );
}

function SideView({ title, caption, side }: { title: string; caption: string; side: Side | null }) {
  return (
    <section className="side">
      <h3>{title}</h3>
      <p className="muted small">{caption}</p>
      {side ? (
        <>
          <h4>What the model receives</h4>
          <TemplateText text={side.received} />
          <h4>What it writes next</h4>
          <TemplateText text={side.output + (side.done ? '' : '▍')} />
        </>
      ) : (
        <p className="muted">Send a prompt to compare.</p>
      )}
    </section>
  );
}
