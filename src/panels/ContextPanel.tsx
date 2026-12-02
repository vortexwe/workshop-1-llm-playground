import { useMemo, useRef, useState } from 'react';
import { Examples, ModelGate, Slider, Toggle } from '../components/ui.tsx';
import { engine } from '../lib/client.ts';
import { encodeIds, useTokenizer } from '../lib/tokenizers.ts';
import { TemplateText } from './BaseVsAssistantPanel.tsx';

type Role = 'system' | 'user' | 'assistant';
interface Msg {
  role: Role;
  content: string;
}

const SCENARIOS = [
  {
    label: 'Name said at the start',
    system: 'You are a helpful assistant. Keep every answer to two sentences.',
    memory: "The user's name is Sarah. She lost her keys this morning.",
    script: [
      'Hi! My name is Sarah. I lost my keys this morning and I am already late.',
      'Where do people usually lose their keys?',
      'Where should I look first?',
      'How do I stop losing them in the future?',
      'Is a key tracker worth buying?',
      'What is my name?',
    ],
  },
  {
    label: 'Rule in the system prompt',
    system: 'You are a helpful assistant. Always answer in French, never in English.',
    memory: 'The user prefers short answers in French.',
    script: [
      'What is a database index?',
      'Why do we write unit tests?',
      'What is a race condition?',
      'Explain recursion in simple words.',
      'What is a good name for a cat?',
    ],
  },
];

const DEFAULT_SYSTEM = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.';
const ANSWER_ROOM = 80;
const STORAGE_KEY = 'llm-playground:context-backup';

interface Backup {
  scenario: string;
  system: string;
  memory: string;
  useMemory: boolean;
  limit: number;
  pinSystem: boolean;
  messages: Msg[];
}

interface Segment {
  kind: Role | 'memory' | 'default' | 'room';
  tokens: number;
  index?: number;
  dropped?: boolean;
}

function render(m: Msg): string {
  return `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
}

/** Keep the newest messages that fit. The system prompt is the oldest, so unless pinned it goes first. */
function fit(msgTokens: number[], systemTokens: number, limit: number, pinSystem: boolean) {
  const budget = limit - ANSWER_ROOM - 3; // 3 = "<|im_start|>assistant\n"
  let used = pinSystem ? systemTokens : 0;
  let firstKept = msgTokens.length;
  for (let i = msgTokens.length - 1; i >= 0; i--) {
    if (used + msgTokens[i] > budget) break;
    used += msgTokens[i];
    firstKept = i;
  }
  const systemKept = pinSystem || (firstKept === 0 && used + systemTokens <= budget);
  if (systemKept && !pinSystem) used += systemTokens;
  return { firstKept, systemKept, used };
}

export function ContextPanel() {
  return (
    <ModelGate models={['qwenInstruct']} what="This panel">
      <ContextInner />
    </ModelGate>
  );
}

function ContextInner() {
  const tokenizer = useTokenizer('qwen');
  const [scenario, setScenario] = useState(SCENARIOS[0]);
  const [system, setSystem] = useState(SCENARIOS[0].system);
  const [memory, setMemory] = useState(SCENARIOS[0].memory);
  const [useMemory, setUseMemory] = useState(false);
  const [pinSystem, setPinSystem] = useState(false);
  const [limit, setLimit] = useState(320);
  const [messages, setMessages] = useState<Msg[]>([]);
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState<string | null>(null);
  const [replay, setReplay] = useState<Msg[] | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const systemFull = useMemory && memory.trim() ? `${system}\n\nNotes from earlier conversations:\n${memory}` : system;
  const count = (text: string) => (tokenizer ? encodeIds(tokenizer, text).length : 0);

  const plan = useMemo(() => {
    if (!tokenizer) return null;
    const sysTokens = count(render({ role: 'system', content: system }));
    const sysFullTokens = count(render({ role: 'system', content: systemFull }));
    const msgTokens = messages.map((m) => count(render(m)));
    const { firstKept, systemKept, used } = fit(msgTokens, sysFullTokens, limit, pinSystem);
    const defaultTokens = systemKept ? 0 : count(render({ role: 'system', content: DEFAULT_SYSTEM }));
    const kept: Msg[] = [...(systemKept ? [{ role: 'system' as Role, content: systemFull }] : []), ...messages.slice(firstKept)];
    return { sysTokens, memTokens: sysFullTokens - sysTokens, msgTokens, firstKept, systemKept, defaultTokens, kept, used };
  }, [tokenizer, messages, system, systemFull, limit, pinSystem]);

  if (!tokenizer || !plan) return <p className="muted">Loading tokenizer…</p>;

  const history: Segment[] = [
    { kind: 'system', tokens: plan.sysTokens, dropped: !plan.systemKept },
    ...(plan.memTokens > 0 ? [{ kind: 'memory' as const, tokens: plan.memTokens, dropped: !plan.systemKept }] : []),
    ...messages.map((m, i) => ({ kind: m.role, tokens: plan.msgTokens[i], index: i, dropped: i < plan.firstKept })),
  ];
  const sentSegments: Segment[] = [
    ...(plan.systemKept ? history.filter((s) => s.kind === 'system' || s.kind === 'memory') : [{ kind: 'default' as const, tokens: plan.defaultTokens }]),
    ...history.filter((s) => s.index !== undefined && !s.dropped),
    { kind: 'room', tokens: ANSWER_ROOM },
  ];
  const historyTotal = history.reduce((s, x) => s + x.tokens, 0);
  const scale = 100 / Math.max(historyTotal + ANSWER_ROOM, limit);
  const nextScripted = replay
    ? replay.find((m, i) => m.role === 'user' && i >= messages.length)?.content
    : scenario.script.find((s) => !messages.some((m) => m.role === 'user' && m.content === s));

  const send = async (text: string) => {
    if (!text.trim() || busy) return;
    const convo = [...messages, { role: 'user' as Role, content: text }];
    setMessages(convo);
    setDraft('');

    if (replay) {
      const answer = replay[convo.length];
      if (answer?.role === 'assistant') setMessages([...convo, answer]);
      return;
    }

    setBusy(true);
    try {
      const { firstKept, systemKept } = fit(
        convo.map((m) => count(render(m))),
        count(render({ role: 'system', content: systemFull })),
        limit,
        pinSystem,
      );
      const kept = [...(systemKept ? [{ role: 'system', content: systemFull }] : []), ...convo.slice(firstKept)];
      const prompt = await engine.chatTemplate('qwenInstruct', kept);
      setSent(prompt);
      const ids = encodeIds(tokenizer, prompt);
      let answer = '';
      setMessages([...convo, { role: 'assistant', content: '' }]);
      await engine.generate('qwenInstruct', { ids, maxNewTokens: ANSWER_ROOM, temperature: 0, topP: 1 }, (step) => {
        answer += step.text;
        setMessages([...convo, { role: 'assistant', content: answer.replace('<|im_end|>', '') }]);
      });
    } finally {
      setBusy(false);
    }
  };

  const reset = (s = scenario) => {
    setScenario(s);
    setSystem(s.system);
    setMemory(s.memory);
    setMessages([]);
    setSent(null);
    setReplay(null);
    setNotice(null);
  };

  const backup = (): Backup => ({ scenario: scenario.label, system, memory, useMemory, limit, pinSystem, messages });
  const restore = (b: Backup) => {
    const s = SCENARIOS.find((x) => x.label === b.scenario) ?? scenario;
    setScenario(s);
    setSystem(b.system);
    setMemory(b.memory);
    setUseMemory(b.useMemory);
    setLimit(b.limit);
    setPinSystem(b.pinSystem);
    setMessages([]);
    setSent(null);
    setReplay(b.messages);
    setNotice(`Replaying a saved run of ${b.messages.length} messages. "Send next" plays it back without the model.`);
  };

  return (
    <div className="panel-body">
      <Examples items={SCENARIOS} active={scenario.label} onPick={(s) => reset(s)} />

      <div className="context-setup">
        <label className="field">
          <span>System prompt</span>
          <textarea rows={2} value={system} onChange={(e) => setSystem(e.target.value)} />
        </label>
        <div className="context-knobs">
          <Slider label="Context window" value={limit} min={160} max={1024} step={16} onChange={setLimit} format={(v) => `${v} tokens`} />
          <Toggle label="Pin the system prompt" checked={pinSystem} onChange={setPinSystem} />
          <Toggle label="Add memory notes" checked={useMemory} onChange={setUseMemory} />
          {useMemory && (
            <label className="field">
              <span>Memory notes (inserted into the system prompt)</span>
              <textarea rows={2} value={memory} onChange={(e) => setMemory(e.target.value)} />
            </label>
          )}
        </div>
      </div>

      <section className="ctx-bars" aria-label="Context usage">
        <div className="ctx-row">
          <span className="ctx-label">Whole conversation: {historyTotal} tokens</span>
          <div className="ctx-track">
            {history.map((s, i) => (
              <span key={i} className={`seg seg-${s.kind}${s.dropped ? ' is-dropped' : ''}`} style={{ width: `${s.tokens * scale}%` }} title={`${s.kind}: ${s.tokens} tokens`} />
            ))}
          </div>
        </div>
        <div className="ctx-row">
          <span className="ctx-label">
            Sent to the model: {plan.used + plan.defaultTokens} of {limit} tokens
          </span>
          <div className="ctx-track">
            <div className="ctx-window" style={{ width: `${limit * scale}%` }}>
              {sentSegments.map((s, i) => (
                <span key={i} className={`seg seg-${s.kind}`} style={{ width: `${(s.tokens / limit) * 100}%` }} title={`${s.kind}: ${s.tokens} tokens`} />
              ))}
            </div>
          </div>
        </div>
        <ul className="legend">
          <li className="seg-system">system prompt</li>
          {plan.memTokens > 0 && <li className="seg-memory">memory notes</li>}
          <li className="seg-user">user</li>
          <li className="seg-assistant">assistant</li>
          <li className="seg-default">default system prompt added by the template</li>
          <li className="seg-room">room for the answer</li>
        </ul>
        {!plan.systemKept && (
          <p className="warn">
            The system prompt no longer fits. The chat template silently puts in its default one: “{DEFAULT_SYSTEM}”
          </p>
        )}
      </section>

      <ol className="transcript">
        {messages.map((m, i) => (
          <li key={i} className={`msg msg-${m.role}${i < plan.firstKept ? ' is-dropped' : ''}`}>
            <span className="msg-role">{m.role === 'user' ? 'You' : 'Model'}</span>
            <p>{m.content || '…'}</p>
            {i < plan.firstKept && <span className="msg-tag">no longer sent</span>}
          </li>
        ))}
      </ol>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send(draft);
        }}
      >
        <input value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Type a message" disabled={busy || !!replay} />
        <button type="submit" disabled={busy || !draft.trim()}>
          Send
        </button>
        <button type="button" className="primary" disabled={busy || !nextScripted} onClick={() => nextScripted && send(nextScripted)}>
          {nextScripted ? `Send next: “${nextScripted.length > 40 ? nextScripted.slice(0, 40) + '…' : nextScripted}”` : 'Script finished'}
        </button>
        <button type="button" onClick={() => reset()} disabled={busy}>
          Start over
        </button>
      </form>

      <div className="button-row small">
        <button
          type="button"
          className="link"
          disabled={messages.length === 0}
          onClick={() => {
            try {
              localStorage.setItem(STORAGE_KEY, JSON.stringify(backup()));
              setNotice('Saved this run as the backup in this browser.');
            } catch {
              setNotice('This browser blocked saving. Use Download instead.');
            }
          }}
        >
          Save as backup
        </button>
        <button
          type="button"
          className="link"
          onClick={() => {
            try {
              const raw = localStorage.getItem(STORAGE_KEY);
              if (raw) restore(JSON.parse(raw));
              else setNotice('No backup saved in this browser yet.');
            } catch {
              setNotice('Could not read the backup from this browser.');
            }
          }}
        >
          Replay backup
        </button>
        <button
          type="button"
          className="link"
          disabled={messages.length === 0}
          onClick={() => {
            const url = URL.createObjectURL(new Blob([JSON.stringify(backup(), null, 2)], { type: 'application/json' }));
            const a = document.createElement('a');
            a.href = url;
            a.download = 'context-window-run.json';
            a.click();
            URL.revokeObjectURL(url);
          }}
        >
          Download
        </button>
        <button type="button" className="link" onClick={() => fileRef.current?.click()}>
          Import
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="application/json"
          hidden
          onChange={async (e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            try {
              restore(JSON.parse(await file.text()));
            } catch {
              setNotice('That file is not a saved run.');
            }
            e.target.value = '';
          }}
        />
        {notice && <span className="muted">{notice}</span>}
      </div>

      {sent && (
        <details className="sent">
          <summary>What was actually sent for the last answer ({count(sent)} tokens)</summary>
          <TemplateText text={sent} />
        </details>
      )}
    </div>
  );
}
