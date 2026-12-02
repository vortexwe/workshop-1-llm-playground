// Byte-level BPE (GPT-2, GPT-4o, Qwen) stores each byte as a printable character.
// Reversing that map tells us which raw bytes a token holds, so a token that is
// only half of a UTF-8 character can be shown as bytes instead of "�".

const byteToChar: string[] = [];
const charToByte = new Map<string, number>();
(() => {
  const printable: number[] = [];
  for (let b = 33; b <= 126; b++) printable.push(b);
  for (let b = 161; b <= 172; b++) printable.push(b);
  for (let b = 174; b <= 255; b++) printable.push(b);
  let extra = 0;
  for (let b = 0; b < 256; b++) {
    const code = printable.includes(b) ? b : 256 + extra++;
    byteToChar[b] = String.fromCharCode(code);
    charToByte.set(byteToChar[b], b);
  }
})();

export interface TokenPiece {
  id: number;
  /** Display text, or null when the token is not a complete UTF-8 sequence. */
  text: string | null;
  bytes: number[];
}

const decoder = new TextDecoder('utf-8', { fatal: true });

export function tokenToBytes(token: string): number[] | null {
  const bytes: number[] = [];
  for (const ch of token) {
    const b = charToByte.get(ch);
    if (b === undefined) return null;
    bytes.push(b);
  }
  return bytes;
}

export function pieceFromToken(id: number, token: string, fallbackText: string): TokenPiece {
  const bytes = tokenToBytes(token);
  if (!bytes) return { id, text: fallbackText, bytes: [] };
  try {
    return { id, text: decoder.decode(new Uint8Array(bytes)), bytes };
  } catch {
    return { id, text: null, bytes };
  }
}

export function hex(bytes: number[]): string {
  return bytes.map((b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' ');
}

export type Segment =
  | { kind: 'token'; token: number; id: number; text: string }
  /** One character whose bytes belong to more than one token. */
  | { kind: 'split'; text: string; parts: { token: number; id: number; bytes: number[] }[] }
  /** Bytes that do not form a character yet, e.g. a lead byte whose continuation is still to come. */
  | { kind: 'incomplete'; token: number; id: number; bytes: number[] };

function utf8Length(lead: number): number {
  if (lead >> 5 === 0b110) return 2;
  if (lead >> 4 === 0b1110) return 3;
  if (lead >> 3 === 0b11110) return 4;
  return 1;
}

/** Re-joins the token bytes into characters, so a character cut by a token boundary is shown once. */
export function segment(pieces: TokenPiece[]): Segment[] {
  const encoder = new TextEncoder();
  const stream: { byte: number; token: number }[] = [];
  pieces.forEach((p, token) => {
    const bytes = p.bytes.length ? p.bytes : Array.from(encoder.encode(p.text ?? ''));
    for (const byte of bytes) stream.push({ byte, token });
  });

  const out: Segment[] = [];
  for (let i = 0; i < stream.length; ) {
    const char = stream.slice(i, i + Math.min(utf8Length(stream[i].byte), stream.length - i));
    i += char.length;
    const owners = [...new Set(char.map((c) => c.token))];
    let text: string;
    try {
      text = decoder.decode(Uint8Array.from(char, (c) => c.byte));
    } catch {
      for (const t of owners) {
        out.push({ kind: 'incomplete', token: t, id: pieces[t].id, bytes: char.filter((c) => c.token === t).map((c) => c.byte) });
      }
      continue;
    }
    const last = out.at(-1);
    if (owners.length > 1) {
      out.push({
        kind: 'split',
        text,
        parts: owners.map((t) => ({ token: t, id: pieces[t].id, bytes: char.filter((c) => c.token === t).map((c) => c.byte) })),
      });
    } else if (last?.kind === 'token' && last.token === owners[0]) {
      last.text += text;
    } else {
      out.push({ kind: 'token', token: owners[0], id: pieces[owners[0]].id, text });
    }
  }
  return out;
}

export interface TokenLabel {
  /** Raw text; a character cut between tokens appears in each of them with its part number: ž₁, ž₂. */
  text: string;
  partial: boolean;
  /** Explains the cut characters, for a tooltip. */
  note: string | null;
}

const SUBSCRIPT = '₀₁₂₃₄';

/** One label per token, for views that must show each token on its own (attention, candidate lists). */
export function labelTokens(pieces: TokenPiece[]): TokenLabel[] {
  const labels = pieces.map(() => ({ text: '', notes: [] as string[] }));
  for (const s of segment(pieces)) {
    if (s.kind === 'token') {
      labels[s.token].text += s.text;
    } else if (s.kind === 'split') {
      const bytes = s.parts.map((p) => hex(p.bytes)).join(' | ');
      s.parts.forEach((p, k) => {
        labels[p.token].text += s.text + SUBSCRIPT[k + 1];
        labels[p.token].notes.push(`part ${k + 1} of ${s.parts.length} of “${s.text}” (bytes ${bytes})`);
      });
    } else {
      labels[s.token].text += `${hex(s.bytes)}…`;
      labels[s.token].notes.push(`bytes ${hex(s.bytes)} start a character; the next token decides which one`);
    }
  }
  return labels.map((l) => ({ text: l.text, partial: l.notes.length > 0, note: l.notes.length ? l.notes.join('; ') : null }));
}

/** Label for a candidate next token, read together with the tokens before it. */
export function labelInContext(context: TokenPiece[], candidate: TokenPiece): TokenLabel {
  // A character is at most 4 bytes, so 3 earlier tokens always contain its start.
  return labelTokens([...context.slice(-3), candidate]).at(-1)!;
}

/** Make whitespace visible inside a token chip. */
export function visible(text: string): string {
  return text.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '→');
}
