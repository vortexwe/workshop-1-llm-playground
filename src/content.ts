export type TopicKey =
  | 'tokens'
  | 'embeddings'
  | 'attention'
  | 'generating'
  | 'context'
  | 'assistant'
  | 'hallucination';

export interface Topic {
  key: TopicKey;
  title: string;
  questions: string[];
  points: string[];
}

export const TOPICS: Topic[] = [
  {
    key: 'tokens',
    title: 'Tokenization',
    questions: [
      'What is a token? How are tokens produced?',
      'Why is the model bad at counting letters?',
      'Why does Serbian cost more than English?',
    ],
    points: [
      'Text is split into tokens by byte-pair encoding: frequent character sequences become one token.',
      'The model never sees letters, only token ids. "strawberry" is a few ids, not ten letters.',
      'Vocabularies are built mostly from English text, so other languages split into more, smaller pieces.',
    ],
  },
  {
    key: 'embeddings',
    title: 'Embeddings',
    questions: [
      'How does a token become numbers?',
      'Why are "king" and "queen" close to each other?',
      'What do 7B or 70B parameters mean?',
    ],
    points: [
      'Every token id looks up a row in the embedding table: a vector of a few hundred to a few thousand numbers.',
      'Words used in similar contexts end up close together. Distance is similarity of meaning.',
      'Those numbers are learned during training. A parameter is one learned number; 70B means 70 billion of them.',
    ],
  },
  {
    key: 'attention',
    title: 'Transformer and attention',
    questions: [
      'How does the model know which previous words matter for the next one?',
      'What is attention?',
    ],
    points: [
      'Attention: for each token, which earlier tokens do I look at while predicting what comes next?',
      'Each layer has several heads; each head learns its own pattern (previous word, pronoun to noun, copying).',
      'Tokens can only look back, never ahead. GPT-2 small has 12 layers × 12 heads and 124M parameters.',
    ],
  },
  {
    key: 'generating',
    title: 'Generating',
    questions: [
      'How is the answer produced, token by token?',
      'What do temperature and top-p do?',
      'Why does the same prompt give different answers?',
    ],
    points: [
      'The model outputs a probability for every token in its vocabulary. One is picked, appended, and the loop repeats.',
      'Temperature below 1 sharpens the distribution, above 1 flattens it. Zero always picks the top token.',
      'Top-p keeps only the most likely tokens whose probabilities add up to p, then picks among them.',
    ],
  },
  {
    key: 'context',
    title: 'Context window',
    questions: [
      'Does the model remember the conversation?',
      'What is actually sent every time?',
      'How does Claude "remember" and connect conversations then?',
    ],
    points: [
      'The model has no memory. The whole conversation is sent again with every message.',
      'When it no longer fits, the oldest part is cut, and with it whatever was said there.',
      '"Memory" is the app saving notes and inserting them into the context before your prompt. Same idea as RAG.',
    ],
  },
  {
    key: 'assistant',
    title: 'Base model → Assistant',
    questions: [
      'Why does a raw model just continue text?',
      'How does it become an assistant?',
      'What is a system prompt?',
    ],
    points: [
      'Pretraining on web text gives a model that continues documents, nothing more.',
      'Fine-tuning on conversations (SFT) and on human preferences (RLHF) turns it into an assistant.',
      'A chat is still one long text: a template with role markers. The system prompt is the first block of it.',
    ],
  },
  {
    key: 'hallucination',
    title: 'Hallucination',
    questions: [
      'Why does the model make things up with confidence?',
      'Is it a bug?',
      'When is the risk highest and how do we reduce it?',
    ],
    points: [
      'The model produces the most plausible continuation, not a checked fact. It has no built-in "I don\'t know".',
      'Risk is highest for specifics it rarely saw: names, numbers, dates, citations, anything after training.',
      'Give it sources (RAG, tool use) and verify the output.',
    ],
  },
];

// Checked on GPT-2 small: next token " them" 67%, " np" 57%, " much" 97%, " Washington" 37%,
// and a flat distribution for the story opening.
export const PIPELINE_EXAMPLES = [
  'Sarah lost her keys, so she asked John to help her find',
  'import numpy as',
  'Thank you very',
  'The first president of the United States was George',
  'Once upon a time, there was a',
];
