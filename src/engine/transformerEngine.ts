import {
  EXTENDED_KNOWLEDGE_TOPICS,
  handleExtendedCodeSynthesis,
  solveExtendedMathAndConversions
} from './knowledgeBase.ts';

export interface TransformerArchitecture {
  modelName: string;
  architecture: string;
  layers: number;
  attentionHeads: number;
  kvHeads?: number;
  dModel: number;
  dFF: number;
  vocabSize: number;
  contextWindow: number;
  totalParams: number;
  knowledgeMode: string;
}

export type NasserMode = 'standard' | 'deep';

export type MemoryCategory = 'identity' | 'preference' | 'project' | 'fact';

export interface MemoryEntry {
  id: string;
  content: string;
  category: MemoryCategory;
  createdAt: number;
}

export interface MemoryUpdates {
  added: MemoryEntry[];
  removedIds: string[];
  updatedNote?: string;
}

export interface ChatHistoryTurn {
  sender: 'user' | 'ai';
  text: string;
  isNonsense?: boolean;
}

export interface TransformerInferenceMeta {
  tokensCount: number;
  contextTokensTotal: number;
  contextWindowMax: number;
  activeLayers: number;
  attentionFocus: string[];
  detectedIntent: string;
  thinkingMs: number;
  memoriesUsedCount?: number;
}

export interface TransformerResult {
  text: string;
  thinking: string;
  isNonsense: boolean;
  meta: TransformerInferenceMeta;
  memoryUpdates?: MemoryUpdates;
}

export const NASSER_ARCHITECTURE: TransformerArchitecture = {
  modelName: 'Nasser 1.0',
  architecture: 'Decoder-Only Transformer (98L · GQA 64Q/8KV · RMSNorm + RoPE + SwiGLU · Servidor Google)',
  layers: 98,
  attentionHeads: 64,
  kvHeads: 8,
  dModel: 8192,
  dFF: 34816,
  vocabSize: 131072,
  contextWindow: 131072,
  totalParams: 100799127552,
  knowledgeMode: 'Conhecimento Integrado + Memória'
};

interface RecognitionProfile {
  vibe: 'playful' | 'chill' | 'excited' | 'tired' | 'frustrated' | 'curious' | 'uncertain' | 'neutral';
  typoNormalized: boolean;
  ambiguityScore: number;
  confidence: number;
  addressedAlias?: string;
  commonSenseDomain?: string;
}

interface ContextState {
  turns: ChatHistoryTurn[];
  userTurns: ChatHistoryTurn[];
  aiTurns: ChatHistoryTurn[];
  lastUserText: string;
  lastAiText: string;
  userName: string | null;
  activeSubject: string | null;
  lastCodeTopic: string | null;
  memories: MemoryEntry[];
  relevantMemories: MemoryEntry[];
  attentionScores: Array<{ turnIndex: number; preview: string; weight: number }>;
}

export function tokenizeText(text: string): number[] {
  const clean = text.trim();
  if (!clean) return [];
  const rawTokens = clean.match(/[a-zA-ZÀ-ÿ0-9]+|[^\s\w]/g) || [];
  const ids: number[] = [];

  for (const tok of rawTokens) {
    const lower = tok.toLowerCase();
    for (let i = 0; i < lower.length; i += 4) {
      const piece = lower.slice(i, i + 4);
      let hash = 2166136261;
      for (let j = 0; j < piece.length; j++) {
        hash ^= piece.charCodeAt(j);
        hash = Math.imul(hash, 16777619);
      }
      ids.push(Math.abs(hash) % NASSER_ARCHITECTURE.vocabSize);
    }
  }
  return ids;
}

function normalizeStr(s: string): string {
  return s
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim();
}

const SLANG_AND_TYPO_MAP: Record<string, string> = {
  vc: 'voce',
  vcs: 'voces',
  pq: 'porque',
  oq: 'o que',
  oke: 'o que',
  tb: 'tambem',
  tbm: 'tambem',
  blz: 'beleza',
  vlw: 'valeu',
  obg: 'obrigado',
  obgd: 'obrigado',
  pfv: 'por favor',
  pfvr: 'por favor',
  pf: 'por favor',
  mto: 'muito',
  mt: 'muito',
  kd: 'cade',
  td: 'tudo',
  q: 'que',
  eh: 'e',
  naum: 'nao',
  nn: 'nao',
  n: 'nao',
  ss: 'sim',
  codgo: 'codigo',
  codgio: 'codigo',
  pyton: 'python',
  phyton: 'python',
  javascrip: 'javascript',
  javascritp: 'javascript',
  typescrip: 'typescript',
  htm: 'html',
  trasnformer: 'transformer',
  tranformer: 'transformer',
  compuador: 'computador',
  pc: 'computador',
  pfr: 'por favor',
  msm: 'mesmo',
  pdc: 'pode crer',
  flw: 'falou',
  sdds: 'saudades',
  vdd: 'verdade',
  axa: 'acha',
  axar: 'achar',
  ctz: 'certeza',
  hj: 'hoje',
  agg: 'agora',
  agr: 'agora',
  msg: 'mensagem',
  net: 'internet',
  zap: 'whatsapp'
};

function expandTyposAndSlang(normText: string): string {
  return normText
    .split(/\s+/)
    .map((word) => {
      const stripped = word.replace(/[^a-z0-9]/g, '');
      const punct = word.slice(stripped.length);
      if (SLANG_AND_TYPO_MAP[stripped]) {
        return SLANG_AND_TYPO_MAP[stripped] + punct;
      }
      return word;
    })
    .join(' ');
}

const EMBED_STOPWORDS = new Set([
  'o', 'a', 'os', 'as', 'um', 'uma', 'uns', 'umas', 'de', 'do', 'da', 'dos', 'das',
  'em', 'no', 'na', 'nos', 'nas', 'por', 'para', 'pra', 'com', 'sem', 'que', 'e',
  'ou', 'mas', 'se', 'como', 'qual', 'quais', 'quem', 'onde', 'quando', 'porque',
  'me', 'te', 'se', 'lhe', 'eu', 'tu', 'ele', 'ela', 'voce', 'voces', 'meu', 'minha',
  'seu', 'sua', 'isso', 'isto', 'aqui', 'ser', 'estar', 'ter', 'foi', 'sao', 'esta',
  'the', 'is', 'are', 'a', 'an', 'of', 'in', 'on', 'to', 'for', 'with', 'what', 'how', 'why'
]);

function embedText(text: string): Float64Array {
  const dim = 64;
  const vec = new Float64Array(dim);
  const norm = normalizeStr(text);
  const allWords = norm.match(/[a-z0-9]+/g) || [];
  const filtered = allWords.filter((w) => !EMBED_STOPWORDS.has(w));
  const words = filtered.length > 0 ? filtered : allWords;

  for (const w of words) {
    let h = 5381;
    for (let i = 0; i < w.length; i++) {
      h = (h * 33) ^ w.charCodeAt(i);
    }
    vec[Math.abs(h) % dim] += 2.0;

    const padded = `_${w}_`;
    for (let i = 0; i <= padded.length - 3; i++) {
      const tri = padded.slice(i, i + 3);
      let th = 2166136261;
      for (let j = 0; j < tri.length; j++) {
        th ^= tri.charCodeAt(j);
        th = Math.imul(th, 16777619);
      }
      const idx = Math.abs(th) % dim;
      const sign = (th & 1) === 0 ? 1 : -1;
      vec[idx] += sign * 0.8;
    }
  }

  let mag = 0;
  for (let i = 0; i < dim; i++) mag += vec[i] * vec[i];
  mag = Math.sqrt(mag) || 1;
  for (let i = 0; i < dim; i++) vec[i] /= mag;
  return vec;
}

function cosineSimilarity(a: Float64Array, b: Float64Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

const KNOWN_SHORT_AND_REACTION_WORDS = new Set([
  'oi', 'ola', 'sim', 'nao', 'que', 'com', 'por', 'para', 'pra', 'como', 'onde',
  'quem', 'qual', 'seu', 'sua', 'meu', 'minha', 'bom', 'dia', 'boa', 'tarde',
  'noite', 'tudo', 'bem', 'faz', 'fez', 'ver', 'vai', 'vou', 'uma', 'uns',
  'das', 'dos', 'nos', 'nas', 'aos', 'tem', 'sao', 'ser', 'ter', 'foi', 'era',
  'mas', 'nem', 'ou', 'e', 'a', 'o', 'as', 'os', 'de', 'da', 'do', 'em', 'no',
  'na', 'um', 'eu', 'tu', 'ele', 'ela', 'hi', 'hey', 'ok', 'yes', 'why',
  'how', 'who', 'what', 'the', 'and', 'for', 'you', 'are', 'can', 'js', 'go',
  'py', 'c', 'ts', 'sql', 'api', 'ia', 'ai', 'css', 'dom', 'git', 'app', 'web',
  'dev', 'bug', 'fix', 'use', 'run', 'try', 'php', 'cpp', 'eae', 'opa', 'wow',
  'uau', 'top', 'mds', 'ue', 'aff', 'oxe', 'hmm', 'hm', 'ah', 'oh',
  'vcs', 'pq', 'tb', 'tbm', 'vc', 'blz', 'vlw', 'obg', 'pc', 'ram', 'cpu',
  'gpu', 'ssd', 'fps', 'lol', 'gg', 'bro', 'cara', 'mano', 'show', 'nice',
  'cool', 'good', 'bad', 'sad', 'rip', 'omg', 'oq',
  'sei', 'la', 'to', 'ta', 'ja', 'sou', 'estou', 'dar', 'ler', 'ir', 'vir',
  'ate', 'sem', 'sob', 'mal', 'fim', 'vez', 'mes', 'ano', 'sol', 'mar', 'ceu',
  'paz', 'luz', 'voz', 'dor', 'fe', 'so', 'se', 'me', 'te', 'lhe', 'nos',
  'tao', 'mto', 'mt', 'kd', 'td', 'nn', 'ss', 'eh', 'uai', 'eita', 'puts',
  'vish', 'tmj', 'pfv', 'pfvr', 'pf', 'idk', 'meh', 'sim', 'não', 'ceu', 'lua',
  'mar', 'haha', 'hahaha', 'hehe', 'kkkk', 'rsrs', 'lmao', 'slk', 'vixi', 'vdd', 'hj',
  'use', 'usa', 'tokens', 'token', 'texto', 'longo', 'curto', 'bom', 'boa', 'ideia',
  'dica', 'dicas', 'plano', 'quiz', 'site', 'jogo', 'llm', 'bpe', 'tpu', 'ux', 'ui',
  'mvp', 'roi', 'dna', 'sol', 'gelo', 'ovo', 'kg', 'km', 'gb', 'tb', 'mb', 'pix', 'cpf'
]);

/**
 * Detects genuinely random words / gibberish / keyboard smashes while preserving
 * real chat reactions, laughter, and short Portuguese phrases.
 */
export function detectRandomInput(text: string): string | null {
  const clean = text.trim();
  if (!clean) return null;
  const lower = clean.toLowerCase();

  const isLaughter =
    /^(?:ha){2,}h?$/i.test(clean) ||
    /^(?:he){2,}h?$/i.test(clean) ||
    /^(?:hi){2,}h?$/i.test(clean) ||
    /^(?:hua)+h?$/i.test(clean) ||
    /^(?:rs){2,}$/i.test(clean) ||
    /^k{2,}$/i.test(clean);

  // 1. Stuck key / repeated characters (ignoring laughter like kkkkk)
  const repeatMatch = !isLaughter ? clean.match(/(.)\1{4,}/) : null;
  if (repeatMatch) {
    return `O que está acontecendo aí? O caractere "${repeatMatch[1]}" foi repetido várias vezes seguidas. Uma tecla travou ou você está testando minha entrada?`;
  }

  // 2. Keyboard smash (QWERTY rows & numeric sequences)
  const rows = ['qwertyuiop', 'asdfghjklç', 'zxcvbnm', '1234567890'];
  for (const row of rows) {
    for (let i = 0; i <= row.length - 4; i++) {
      const seq = row.slice(i, i + 4);
      const rev = seq.split('').reverse().join('');
      if (lower.includes(seq) || lower.includes(rev)) {
        return `O que está acontecendo? Detectei uma sequência aleatória de teclas ("${seq}"). Parece que seus dedos deslizaram no teclado — tudo certo por aí?`;
      }
    }
  }

  // 3. Symbols / punctuation only
  if (/^[^a-zA-ZÀ-ÿ0-9]+$/.test(clean)) {
    return `O que está acontecendo? Você enviou apenas símbolos ("${clean}") sem nenhuma palavra. Quer me contar o que houve?`;
  }

  // 4. Unpronounceable gibberish tokens
  const tokens = lower.split(/\s+/).filter(Boolean);
  const gibberishTokens = tokens.filter((token) => {
    const letters = token.replace(/[^a-zà-ÿ]/g, '');
    if (letters.length < 5) return false;
    const vowels = (letters.match(/[aeiouáéíóúâêîôûãõ]/g) || []).length;
    const ratio = vowels / letters.length;
    const longConsonants = /[bcdfghjklmnpqrstvwxyz]{5,}/.test(letters);
    const longVowels = /[aeiouáéíóúâêîôûãõ]{5,}/.test(letters);
    return ratio < 0.15 || longConsonants || longVowels;
  });

  if (gibberishTokens.length > 0) {
    return `O que está acontecendo? Li "${clean}" e encontrei sequências de letras sem sentido claro (${gibberishTokens.slice(0, 3).join(', ')}). Você digitou de forma aleatória ou esbarrou no teclado?`;
  }

  // 5. Chaotic case switching
  const switches = (clean.match(/[a-z][A-Z]|[A-Z][a-z]/g) || []).length;
  if (clean.length >= 6 && switches >= 4) {
    return `O que está acontecendo? Você alternou maiúsculas e minúsculas de forma irregular ("${clean}"). O Caps Lock travou ou você está fazendo um teste?`;
  }

  // 6. Short random disconnected syllables
  if (
    tokens.length >= 2 &&
    tokens.every((t) => {
      const cleaned = normalizeStr(t).replace(/[^a-z0-9]/g, '');
      return cleaned.length > 0 && cleaned.length <= 3 && !KNOWN_SHORT_AND_REACTION_WORDS.has(cleaned);
    })
  ) {
    return `O que está acontecendo? Você enviou várias sílabas soltas ("${clean}") que não formam uma frase reconhecível. Pode me explicar o que queria dizer?`;
  }

  // 7. Random unrelated word salad (4–10 unpunctuated words with no grammar/intent)
  const grammarAndIntent = new Set([
    'o', 'a', 'os', 'as', 'um', 'uma', 'de', 'do', 'da', 'dos', 'das', 'em', 'no', 'na',
    'por', 'para', 'pra', 'com', 'sem', 'que', 'e', 'ou', 'mas', 'se', 'como', 'quando',
    'onde', 'porque', 'sao', 'esta', 'estao', 'foi', 'ser', 'ter', 'fazer', 'faz', 'cria',
    'crie', 'gera', 'gere', 'explica', 'explique', 'codigo', 'python', 'html', 'css',
    'javascript', 'react', 'typescript', 'golang', 'sql', 'node', 'java', 'calcula',
    'calcule', 'traduz', 'traduza', 'escreve', 'escreva', 'resume', 'resuma', 'me', 'te',
    'nos', 'isso', 'isto', 'meu', 'seu', 'qual', 'quem', 'quero', 'preciso', 'ajuda',
    'ajudar', 'diferenca', 'entre', 'sobre', 'melhor', 'funciona', 'faca', 'lista',
    'tarefas', 'calculadora', 'jogo', 'site', 'pagina', 'funcao', 'classe', 'gosto',
    'amo', 'tenho', 'estou', 'travando', 'lento', 'erro', 'problema', 'voce', 'voces',
    'eu', 'nao', 'sim', 'sei', 'sabe', 'acho', 'penso', 'hoje', 'ontem', 'amanha',
    'agora', 'depois', 'antes', 'sempre', 'nunca', 'nada', 'tudo', 'algo', 'alguem',
    'ninguem', 'muito', 'pouco', 'mais', 'menos', 'bem', 'mal', 'bom', 'ruim', 'legal',
    'chato', 'dificil', 'facil', 'falar', 'dizer', 'testar', 'pensar', 'tentar',
    'esperar', 'dormir', 'comer', 'trabalhar', 'estudar', 'jogar', 'mente', 'ideia',
    'to', 'ta', 'vou', 'vai', 'era', 'foi', 'ficar', 'fico', 'calma', 'espera',
    'da', 'exemplo', 'simples', 'topicos', 'tabela', 'passo', 'diferente', 'lembra',
    'lembre', 'guarda', 'memoriza', 'esquece', 'memoria', 'moro', 'trabalho', 'amo',
    'use', 'usa', 'usar', 'muitos', 'poucos', 'tokens', 'token', 'texto', 'longo',
    'grande', 'gigante', 'curto', 'detalhado', 'completo', 'profundo', 'dica', 'dicas',
    'ideias', 'plano', 'roteiro', 'checklist', 'redacao', 'email', 'quiz', 'compare',
    'comparar', 'pros', 'contras', 'vantagens', 'desvantagens', 'converte', 'converter',
    'rust', 'cpp', 'bash', 'linux', 'docker', 'git', 'cloud', 'nuvem', 'cors', 'jwt',
    'dns', 'http', 'https', 'vram', 'tpu', 'cuda', 'quantica', 'entropia', 'estatistica',
    'calculo', 'derivada', 'integral', 'estoicismo', 'enem', 'curriculo', 'entrevista',
    'the', 'is', 'are', 'in', 'on', 'to', 'for', 'with', 'of', 'and', 'how', 'what',
    'why', 'create', 'make', 'write', 'explain', 'code', 'build', 'help', 'know', 'dont'
  ]);

  const normalizedTokens = tokens.map((t) => normalizeStr(t).replace(/[^a-z0-9]/g, '')).filter(Boolean);
  if (
    normalizedTokens.length >= 4 &&
    normalizedTokens.length <= 10 &&
    !normalizedTokens.some((t) => grammarAndIntent.has(t)) &&
    !clean.includes('?') &&
    !clean.includes('.') &&
    !/[0-9+\-*/=]/.test(clean)
  ) {
    return `O que está acontecendo? Você enviou várias palavras soltas e sem conexão ("${clean}"). Está testando palavras aleatórias ou queria pedir algo específico?`;
  }

  return null;
}

function detectCommonSenseDomain(normExpanded: string): string | undefined {
  if (/\b(peso|pesa mais|quilo|kg|grama|gramas|cabe dentro|caber|maior que|menor que|mais pesado)\b/.test(normExpanded)) {
    return 'escala e massa';
  }
  if (/\b(tomada|molhado|molhada|choque|microondas|micro-ondas|agua sanitaria|cloro|vinagre|sol direto|fogo|queima)\b/.test(normExpanded)) {
    return 'segurança prática';
  }
  if (/\b(gelo|ferver|ferve|evapora|congela|derrete|quebra|vidro|peneira|escuro|boia|afunda|flutua|gravidade)\b/.test(normExpanded)) {
    return 'física cotidiana';
  }
  if (/\b(segunda|terca|quarta|quinta|sexta|sabado|domingo|ontem|amanha|depois de amanha|bissexto|quantas horas|quantos dias|mes tem 28)\b/.test(normExpanded)) {
    return 'raciocínio temporal';
  }
  if (/\b(ultrapassar|segundo colocado|sobreviventes|maquinas levam|arca de noe|moises|pai de maria|galo bota|trem eletrico)\b/.test(normExpanded)) {
    return 'lógica e pegadinha';
  }
  if (/\b(geladeira aberta|dormir|beber agua|roupa escura|chuva sem guarda|gastar mais do que ganha)\b/.test(normExpanded)) {
    return 'vida cotidiana';
  }
  return undefined;
}

/**
 * Hyper-Advanced Recognition Layer: evaluates vibe, normalization, ambiguity, identity vocatives & common sense domain.
 */
function analyzeRecognitionProfile(
  clean: string,
  normRaw: string,
  normExpanded: string,
  addressedAlias?: string
): RecognitionProfile {
  const typoNormalized = normRaw !== normExpanded;
  let vibe: RecognitionProfile['vibe'] = 'neutral';

  if (
    /^(?:(?:ha){1,8}h?|(?:he){2,8}h?|(?:hua){1,6}h?|(?:rs){2,8}|k{2,20}|lol|lmao|huehue+)[!?.]*$/.test(
      normExpanded
    )
  ) {
    vibe = 'playful';
  } else if (/^(wow|uau|nossa|caramba|incrivel|demais|massa|top|show|legal|dahora|irado|insano|brabo|nice|cool)[!.]*$/.test(normExpanded)) {
    vibe = 'excited';
  } else if (/\b(cansado|cansada|exausto|exausta|com sono|sem energia)\b/.test(normExpanded)) {
    vibe = 'tired';
  } else if (/\b(erro|bug|nao funciona|quebrou|travou|droga|saco|raiva)\b/.test(normExpanded)) {
    vibe = 'frustrated';
  } else if (/^(nao sei|sei la|sem ideia|nada em mente)/.test(normExpanded)) {
    vibe = 'uncertain';
  } else if (/^(e ai|eae|suave|de boa|to de bobeira|qual a boa)[!?]*$/.test(normExpanded)) {
    vibe = 'chill';
  } else if (clean.includes('?') || /^(o que|como|por que|qual|quem|onde)/.test(normExpanded)) {
    vibe = 'curious';
  }

  const commonSenseDomain = detectCommonSenseDomain(normExpanded);
  const wordCount = normExpanded.split(/\s+/).filter(Boolean).length;
  const ambiguityScore =
    addressedAlias || commonSenseDomain
      ? 0.14
      : wordCount <= 2 && !clean.includes('?')
      ? 0.82
      : wordCount <= 4
      ? 0.35
      : 0.12;
  const confidence = Number((0.96 - ambiguityScore * 0.18).toFixed(2));

  return { vibe, typoNormalized, ambiguityScore, confidence, addressedAlias, commonSenseDomain };
}

/**
 * ChatGPT-style Persistent Memory Manager:
 * extracts durable user facts across sessions, retrieves relevant memories, and handles forget/list commands.
 */
function processPersistentMemory(
  clean: string,
  normExpanded: string,
  existingMemories: MemoryEntry[]
): {
  memoryUpdates: MemoryUpdates;
  nextMemories: MemoryEntry[];
  directReply?: { intent: string; reply: string };
} {
  const added: MemoryEntry[] = [];
  const removedIds: string[] = [];

  const makeMem = (content: string, category: MemoryCategory): MemoryEntry => ({
    id: `mem_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    content: content.trim(),
    category,
    createdAt: Date.now()
  });

  const addIfNew = (content: string, category: MemoryCategory) => {
    const normNew = normalizeStr(content);
    const duplicate = existingMemories.some((m) => normalizeStr(m.content) === normNew);
    const alreadyAdded = added.some((m) => normalizeStr(m.content) === normNew);
    if (!duplicate && !alreadyAdded) {
      added.push(makeMem(content, category));
    }
  };

  // 1. Check explicit memory clear / forget commands
  if (/^(limpa|limpar|apaga|apagar|reseta|resetar)\s+(toda\s+)?(a\s+)?(sua\s+)?memoria[!.]*$/.test(normExpanded)) {
    return {
      memoryUpdates: {
        added: [],
        removedIds: existingMemories.map((m) => m.id),
        updatedNote: existingMemories.length > 0 ? 'Memória limpa' : undefined
      },
      nextMemories: [],
      directReply: {
        intent: 'memory_cleared',
        reply: `Pronto — apaguei todas as memórias salvas sobre você. A partir de agora começo do zero!`
      }
    };
  }

  const forgetMatch = normExpanded.match(/^(?:esquece|esqueca|apaga|remove|delet[ae])\s+(?:a memoria\s+)?(?:sobre\s+|que\s+|de\s+)?(.+)/);
  if (forgetMatch) {
    const target = forgetMatch[1].replace(/[.!?]+$/, '').trim();
    const isTechnicalTarget = /\b(arquivo|linha|pasta|tabela|banco|coluna|elemento|codigo)\b/.test(target);
    const matched = existingMemories.filter((m) => normalizeStr(m.content).includes(target));
    if (matched.length > 0) {
      for (const m of matched) removedIds.push(m.id);
      const remaining = existingMemories.filter((m) => !removedIds.includes(m.id));
      return {
        memoryUpdates: {
          added: [],
          removedIds,
          updatedNote: `Memória atualizada (${matched.length} item removido)`
        },
        nextMemories: remaining,
        directReply: {
          intent: 'memory_forgotten',
          reply: `Certo — removi da minha memória o registro sobre **${target}** (${matched.map((m) => `"${m.content}"`).join(', ')}).`
        }
      };
    }
    if (!isTechnicalTarget) {
      return {
        memoryUpdates: { added: [], removedIds: [] },
        nextMemories: existingMemories,
        directReply: {
          intent: 'memory_forget_not_found',
          reply: `Procurei nas minhas memórias persistentes, mas não encontrei nenhum registro sobre **"${target}"** para apagar.`
        }
      };
    }
  }

  // 2. Check explicit memory recall query ("o que voce lembra sobre mim?", "minha memoria")
  if (
    /\b(o que voce lembra sobre mim|o que sabe sobre mim|quais memorias|ver memoria|minha memoria|o que voce guardou)\b/.test(
      normExpanded
    )
  ) {
    if (existingMemories.length === 0) {
      return {
        memoryUpdates: { added: [], removedIds: [] },
        nextMemories: existingMemories,
        directReply: {
          intent: 'memory_inspect_empty',
          reply: `Por enquanto não tenho nenhuma memória salva sobre você. Conforme conversarmos — ou se você disser algo como *"lembra que eu gosto de Python"* ou *"meu nome é..."* — eu vou guardar automaticamente entre conversas!`
        }
      };
    }
    const list = existingMemories.map((m, idx) => `${idx + 1}. ${m.content}`).join('\n');
    return {
      memoryUpdates: { added: [], removedIds: [] },
      nextMemories: existingMemories,
      directReply: {
        intent: 'memory_inspect',
        reply: `Aqui está o que eu lembro sobre você nas minhas memórias persistentes:\n\n${list}\n\nSe quiser remover alguma, é só dizer *"esquece [assunto]"* ou gerenciar no painel de Memória.`
      }
    };
  }

  // 3. Explicit "lembra que..." / "guarde que..." / "memoriza que..."
  const explicitMemMatch = clean.match(
    /^(?:lembra|lembre|guarda|guarde|memoriza|memorize|anota|anote)(?:\s+(?:disso|a[ií]|que))?\s*:?\s*(.+)/i
  );
  if (explicitMemMatch) {
    const fact = explicitMemMatch[1].replace(/^(que|de que)\s+/i, '').replace(/[.!?]+$/, '').trim();
    if (fact.length >= 3 && !/^(do meu nome|do que eu disse)$/i.test(normalizeStr(fact))) {
      addIfNew(fact.charAt(0).toUpperCase() + fact.slice(1), 'fact');
      const nextMemories = [...existingMemories, ...added];
      return {
        memoryUpdates: {
          added,
          removedIds: [],
          updatedNote: added.length > 0 ? 'Memória atualizada' : undefined
        },
        nextMemories,
        directReply: {
          intent: 'memory_saved_explicit',
          reply: `Combinado — guardei isso na minha memória permanente: **"${fact}"**. Vou lembrar disso mesmo em outras conversas!`
        }
      };
    }
  }

  // 4. Automatic multi-clause memory extraction (ChatGPT-style)
  const clauses = clean
    .split(/\s*[,;.]\s*|\s+(?:e|mas)\s+(?=(?:eu|tamb[eé]m|moro|vivo|trabalho|prefiro|gosto|adoro|amo|curto|sou|estou|tenho)\b)/i)
    .map((c) => c.trim())
    .filter(Boolean);

  for (const clause of clauses) {
    // Name
    const nameMatch = clause.match(
      /(?:meu nome [eé]|me chamo|pode me chamar de)\s+([A-ZÀ-Ÿa-zà-ÿ]+(?:\s+(?!(?:e|eu|mas|que|com|prefiro|gosto|moro|trabalho|sou|estou|tenho)\b)[A-ZÀ-Ÿa-zà-ÿ]+)?)/i
    );
    if (nameMatch) {
      addIfNew(`Nome do usuário: ${nameMatch[1].trim()}`, 'identity');
    }

    // Preferences ("eu gosto de X", "prefiro X", "adoro X")
    const prefMatch = clause.match(/^(?:eu\s+)?(?:gosto muito de|gosto de|adoro|amo|prefiro|curto)\s+(.+)/i);
    if (prefMatch && prefMatch[1].length <= 80) {
      const subj = prefMatch[1].replace(/[.!?]+$/, '').trim();
      if (!/^(voce|disso|isso|assim)$/i.test(normalizeStr(subj))) {
        addIfNew(`Gosta/prefere: ${subj}`, 'preference');
      }
    }

    // Location / Role / Ongoing project ("moro em...", "trabalho com...", "sou dev...", "estou criando...")
    const roleLocMatch = clause.match(
      /^(?:eu\s+)?(?:moro em|vivo em|trabalho com|trabalho como|sou estudante de|sou programador|sou dev|estou criando|estou desenvolvendo|estou fazendo um)\s+(.+)/i
    );
    if (roleLocMatch && roleLocMatch[1].length <= 90) {
      addIfNew(clause.replace(/[.!?]+$/, '').trim(), 'project');
    }
  }

  const nextMemories = [...existingMemories, ...added];
  const hasSeparateTask =
    clean.includes('?') ||
    /\b(cria|crie|gera|gere|escreva|faca|calcula|calcule|explica|explique|mostra|mostre|como|qual|quem|onde|porque|ajuda|ajudar)\b/.test(
      normExpanded
    );

  let directReply: { intent: string; reply: string } | undefined;
  if (added.length > 0 && !hasSeparateTask) {
    const summaryList = added.map((m) => `- ${m.content}`).join('\n');
    const nameItem = added.find((m) => m.category === 'identity' && m.content.startsWith('Nome do usuário:'));
    const extractedName = nameItem ? nameItem.content.replace('Nome do usuário:', '').trim() : null;
    directReply = {
      intent: 'memory_auto_saved',
      reply: `${extractedName ? `Prazer, **${extractedName}**!` : 'Anotado!'} Guardei isso automaticamente na minha memória persistente:\n\n${summaryList}\n\nVou usar essas referências inclusive quando você abrir novas conversas. Como posso te ajudar hoje?`
    };
  }

  return {
    memoryUpdates: {
      added,
      removedIds,
      updatedNote: added.length > 0 ? 'Memória atualizada' : undefined
    },
    nextMemories,
    directReply
  };
}

/**
 * Builds ChatGPT-style multi-turn Context Window + Cross-Session Memory integration.
 */
function buildContextState(
  currentQuery: string,
  history: ChatHistoryTurn[],
  memories: MemoryEntry[]
): ContextState {
  const turns = history.slice(-64);
  const userTurns = turns.filter((t) => t.sender === 'user');
  const aiTurns = turns.filter((t) => t.sender === 'ai' && !t.isNonsense);

  const lastUserText = userTurns[userTurns.length - 1]?.text || '';
  const lastAiText = aiTurns[aiTurns.length - 1]?.text || '';

  let userName: string | null = null;
  for (let i = userTurns.length - 1; i >= 0; i--) {
    const m = userTurns[i].text.match(
      /(?:meu nome [eé]|me chamo|pode me chamar de|sou o|sou a)\s+([A-ZÀ-Ÿa-zà-ÿ]+(?:\s+(?!(?:e|eu|mas|que|com|prefiro|gosto|moro|trabalho|sou|estou|tenho)\b)[A-ZÀ-Ÿa-zà-ÿ]+)?)/i
    );
    if (m) {
      userName = m[1].trim();
      break;
    }
  }
  if (!userName) {
    const idMem = [...memories].reverse().find((m) => m.category === 'identity' && m.content.startsWith('Nome do usuário:'));
    if (idMem) {
      userName = idMem.content.replace('Nome do usuário:', '').trim();
    }
  }

  let activeSubject: string | null = null;
  let lastCodeTopic: string | null = null;

  for (let i = userTurns.length - 1; i >= 0; i--) {
    const normU = expandTyposAndSlang(normalizeStr(userTurns[i].text));
    if (!lastCodeTopic && /\b(calculadora|fibonacci|fatorial|primo|primos|cobrinha|snake|tarefas|todo|api|servidor|sql)\b/.test(normU)) {
      const m = normU.match(/\b(calculadora|fibonacci|fatorial|primos?|cobrinha|snake|tarefas|todo|api|servidor|sql)\b/);
      if (m) lastCodeTopic = m[1];
    }
    if (!activeSubject && normU.split(/\s+/).length >= 2 && !/^(sim|nao|ok|wow|obrigado|sei la|haha|kkkk)/.test(normU)) {
      activeSubject = userTurns[i].text.trim();
      break;
    }
  }

  const queryVec = embedText(currentQuery);
  const relevantMemories = memories.filter((m) => {
    if (m.category === 'identity') return true;
    return cosineSimilarity(queryVec, embedText(m.content)) > 0.22;
  });

  const attentionScores = turns.map((turn, idx) => {
    const recencyWeight = 0.4 + 0.6 * ((idx + 1) / Math.max(1, turns.length));
    const sim = cosineSimilarity(queryVec, embedText(turn.text));
    const weight = Number((recencyWeight * (0.35 + Math.max(0, sim))).toFixed(3));
    return {
      turnIndex: idx + 1,
      preview: turn.text.slice(0, 48),
      weight
    };
  });

  return {
    turns,
    userTurns,
    aiTurns,
    lastUserText,
    lastAiText,
    userName,
    activeSubject,
    lastCodeTopic,
    memories,
    relevantMemories,
    attentionScores
  };
}

/**
 * Long-context memory & document analysis across the 128K context window.
 */
function handleLongContextQueries(
  clean: string,
  normExpanded: string,
  ctx: ContextState
): { intent: string; reply: string } | null {
  if (/qual (e )?o meu nome|como eu me chamo|lembra (do )?meu nome/.test(normExpanded)) {
    if (ctx.userName) {
      return {
        intent: 'long_context_memory_recall',
        reply: `Claro que lembro — você se chama **${ctx.userName}**!`
      };
    }
    return {
      intent: 'long_context_memory_recall',
      reply: `Você ainda não me disse seu nome! Se quiser me contar, eu já salvo na memória para as próximas conversas.`
    };
  }

  if (/o que eu (ja )?(perguntei|disse|falei|mandei)|resuma nossa conversa|resumo da conversa|historico/.test(normExpanded)) {
    if (ctx.userTurns.length === 0) {
      return {
        intent: 'long_context_summary',
        reply: `Ainda não há mensagens anteriores nesta conversa. Assim que trocarmos mais mensagens, consigo resumir tudo por aqui.`
      };
    }
    const recentSummary = ctx.userTurns
      .slice(-8)
      .map((t, idx) => `${idx + 1}. "${t.text.length > 90 ? t.text.slice(0, 90) + '...' : t.text}"`)
      .join('\n');
    return {
      intent: 'long_context_summary',
      reply: `Aqui estão os pontos que você trouxe até agora nesta sessão (${ctx.userTurns.length} mensagens no contexto):\n\n${recentSummary}\n\nQuer retomar algum desses assuntos?`
    };
  }

  const colonIdx = clean.indexOf(':');
  if (
    (/^(resuma|resume|analise|analisa|explique|principais pontos|pontos principais)/.test(normExpanded) &&
      clean.length > 180) ||
    clean.length > 360
  ) {
    const bodyText = colonIdx > 0 && colonIdx < 60 ? clean.slice(colonIdx + 1).trim() : clean;
    const sentences = bodyText
      .split(/(?<=[.!?])\s+|\n+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 12);
    const wordsCount = bodyText.split(/\s+/).filter(Boolean).length;

    const freq: Record<string, number> = {};
    const ignore = new Set(['para', 'como', 'sobre', 'isso', 'mais', 'pelo', 'pela', 'entre', 'onde', 'quando', 'muito', 'tambem', 'porque', 'ainda', 'depois', 'antes', 'todos', 'todas']);
    for (const w of bodyText.toLowerCase().match(/[a-zà-ÿ]{5,}/g) || []) {
      const nw = normalizeStr(w);
      if (!ignore.has(nw)) freq[nw] = (freq[nw] || 0) + 1;
    }
    const topThemes = Object.entries(freq)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4)
      .map(([w]) => w);

    const scored = sentences.map((s, idx) => {
      let score = idx === 0 ? 1.5 : 0;
      const ns = normalizeStr(s);
      for (const theme of topThemes) {
        if (ns.includes(theme)) score += 1;
      }
      return { s, idx, score };
    });

    const keyPoints = scored
      .sort((a, b) => b.score - a.score)
      .slice(0, 3)
      .sort((a, b) => a.idx - b.idx)
      .map((item) => `- ${item.s}`)
      .join('\n');

    return {
      intent: 'long_context_text_analysis',
      reply: `Analisei o texto completo (**${wordsCount} palavras**, **${sentences.length} frases** dentro da janela de 128K tokens):\n\n**Temas centrais:** ${topThemes.length ? topThemes.map((t) => `**${t}**`).join(', ') : 'texto direto'}\n\n**Pontos principais:**\n${keyPoints || `- ${bodyText.slice(0, 220)}...`}\n\nSe quiser, posso reescrever em outro tom, traduzir ou responder perguntas específicas sobre esse material.`
    };
  }

  return null;
}

function handleConversationalReactions(
  clean: string,
  normExpanded: string,
  ctx: ContextState
): { intent: string; reply: string } | null {
  const lastAiNorm = normalizeStr(ctx.lastAiText);

  const isPureUncertainty =
    /^(eu\s+)?(nao sei|nem sei|sei la|nao faco ideia|sem ideia|ainda nao sei|ainda nao decidi|nao decidi|tanto faz|nao importa|nao sei dizer|nao sei ainda|nao sei bem)[!?.]*$/.test(
      normExpanded
    );
  const isIndecisiveAboutNextStep =
    /\b(nao sei|nem sei|sei la|nao faco ideia)\s+(o que|oq|que|qual|por onde)\s+(eu\s+)?(quero|queria|vou|posso|devo|faco|fazer|testar|falar|dizer|perguntar|pedir|escolher|comecar)\b/.test(
      normExpanded
    ) ||
    /\b(nada em mente|nada por enquanto|nada ainda|nao tenho nada|nao pensei em nada|ainda nao pensei|sem nada em mente)\b/.test(
      normExpanded
    ) ||
    /^(eu\s+)?(nao|ainda nao)\s+(tenho|pensei|decidi|escolhi)(\s+(nada|o que))?/.test(normExpanded);

  if (isPureUncertainty || isIndecisiveAboutNextStep) {
    if (/\b(sugere|recomenda|da uma ideia|me ajuda a escolher|o que eu posso)\b/.test(normExpanded)) {
      return {
        intent: 'request_suggestions',
        reply: `Sem problema! Se quiser começar por algum caminho agora, aqui vão algumas opções:\n\n- **Memória e contexto (128K):** Me diga algo sobre você para eu lembrar sempre, ou cole um texto longo para resumir.\n- **Programação:** Peça uma função, API, consulta SQL ou jogo em Python, JS ou HTML.\n- **Explicações e comparações:** Pergunte sobre ciência, hardware, tecnologia ou compare duas ideias.`
      };
    }

    if (lastAiNorm.includes('testar') || lastAiNorm.includes('proximo desafio') || lastAiNorm.includes('fazer')) {
      return {
        intent: 'uncertainty_waiting',
        reply: `Tranquilo${ctx.userName ? `, ${ctx.userName}` : ''}! Não precisa ter pressa — fico por aqui esperando até surgir algo que você queira conversar ou testar. Quando tiver uma ideia em mente, é só mandar!`
      };
    }

    return {
      intent: 'uncertainty_waiting',
      reply: `Tudo bem! Sem pressão — fico aguardando por aqui até você pensar em algo. Quando quiser continuar, é só chamar.`
    };
  }

  if (
    /^(espera|espera ai|espera um pouco|pera|perai|calma|calma ai|um segundo|um minuto|ja volto|deixa eu pensar|to pensando|estou pensando|vou pensar)([,\s]+(espera|espera ai|pera|perai|calma|calma ai|um segundo|um minuto|ja volto|deixa eu pensar|to pensando|estou pensando|vou pensar))*[!.]*$/.test(
      normExpanded
    )
  ) {
    return {
      intent: 'user_thinking_pause',
      reply: `Beleza! Pode pensar com calma — fico aqui esperando quando você estiver pronto.`
    };
  }

  if (
    /\b(me da uma ideia|sugere algo|me sugere|o que eu posso testar|o que fazer|to entediado|estou entediado|sem criatividade|o que testar)\b/.test(
      normExpanded
    )
  ) {
    return {
      intent: 'request_suggestions',
      reply: `Posso te ajudar a escolher! Algumas coisas legais para testar agora:\n\n1. **Minha Memória estilo ChatGPT:** Diga algo sobre você (ex.: *"lembra que eu prefiro Python"*) e abra outro chat para ver eu lembrando.\n2. **Colar um texto longo:** Extraio os temas centrais e pontos principais na janela de 128K.\n3. **Pedir um código ou comparar ideias:** Ex.: *"RAM ou SSD?"* ou *"Crie uma calculadora em JS"*.\n\nAlgum desses te anima, ou prefere outro assunto?`
    };
  }

  if (
    /\b(voce errou|nao entendeu|nao foi isso|nao era isso|ta errado|esta errado|nada a ver|voce nao entende|respondeu errado)\b/.test(
      normExpanded
    )
  ) {
    return {
      intent: 'ai_feedback_correction',
      reply: `Desculpa por não ter captado direito dessa vez. Me diga com outras palavras o que você queria dizer ou qual parte eu interpretei errado que eu ajusto na hora.`
    };
  }

  // Laughter & good mood: enter user's vibe AND think if they might be searching for a reference
  if (
    /^(?:(?:ha){1,8}h?|(?:he){2,8}h?|(?:hua){1,6}h?|(?:rs){2,8}|k{2,20}|lol|lmao|huehue+)[!?.]*$/.test(
      normExpanded
    )
  ) {
    const cameFromFunnyContext =
      lastAiNorm.includes('virus') ||
      lastAiNorm.includes('congelar') ||
      lastAiNorm.includes('piada') ||
      lastAiNorm.includes('microconto') ||
      lastAiNorm.includes('cansa');

    if (cameFromFunnyContext) {
      return {
        intent: 'vibe_shared_laughter',
        reply: `Haha, bom ver que curtiu! 😄 Quer seguir nessa vibe leve ou partir para algum outro assunto agora?`
      };
    }

    const displayTerm = clean.trim();
    return {
      intent: 'vibe_and_disambiguation_laughter',
      reply: `Que bom te ver de bom humor! 😄\n\nVocê mandou **"${displayTerm}"** só para dar uma risada e trocar ideia, ou estava procurando alguma coisa específica com esse nome (como uma música, meme, expressão ou referência)? Se estiver buscando algo exato, me diz qual é que eu te passo os detalhes!`
    };
  }

  if (
    /^(e ai|eae|fala comigo|qual a boa|fala tu|suave|de boa|to de bobeira|to sem fazer nada|bora conversar|tudo certo)[!?]*$/.test(
      normExpanded
    )
  ) {
    return {
      intent: 'vibe_casual_checkin',
      reply: `Tudo certo por aqui${ctx.userName ? `, ${ctx.userName}` : ''}! Tô na escuta — quer bater papo sobre algum assunto aleatório, criar algum código ou jogar alguma ideia fora pra gente desenvolver juntos?`
    };
  }

  if (/^(wow|uau|nossa|caramba|incrivel|demais|massa|top|show|legal|dahora|irado|insano|brabo|nice|cool|awesome|amazing)[!.]*$/.test(normExpanded)) {
    if (ctx.lastUserText && ctx.lastAiText) {
      return {
        intent: 'vibe_positive_reaction',
        reply: `Que bom que curtiu! Se quiser se aprofundar nisso ou partir para outro assunto, é só falar.`
      };
    }
    return {
      intent: 'vibe_positive_reaction',
      reply: `Uau mesmo! Me conta o que te chamou atenção ou manda o que você quiser explorar agora.`
    };
  }

  if (/^(eita|puts|vish|aff|oxe|ue|uai|mds|nossa senhora|caraca|socorro|slk|caralho)[!?]*$/.test(normExpanded)) {
    return {
      intent: 'vibe_surprise_reaction',
      reply: `Eita, o que aconteceu?! Conta aí — deu algum perrengue por aí, descobriu algo bizarro ou tá precisando resolver alguma coisa?`
    };
  }

  if (/^(obrigado|obrigada|valeu|valeu mesmo|muito obrigado|thanks|thank you|tmj)[!.]*$/.test(normExpanded)) {
    return {
      intent: 'gratitude',
      reply: `Por nada${ctx.userName ? `, ${ctx.userName}` : ''}! Sempre que precisar de código, explicações, resumo de textos ou só trocar ideia, estou por aqui.`
    };
  }

  if (/^(ok|okay|beleza|entendi|ah sim|faz sentido|certo|combinado|show de bola|fechou|perfeito|tranquilo)[!.]*$/.test(normExpanded)) {
    return {
      intent: 'acknowledgment',
      reply: `Fechado! Quando quiser continuar ou mandar algo novo, estou por aqui.`
    };
  }

  if (/^(sim|quero|bora|manda|pode ser|pode mandar|com certeza|claro|yes|yep)[!.]*$/.test(normExpanded)) {
    if (lastAiNorm.includes('javascript') && lastAiNorm.includes('html')) {
      return {
        intent: 'followup_affirmation_code',
        reply: `Aqui está a versão interativa em **HTML + JavaScript** pronta para rodar:\n\n\`\`\`html\n<!DOCTYPE html>\n<html lang="pt-BR">\n<head>\n  <meta charset="UTF-8" />\n  <title>Calculadora Nasser 1.0</title>\n  <style>\n    body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; display: grid; place-items: center; min-height: 100vh; }\n    .box { background: #1e293b; padding: 24px; border-radius: 12px; display: flex; gap: 8px; }\n    input, select, button { padding: 8px 12px; border-radius: 6px; border: 1px solid #334155; background: #0f172a; color: #fff; }\n    button { background: #2563eb; border: none; cursor: pointer; }\n  </style>\n</head>\n<body>\n  <div class="box">\n    <input id="a" type="number" value="10" />\n    <select id="op"><option>+</option><option>-</option><option>*</option><option>/</option></select>\n    <input id="b" type="number" value="5" />\n    <button onclick="res.textContent = eval(a.value + op.value + b.value)">=</button>\n    <strong id="res">15</strong>\n  </div>\n</body>\n</html>\n\`\`\``
      };
    }
    if (lastAiNorm.includes('cobrinha') || lastAiNorm.includes('canvas')) {
      return {
        intent: 'followup_affirmation_snake',
        reply: `Aqui vai o **Jogo da Cobrinha completo em HTML + Canvas JS**:\n\n\`\`\`html\n<!DOCTYPE html>\n<html lang="pt-BR">\n<body style="background:#0f172a;display:grid;place-items:center;height:100vh;margin:0">\n  <canvas id="c" width="320" height="320" style="border:2px solid #3b82f6;background:#020617"></canvas>\n  <script>\n    const ctx = c.getContext('2d'), s = 16;\n    let snake = [{x: 160, y: 160}], dx = s, dy = 0, food = {x: 80, y: 80};\n    onkeydown = e => {\n      if (e.key === 'ArrowUp' && dy === 0) { dx = 0; dy = -s; }\n      if (e.key === 'ArrowDown' && dy === 0) { dx = 0; dy = s; }\n      if (e.key === 'ArrowLeft' && dx === 0) { dx = -s; dy = 0; }\n      if (e.key === 'ArrowRight' && dx === 0) { dx = s; dy = 0; }\n    };\n    setInterval(() => {\n      const head = {x: (snake[0].x + dx + 320) % 320, y: (snake[0].y + dy + 320) % 320};\n      snake.unshift(head);\n      if (head.x === food.x && head.y === food.y) {\n        food = {x: Math.floor(Math.random()*20)*s, y: Math.floor(Math.random()*20)*s};\n      } else snake.pop();\n      ctx.clearRect(0, 0, 320, 320);\n      ctx.fillStyle = '#ef4444'; ctx.fillRect(food.x, food.y, s-1, s-1);\n      ctx.fillStyle = '#3b82f6'; snake.forEach(p => ctx.fillRect(p.x, p.y, s-1, s-1));\n    }, 110);\n  </script>\n</body>\n</html>\n\`\`\`\n\nUse as setas do teclado para jogar!`
      };
    }
    if (lastAiNorm.includes('radiacao hawking')) {
      return {
        intent: 'followup_affirmation_hawking',
        reply: `A **Radiação Hawking** acontece porque efeitos quânticos junto ao horizonte de eventos fazem o buraco negro emitir partículas lentamente e **perder massa** ao longo de escalas astronômicas de tempo até evaporar.`
      };
    }
    if (lastAiNorm.includes('historia') || lastAiNorm.includes('microconto')) {
      return {
        intent: 'followup_affirmation_story',
        reply: `**Continuação:**\n\nÀs 03h14, o terminal piscou de novo. O sistema tinha conectado todos os registros antigos da cidade em um mapa que ninguém havia programado. Na tela surgiu uma única pergunta: *"Qual caminho você quer abrir primeiro?"*`
      };
    }
    if (lastAiNorm.includes('ideias') || lastAiNorm.includes('sugerir')) {
      return {
        intent: 'request_suggestions',
        reply: `Boa! Escolha uma dessas ou mande a sua:\n\n- Me peça um **código em Python ou JavaScript**\n- Diga **"lembra que..."** para testar minha memória permanente\n- Cole um **texto longo** para eu resumir os pontos principais\n- Pergunte qualquer coisa sobre **espaço, hardware ou tecnologia**`
      };
    }
    return {
      intent: 'followup_affirmation',
      reply: `Beleza! Me diga qual detalhe ou próximo passo você quer que eu gere agora.`
    };
  }

  if (/^(nao|melhor nao|deixa|nao precisa|no)[!.]*$/.test(normExpanded)) {
    return {
      intent: 'negation',
      reply: `Tudo certo! Se mudar de ideia ou quiser falar sobre outra coisa, fico por aqui.`
    };
  }

  return null;
}

function trySolveMath(clean: string): string | null {
  const norm = normalizeStr(clean);

  const pctMatch = norm.match(/(\d+(?:[.,]\d+)?)\s*%\s*de\s*(\d+(?:[.,]\d+)?)/);
  if (pctMatch) {
    const pct = parseFloat(pctMatch[1].replace(',', '.'));
    const total = parseFloat(pctMatch[2].replace(',', '.'));
    const res = Number(((pct / 100) * total).toFixed(4));
    return `**${pct}% de ${total}** é igual a **${res}**.\n\nCálculo: \`(${pct} / 100) × ${total} = ${res}\`.`;
  }

  const sqrtMatch = norm.match(/raiz(?:\s+quadrada)?\s+de\s+(\d+(?:[.,]\d+)?)/);
  if (sqrtMatch) {
    const num = parseFloat(sqrtMatch[1].replace(',', '.'));
    const res = Number(Math.sqrt(num).toFixed(6));
    return `A raiz quadrada de **${num}** é **${res}** (pois \`${res} × ${res} ≈ ${num}\`).`;
  }

  const tempC = norm.match(/(-?\d+(?:[.,]\d+)?)\s*(?:°?c|celsius)\s*(?:para|em)\s*(?:°?f|fahrenheit)/);
  if (tempC) {
    const c = parseFloat(tempC[1].replace(',', '.'));
    const f = Number(((c * 9) / 5 + 32).toFixed(2));
    return `**${c} °C** equivale a **${f} °F**.\n\nFórmula: \`(${c} × 9/5) + 32 = ${f}\`.`;
  }

  const tempF = norm.match(/(-?\d+(?:[.,]\d+)?)\s*(?:°?f|fahrenheit)\s*(?:para|em)\s*(?:°?c|celsius)/);
  if (tempF) {
    const f = parseFloat(tempF[1].replace(',', '.'));
    const c = Number((((f - 32) * 5) / 9).toFixed(2));
    return `**${f} °F** equivale a **${c} °C**.\n\nFórmula: \`(${f} - 32) × 5/9 = ${c}\`.`;
  }

  const powMatch = norm.match(/(\d+(?:[.,]\d+)?)\s*\^\s*(\d+(?:[.,]\d+)?)/);
  if (powMatch) {
    const base = parseFloat(powMatch[1].replace(',', '.'));
    const exp = parseFloat(powMatch[2].replace(',', '.'));
    const res = Math.pow(base, exp);
    return `**${base}^${exp} = ${res}**.`;
  }

  const exprMatch = clean.match(/(-?\d+(?:\.\d+)?(?:\s*[+\-*/x×÷]\s*-?\d+(?:\.\d+)?)+)/);
  if (exprMatch) {
    const rawExpr = exprMatch[1]
      .replace(/×/g, '*')
      .replace(/x/gi, '*')
      .replace(/÷/g, '/');
    if (/^[\d.+\-*/\s]+$/.test(rawExpr)) {
      const tokens = rawExpr.match(/-?\d+(?:\.\d+)?|[+\-*/]/g);
      if (tokens && tokens.length >= 3) {
        const result = evaluateArithmeticTokens(tokens);
        if (result !== null && Number.isFinite(result)) {
          const formatted = Number.isInteger(result) ? result : Number(result.toFixed(6));
          return `O resultado de \`${rawExpr.trim()}\` é **${formatted}**.`;
        }
      }
    }
  }

  const extendedMath = solveExtendedMathAndConversions(clean);
  if (extendedMath) {
    return extendedMath;
  }

  return null;
}

function evaluateArithmeticTokens(tokens: string[]): number | null {
  const values: number[] = [];
  const ops: string[] = [];

  const applyOp = () => {
    const op = ops.pop();
    const b = values.pop();
    const a = values.pop();
    if (op === undefined || a === undefined || b === undefined) return false;
    if (op === '+') values.push(a + b);
    else if (op === '-') values.push(a - b);
    else if (op === '*') values.push(a * b);
    else if (op === '/') {
      if (b === 0) return false;
      values.push(a / b);
    }
    return true;
  };

  const prec = (op: string) => (op === '*' || op === '/' ? 2 : 1);

  for (const tok of tokens) {
    if (tok === '+' || tok === '-' || tok === '*' || tok === '/') {
      while (ops.length > 0 && prec(ops[ops.length - 1]) >= prec(tok)) {
        if (!applyOp()) return null;
      }
      ops.push(tok);
    } else {
      const n = Number(tok);
      if (Number.isNaN(n)) return null;
      values.push(n);
    }
  }
  while (ops.length > 0) {
    if (!applyOp()) return null;
  }
  return values.length === 1 ? values[0] : null;
}

function generateCodeResponse(normQuery: string, lastUserContext: string, ctx: ContextState): string | null {
  const combined = `${normQuery} ${normalizeStr(lastUserContext)} ${normalizeStr(ctx.lastCodeTopic || '')}`;

  const memPrefersJs = ctx.memories.some((m) => /\b(javascript|js|typescript|react|node)\b/i.test(m.content));
  const memPrefersPy = ctx.memories.some((m) => /\bpython\b/i.test(m.content));

  const wantsPython = /\b(python|py)\b/.test(normQuery);
  const wantsHtml = /\b(html|css|pagina|site|landing|formulario|login)\b/.test(normQuery);
  const wantsJs = /\b(javascript|js|typescript|ts|node|react|async|await|fetch)\b/.test(normQuery);
  const wantsGo = /\b(go|golang)\b/.test(normQuery);
  const wantsSql = /\b(sql|postgres|mysql|sqlite|banco de dados|tabela|select)\b/.test(normQuery);

  const isLangSwitchOnly = /^(agora|faz|muda|converte|adapta|quero)\s+(isso\s+)?(para|pra|em)\s+(python|py|javascript|js|html|go|golang|sql)$/.test(
    normQuery
  );

  if (/calculadora|calculator/.test(combined) && (/\b(calculadora|calculator|codigo|faz|cria|crie)\b/.test(normQuery) || isLangSwitchOnly)) {
    if (wantsJs || (!wantsPython && memPrefersJs && !memPrefersPy)) {
      return `Aqui está a **calculadora em JavaScript**:\n\n\`\`\`javascript\nfunction calcular(a, operador, b) {\n  switch (operador) {\n    case '+': return a + b;\n    case '-': return a - b;\n    case '*': return a * b;\n    case '/': return b !== 0 ? a / b : 'Erro: divisão por zero';\n    default: return 'Operador inválido';\n  }\n}\n\nconsole.log(calcular(12, '*', 4)); // 48\n\`\`\`\n\nSe quiser a versão visual em HTML + JS, é só pedir.`;
    }
    return `Aqui está uma **calculadora simples em Python**:\n\n\`\`\`python\ndef calcular(a: float, op: str, b: float):\n    operacoes = {\n        '+': a + b,\n        '-': a - b,\n        '*': a * b,\n        '/': a / b if b != 0 else 'Erro: divisão por zero'\n    }\n    return operacoes.get(op, 'Operador inválido')\n\nif __name__ == '__main__':\n    n1 = float(input('Primeiro número: '))\n    op = input('Operador (+, -, *, /): ').strip()\n    n2 = float(input('Segundo número: '))\n    print('Resultado:', calcular(n1, op, n2))\n\`\`\`\n\nQuer que eu adapte para **JavaScript** ou **HTML**?`;
  }

  if (/fibonacci/.test(combined) && (/fibonacci/.test(normQuery) || isLangSwitchOnly)) {
    if (wantsJs) {
      return `Aqui está a sequência de **Fibonacci em JavaScript**:\n\n\`\`\`javascript\nfunction fibonacci(n) {\n  const seq = [0, 1];\n  for (let i = 2; i < n; i++) seq.push(seq[i - 1] + seq[i - 2]);\n  return seq.slice(0, n);\n}\nconsole.log(fibonacci(10));\n\`\`\``;
    }
    return `Aqui está a sequência de **Fibonacci em Python**:\n\n\`\`\`python\ndef fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    resultado = []\n    for _ in range(n):\n        resultado.append(a)\n        a, b = b, a + b\n    return resultado\n\nprint(fibonacci(10))\n\`\`\``;
  }

  if (/fatorial|factorial/.test(combined) && (/fatorial|factorial/.test(normQuery) || isLangSwitchOnly)) {
    if (wantsJs) {
      return `Aqui está o cálculo de **fatorial em JavaScript**:\n\n\`\`\`javascript\nfunction fatorial(n) {\n  let res = 1;\n  for (let i = 2; i <= n; i++) res *= i;\n  return res;\n}\nconsole.log(fatorial(5)); // 120\n\`\`\``;
    }
    return `Aqui está o cálculo de **fatorial em Python**:\n\n\`\`\`python\ndef fatorial(n: int) -> int:\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n\nprint(fatorial(5))  # 120\n\`\`\``;
  }

  if (/numero primo|primos|prime/.test(combined) && (/primo|prime/.test(normQuery) || isLangSwitchOnly)) {
    return `Aqui está a verificação otimizada de **números primos em Python**:\n\n\`\`\`python\nimport math\n\ndef eh_primo(n: int) -> bool:\n    if n < 2: return False\n    return all(n % i != 0 for i in range(2, math.isqrt(n) + 1))\n\nprint([x for x in range(1, 50) if eh_primo(x)])\n\`\`\``;
  }

  if (/cobrinha|snake|jogo|game/.test(combined) && /codigo|python|html|js|javascript|faz|cria|crie|quero/.test(normQuery)) {
    return `Aqui está um **jogo de adivinhação em Python** para rodar direto no terminal:\n\n\`\`\`python\nimport random\n\nsecreto = random.randint(1, 100)\ntentativas = 0\n\nwhile True:\n    palpite = int(input("Adivinhe (1 a 100): "))\n    tentativas += 1\n    if palpite < secreto: print("Muito baixo!")\n    elif palpite > secreto: print("Muito alto!")\n    else:\n        print(f"Acertou em {tentativas} tentativas!")\n        break\n\`\`\`\n\nSe quiser o **jogo da cobrinha em HTML + Canvas JS**, é só responder *"sim"*!`;
  }

  if (/lista de tarefas|todo|crud|tarefas/.test(combined) && (/tarefas|todo|crud/.test(normQuery) || isLangSwitchOnly)) {
    return `Aqui está um **gerenciador de tarefas em JavaScript**:\n\n\`\`\`javascript\nconst tarefas = [];\nconst adicionar = (titulo) => tarefas.push({ id: Date.now(), titulo, concluida: false });\nconst concluir = (id) => { const t = tarefas.find(x => x.id === id); if (t) t.concluida = true; };\n\nadicionar("Testar Nasser 1.0 100B");\nconsole.log(tarefas);\n\`\`\``;
  }

  if (/api|servidor|server|http|express|rest/.test(combined) && (wantsGo || wantsJs || wantsPython || /api|servidor/.test(normQuery))) {
    if (wantsGo) {
      return `Aqui está uma **API HTTP em Go**:\n\n\`\`\`go\npackage main\n\nimport (\n\t"encoding/json"\n\t"net/http"\n)\n\nfunc main() {\n\thttp.HandleFunc("/status", func(w http.ResponseWriter, r *http.Request) {\n\t\tw.Header().Set("Content-Type", "application/json")\n\t\tjson.NewEncoder(w).Encode(map[string]string{"modelo": "Nasser 1.0 (100B)", "status": "online"})\n\t})\n\thttp.ListenAndServe(":8080", nil)\n}\n\`\`\``;
    }
    if (wantsPython) {
      return `Aqui está uma **API REST em Python (FastAPI)**:\n\n\`\`\`python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get("/saudacao/{nome}")\ndef saudar(nome: str):\n    return {"mensagem": f"Olá, {nome}!"}\n\`\`\``;
    }
    return `Aqui está uma **API REST em Node.js (Express)**:\n\n\`\`\`javascript\nimport express from 'express';\nconst app = express();\napp.get('/api/ola', (req, res) => res.json({ status: 'ok' }));\napp.listen(3000);\n\`\`\``;
  }

  if (wantsSql) {
    return `Aqui está um exemplo prático de **SQL**:\n\n\`\`\`sql\nCREATE TABLE usuarios (\n  id SERIAL PRIMARY KEY,\n  nome VARCHAR(120) NOT NULL,\n  email VARCHAR(180) UNIQUE NOT NULL\n);\n\nSELECT id, nome FROM usuarios ORDER BY id DESC;\n\`\`\``;
  }

  if (wantsPython) {
    return `Aqui está um exemplo limpo em **Python** (se tiver uma tarefa específica em mente, me diga que eu adapto):\n\n\`\`\`python\ndef resumir_numeros(lista: list[float]) -> dict:\n    if not lista:\n        return {"quantidade": 0, "media": 0}\n    return {\n        "quantidade": len(lista),\n        "soma": sum(lista),\n        "media": round(sum(lista) / len(lista), 2),\n        "maior": max(lista),\n    }\n\nprint(resumir_numeros([14, 28, 7, 42]))\n\`\`\``;
  }

  if (wantsHtml) {
    return `Aqui está uma **página HTML5 responsiva**:\n\n\`\`\`html\n<!DOCTYPE html>\n<html lang="pt-BR">\n<head>\n  <meta charset="UTF-8" />\n  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n  <title>Página Moderna</title>\n  <style>\n    body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; display: grid; place-items: center; min-height: 100vh; margin: 0; }\n    .card { background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 32px; max-width: 420px; }\n    button { background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-weight: 600; }\n  </style>\n</head>\n<body>\n  <div class="card">\n    <h1>Olá, Mundo!</h1>\n    <p>Estrutura HTML limpa pronta para personalizar.</p>\n    <button onclick="this.textContent='Funcionando!'">Testar</button>\n  </div>\n</body>\n</html>\n\`\`\``;
  }

  if (wantsJs) {
    if (/async|await|fetch|promessa|promise/.test(normQuery)) {
      return `O \`async/await\` em JavaScript simplifica operações assíncronas (como chamadas \`fetch\`), deixando o fluxo legível como código síncrono:\n\n\`\`\`javascript\nasync function buscarUsuario(id) {\n  try {\n    const res = await fetch(\`https://jsonplaceholder.typicode.com/users/\${id}\`);\n    if (!res.ok) throw new Error('Falha na requisição');\n    return await res.json();\n  } catch (err) {\n    console.error(err.message);\n  }\n}\n\`\`\``;
    }
    return `Aqui está um exemplo moderno em **JavaScript (ES6+)**:\n\n\`\`\`javascript\nconst itens = [\n  { nome: 'Teclado', preco: 250 },\n  { nome: 'Mouse', preco: 120 }\n];\n\nconst acessiveis = itens.filter(p => p.preco < 200).map(p => p.nome);\nconsole.log(acessiveis); // ['Mouse']\n\`\`\``;
  }

  if (wantsGo) {
    return `Aqui está um exemplo idiomático em **Go** usando goroutines e channels:\n\n\`\`\`go\npackage main\n\nimport "fmt"\n\nfunc main() {\n\tch := make(chan string, 1)\n\tgo func() { ch <- "Nasser 1.0 rodando em Go!" }()\n\tfmt.Println(<-ch)\n}\n\`\`\``;
  }

  const extendedCode = handleExtendedCodeSynthesis(normQuery, combined);
  if (extendedCode) {
    return extendedCode;
  }

  if (/\b(codigo|programar|programacao|script|algoritmo|code|coding)\b/.test(normQuery)) {
    if (memPrefersPy && !memPrefersJs) {
      return `Como lembro que você curte **Python**, já preparei um exemplo base limpo (mas também escrevo em JS, HTML, Go ou SQL se preferir):\n\n\`\`\`python\ndef saudar(nome: str) -> str:\n    return f"Olá, {nome}! Pronto para programar."\n\nprint(saudar("Desenvolvedor"))\n\`\`\``;
    }
    return `Posso escrever código em **Python, JavaScript, TypeScript, HTML/CSS, Go, Rust, C++ ou SQL**.\n\nPor exemplo, um algoritmo simples em **Python** — me diga o que você quer automatizar que eu crio a versão exata:\n\n\`\`\`python\ndef saudar(nome: str) -> str:\n    return f"Olá, {nome}! Pronto para programar."\n\nprint(saudar("Desenvolvedor"))\n\`\`\``;
  }

  return null;
}

interface KnowledgeTopic {
  id: string;
  keywords: string[];
  samplePhrases: string[];
  respond: (query: string, normQuery: string, mode: NasserMode, ctx: ContextState) => string;
}

const KNOWLEDGE_TOPICS: KnowledgeTopic[] = [
  {
    id: 'identity',
    keywords: [
      'quem e voce', 'quem voce e', 'o que e voce', 'se apresente', 'seu nome', 'o que voce faz',
      'qual seu modelo', 'qual modelo de ia voce e', 'qual modelo voce e', 'qual o seu modelo',
      'que modelo voce e', 'que modelo de ia voce e', 'qual modelo', 'qual sua ia', 'sua ia',
      'voce e qual modelo', 'voce e qual ia', 'qual modelo de ia voce e realmente',
      'sobre qual modelo de ia voce e', 'qual e o seu modelo', 'qual seu transformer',
      'qual a sua ia', 'seu modelo de ia', 'qual sua arquitetura', 'qual o seu modelo de ia'
    ],
    samplePhrases: [
      'quem é você', 'quem te criou', 'qual seu modelo', 'o que você sabe fazer',
      'qual modelo de ia você é realmente', 'que modelo de ia você é', 'qual o seu modelo de ia',
      'você é qual modelo', 'qual a sua ia', 'sobre qual modelo de ia você é',
      'qual o seu modelo', 'que modelo você é'
    ],
    respond: (_q, _nq, _mode, ctx) =>
      `Eu sou o **Nasser 1.0**, um modelo **Transformer** com **100B parâmetros (100.799.127.552)**, janela de **contexto de 128K tokens (131.072)**, **Memória Persistente estilo ChatGPT** e **Conhecimento Integrado**, rodando **nos servidores do Google**!\n\n- **Arquitetura 100B:** 98 camadas Decoder-Only com *Grouped-Query Attention* (64 cabeças Q / 8 KV), **RMSNorm**, **RoPE** e **SwiGLU** (\`d_model = 8.192\`, \`d_ff = 34.816\`).\n- **Pensamento Hiper-Avançado:** 6 estágios internos que analisam vibe, senso comum, identidade, memória entre conversas e coerência antes de responder.\n- **Memória Permanente:** Lembro de fatos, nome e preferências entre diferentes conversas${ctx.memories.length > 0 ? ` (já tenho **${ctx.memories.length}** registro(s) salvo(s) sobre você)` : ''}.\n\nComo posso te ajudar hoje?`
  },
  {
    id: 'creator',
    keywords: ['criador', 'participante', 'quem criou', 'quem fez', 'arthur'],
    samplePhrases: ['criador e participante', 'quem desenvolveu o nasser', 'quem te fez'],
    respond: () =>
      `O **Nasser 1.0** foi projetado por **Arthur Nasser** e colaboradores como um modelo Transformer independente de **100B parâmetros (100.799.127.552)** rodando nos servidores do Google com memória persistente estilo ChatGPT, janela de 128K tokens e conhecimento integrado.`
  },
  {
    id: 'transformer_architecture',
    keywords: ['transformer', 'atencao', 'self attention', 'parametros', '100b', '25b', '128k', '64k', 'contexto', 'conhecimento integrado', 'como voce funciona', 'como voce pensa', 'rede neural', 'estrutura do modelo', 'gqa', 'swiglu', 'rope'],
    samplePhrases: ['como funciona um transformer', 'como funciona seu contexto', 'quantos parametros voce tem', 'qual a estrutura do modelo'],
    respond: (_q, _nq, mode) =>
      `O **Nasser 1.0 (100B)** opera com uma arquitetura **Decoder-Only Transformer** de **98 camadas** nos **servidores do Google**:\n\n1. **Tokenização & Embeddings (\`d_model = 8.192\`):** Vocabulário de \`131.072\` tokens com janela estendida de **128K tokens (\`131.072\`)**.\n2. **98 Blocos Profundos com GQA (64Q / 8KV) + RoPE:** *Grouped-Query Attention* e *Rotary Position Embeddings* preservam o contexto ao longo de dezenas de turnos e documentos grandes.\n3. **Senso Comum, Memória & Reconhecimento:** Cruza sua pergunta com memórias salvas entre sessões, detecta humor/vocativos/ambiguidades e aplica raciocínio prático do mundo real.\n4. **Camadas SwiGLU (\`d_ff = 34.816\`) + RMSNorm:** ${mode === 'deep' ? 'No modo **Raciocínio**, o planejamento passa por verificação extra nas 98 camadas antes da geração.' : 'Entrega respostas equilibradas com opção de ativar o modo **Raciocínio**.'}`
  },
  {
    id: 'greeting',
    keywords: ['oi', 'ola', 'bom dia', 'boa tarde', 'boa noite', 'tudo bem', 'como vai', 'opa', 'hello', 'hi'],
    samplePhrases: ['olá tudo bem', 'oi nasser', 'bom dia'],
    respond: (_q, _nq, _mode, ctx) =>
      `Olá${ctx.userName ? `, **${ctx.userName}**` : ''}! Tudo ótimo por aqui! Como posso te ajudar hoje?`
  },
  {
    id: 'black_holes_space',
    keywords: ['buraco negro', 'buracos negros', 'universo', 'espaco', 'estrela', 'planeta', 'galaxia', 'gravidade', 'relatividade', 'sistema solar', 'ceu azul', 'ceu e azul', 'porque o ceu e azul', 'por que o ceu e azul'],
    samplePhrases: ['me explica buracos negros', 'como funciona o universo', 'o que é gravidade', 'por que o céu é azul'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('ceu') && n.includes('azul')) {
        return `O céu parece azul por causa do **Espalhamento de Rayleigh**:\n\n- A luz branca do Sol contém todas as cores do espectro visível.\n- Ao entrar na atmosfera, as ondas mais curtas (**azul e violeta**) colidem com moléculas de nitrogênio e oxigênio e se espalham em todas as direções muito mais do que o vermelho.\n- Como nossos olhos são mais sensíveis ao azul do que ao violeta, enxergamos o céu azul (e avermelhado no pôr do sol, quando a luz atravessa mais atmosfera).`;
      }
      if (n.includes('buraco')) {
        return `Um **buraco negro** é uma região do espaço-tempo onde a gravidade é tão intensa que nada — nem mesmo a luz — consegue escapar após cruzar o **horizonte de eventos**.\n\n- **Formação:** Geralmente surge quando uma estrela muito massiva esgota seu combustível e colapsa sob a própria gravidade.\n- **Dilatação temporal:** Pela Relatividade Geral de Einstein, quanto mais perto do horizonte de eventos, mais devagar o tempo passa em relação a um observador distante.\n\nQuer saber como funciona a **radiação Hawking**?`;
      }
      return `Na astrofísica, a dinâmica do universo é governada pela interação entre **gravidade**, **matéria comum**, **matéria escura** e **energia escura**. Como a luz viaja a ~**299.792 km/s**, olhar para galáxias distantes significa observar o passado cósmico.`;
    }
  },
  {
    id: 'ai_ml',
    keywords: ['inteligencia artificial', 'machine learning', 'deep learning', 'aprendizado de maquina', 'chatgpt', 'claude', 'llm'],
    samplePhrases: ['o que é inteligência artificial', 'diferença entre ia e machine learning', 'como funciona o chatgpt ou claude'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('chatgpt') || n.includes('claude') || n.includes('llm')) {
        return `Modelos de linguagem grandes (**LLMs**), como ChatGPT, Claude e o **Nasser 1.0 (100B)**, funcionam prevendo o próximo token mais coerente com base em toda a janela de contexto:\n\n1. **Pré-treino:** Aprendem padrões de linguagem, lógica e código em larga escala.\n2. **Ajuste de instrução (SFT) e alinhamento:** Aprendem a seguir pedidos humanos com clareza, utilidade e honestidade.\n3. **Memória e atenção multi-camada:** Conectam informações citadas no início da conversa — ou salvas na memória — com o que está sendo perguntado agora.`;
      }
      return `**Inteligência Artificial (IA)** engloba sistemas capazes de interpretar padrões, linguagem e tomar decisões:\n\n- **Machine Learning:** Modelos estatísticos que aprendem regras diretamente a partir de dados.\n- **Deep Learning:** Redes neurais profundas (como **Transformers**) que capturam contexto complexo, código e raciocínio.`;
    }
  },
  {
    id: 'web_dev',
    keywords: ['frontend', 'backend', 'react', 'fullstack', 'http', 'rest', 'dom', 'navegador', 'browser', 'git', 'github', 'docker', 'linux'],
    samplePhrases: ['diferença entre frontend e backend', 'como funciona uma api rest', 'o que é react', 'o que é git', 'o que é docker'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('git')) {
        return `**Git** é um sistema de controle de versão distribuído usado para registrar o histórico de alterações no código:\n\n- \`git commit\`: salva um ponto seguro do projeto.\n- \`git branch\`: cria uma linha paralela para desenvolver recursos sem quebrar o principal.\n- \`git merge\` / **Pull Request**: integra alterações com segurança em equipe.`;
      }
      if (n.includes('docker')) {
        return `**Docker** empacota uma aplicação junto com suas dependências em **contêineres** isolados e portáteis, garantindo que o código rode igual no seu computador e no servidor em nuvem.`;
      }
      return `Na engenharia web moderna, a aplicação se divide em duas camadas conectadas via **HTTP/JSON**:\n\n- **Frontend:** Interface executada no navegador (HTML, CSS, JavaScript, React), focada em experiência do usuário e estado visual.\n- **Backend:** Servidor (Node.js, Python, Go), responsável por regras de negócio, segurança, autenticação e banco de dados.`;
    }
  },
  {
    id: 'hardware_pc',
    keywords: ['computador travando', 'pc travando', 'pc lento', 'computador lento', 'memoria ram', 'ssd', 'processador', 'cpu', 'gpu', 'placa de video', 'fps', 'ram e ssd'],
    samplePhrases: ['meu pc está travando', 'como melhorar fps', 'o que é memória ram', 'diferença entre ram e ssd'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('travando') || n.includes('lento')) {
        return `Quando o computador fica **travando ou lento**, vale checar três gargalos principais:\n\n1. **Memória RAM saturada:** Muitas abas ou apps abertos forçam o sistema a usar o disco como memória temporária.\n2. **Disco quase cheio ou HD mecânico:** Um SSD com menos de 15% livre perde velocidade; trocar HD por SSD traz o maior ganho imediato.\n3. **Temperatura elevada:** Poeira ou pasta térmica seca reduzem o clock da CPU/GPU (*thermal throttling*).`;
      }
      if (n.includes('ram') && n.includes('ssd')) {
        return `A diferença principal entre **RAM** e **SSD** está no papel de cada um:\n\n- **Memória RAM (Volátil e ultrarrápida):** Guarda apenas o que está aberto *agora* para a CPU acessar em nanossegundos; apaga ao desligar.\n- **SSD (Permanente):** Armazena seus arquivos, sistema operacional e programas mesmo com o PC desligado.`;
      }
      return `No hardware de um PC: a **CPU** executa instruções gerais, a **RAM** mantém dados ativos em alta velocidade, o **SSD** armazena arquivos permanentemente e a **GPU** processa gráficos e cálculos paralelos em massa.`;
    }
  },
  {
    id: 'economics_finance',
    keywords: ['inflacao', 'juros compostos', 'investimento', 'renda fixa', 'selic', 'economia', 'bitcoin'],
    samplePhrases: ['o que é inflação', 'como funcionam juros compostos', 'o que é bitcoin'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('juros')) {
        return `**Juros compostos** acontecem quando o rendimento passa a incidir não só sobre o valor inicial, mas também sobre os juros acumulados nos períodos anteriores:\n\n$$M = C \\times (1 + i)^t$$\n\nPor isso o crescimento é exponencial no longo prazo — o tempo pesa tanto quanto a taxa.`;
      }
      if (n.includes('inflacao')) {
        return `**Inflação** é o aumento generalizado e contínuo dos preços ao longo do tempo, o que reduz o poder de compra do dinheiro — ou seja, a mesma quantia compra menos bens e serviços do que antes.`;
      }
      return `Em finanças e tecnologia: **ativos** geram valor ao longo do tempo (como renda fixa atrelada à taxa básica ou ações), enquanto criptomoedas como o **Bitcoin** operam em rede descentralizada (*blockchain*) com oferta limitada.`;
    }
  },
  {
    id: 'cs_algorithms_data_structures',
    keywords: ['arvore binaria', 'algoritmo', 'algoritmos', 'recursao', 'big o', 'complexidade', 'banco de dados', 'criptografia', 'orientacao a objetos', 'poo', 'estrutura de dados'],
    samplePhrases: ['o que é uma árvore binária', 'o que é um algoritmo', 'o que é recursão', 'o que é banco de dados'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('arvore binaria')) {
        return `Uma **árvore binária** é uma estrutura de dados hierárquica em que cada nó (*node*) tem no máximo **dois filhos**, chamados de filho **esquerdo** e filho **direito**:\n\n- **Raiz (*Root*):** O nó inicial no topo da árvore.\n- **Folhas (*Leaves*):** Nós finais sem filhos.\n- **Uso clássico (Árvore Binária de Busca - BST):** Mantém valores menores à esquerda e maiores à direita, permitindo buscas rápidas em $O(\\log n)$ quando balanceada.\n\nQuer ver uma implementação rápida dela em **Python** ou **JavaScript**?`;
      }
      if (n.includes('recursao')) {
        return `**Recursão** é quando uma função chama a **si mesma** para resolver um problema menor até atingir um **caso base** (condição de parada).\n\n- **Regra de ouro:** Sem um caso base claro, a função entra em loop infinito e estoura a pilha (*Stack Overflow*).`;
      }
      if (n.includes('criptografia')) {
        return `**Criptografia** protege informações transformando dados legíveis em texto cifrado:\n\n- **Simétrica (ex.: AES):** A mesma chave cifra e decifra.\n- **Assimétrica (ex.: RSA):** Usa uma chave pública para cifrar/verificar e uma chave privada para decifrar/assinar.`;
      }
      if (n.includes('banco de dados')) {
        return `Um **banco de dados** organiza e persiste informações para consulta rápida:\n\n- **Relacional (SQL - PostgreSQL, MySQL):** Dados em tabelas com relações rígidas e transações seguras.\n- **Não relacional (NoSQL - MongoDB, Redis):** Documentos flexíveis ou chave-valor de altíssima velocidade.`;
      }
      return `Um **algoritmo** é uma sequência finita e bem definida de passos para transformar uma entrada em um resultado. Na computação, avaliamos algoritmos principalmente por **corretude** e **eficiência** (tempo e memória, medidos com notação *Big O*).`;
    }
  },
  {
    id: 'learning_productivity',
    keywords: ['como estudar', 'ter foco', 'procrastinacao', 'pomodoro', 'memorizar', 'aprender mais rapido'],
    samplePhrases: ['como estudar melhor', 'como parar de procrastinar', 'como ter mais foco'],
    respond: () =>
      `As técnicas com maior respaldo prático para estudar com foco e reter conteúdo são:\n\n1. **Recordação ativa (*Active Recall*):** Em vez de só reler, feche o material e tente explicar o conceito com suas próprias palavras.\n2. **Repetição espaçada:** Revise em intervalos crescentes (1 dia, 3 dias, 7 dias) para consolidar memória de longo prazo.\n3. **Blocos curtos (Pomodoro 25/5 ou 50/10):** Reduz a resistência inicial contra a procrastinação — começar por apenas 5 minutos já quebra a inércia.`
  },
  {
    id: 'translation',
    keywords: ['traduz', 'traduza', 'traducao', 'como se diz', 'em ingles', 'em portugues', 'em espanhol'],
    samplePhrases: ['traduza para inglês', 'como se diz obrigado em inglês'],
    respond: (query) => {
      const n = normalizeStr(query);
      const dictPtEn: Record<string, string> = {
        ola: 'Hello',
        oi: 'Hi',
        obrigado: 'Thank you',
        obrigada: 'Thank you',
        'bom dia': 'Good morning',
        'boa tarde': 'Good afternoon',
        'boa noite': 'Good evening / Good night',
        'tudo bem': 'How are you?',
        'por favor': 'Please',
        desculpa: 'Sorry',
        codigo: 'Code',
        'inteligencia artificial': 'Artificial Intelligence',
        'eu te amo': 'I love you',
        agua: 'Water',
        casa: 'House / Home',
        computador: 'Computer',
        trabalho: 'Work / Job',
        amigo: 'Friend'
      };
      for (const [pt, en] of Object.entries(dictPtEn)) {
        if (n.includes(pt)) {
          return `Em inglês, **"${pt}"** se diz **"${en}"**.`;
        }
      }
      return `Me envie a palavra ou frase exata que você quer traduzir e para qual idioma.`;
    }
  },
  {
    id: 'biology_health',
    keywords: ['dna', 'celula', 'biologia', 'evolucao', 'fotossintese', 'coracao', 'cerebro', 'corpo humano', 'sono', 'dormir melhor'],
    samplePhrases: ['o que é dna', 'como funciona a fotossíntese', 'como dormir melhor'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('fotossintese')) {
        return `A **fotossíntese** é o processo em que plantas, algas e cianobactérias convertem **luz solar, água e gás carbônico ($CO_2$)** em **glicose** (energia química) e **oxigênio ($O_2$)** dentro dos cloroplastos.`;
      }
      if (n.includes('dna')) {
        return `O **DNA** (*ácido desoxirribonucleico*) é a molécula em dupla hélice que armazena as instruções genéticas de todos os seres vivos celulares, combinando quatro bases nitrogenadas: **Adenina (A), Timina (T), Citosina (C) e Guanina (G)**.`;
      }
      if (n.includes('sono') || n.includes('dormir')) {
        return `Para melhorar a qualidade do **sono**: mantenha horários regulares para acordar, reduza luz forte e telas 45 minutos antes de deitar e evite cafeína no fim da tarde.`;
      }
      return `Na biologia, a organização da vida vai das moléculas (DNA e proteínas) às células, tecidos, órgãos e ecossistemas. Qual parte específica você gostaria de explorar?`;
    }
  },
  {
    id: 'history_society',
    keywords: ['historia', 'revolucao industrial', 'segunda guerra', 'idade media', 'independencia'],
    samplePhrases: ['o que foi a revolução industrial', 'resumo da segunda guerra'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('revolucao industrial')) {
        return `A **Revolução Industrial** (iniciada na Inglaterra no século XVIII) substituiu a produção manual por máquinas a vapor e fábricas, transformando o trabalho, acelerando a urbanização e inaugurando a economia moderna.`;
      }
      if (n.includes('segunda guerra')) {
        return `A **Segunda Guerra Mundial (1939–1945)** envolveu as potências do **Eixo** contra os **Aliados**, resultando em profunda transformação geopolítica, na criação da **ONU** e na divisão bipolar da **Guerra Fria**.`;
      }
      return `Sobre qual evento ou período histórico você gostaria de conversar?`;
    }
  },
  {
    id: 'joke_creative',
    keywords: ['piada', 'engracado', 'poema', 'poesia', 'historia', 'conto'],
    samplePhrases: ['conta uma piada', 'escreve um poema curto', 'cria uma história'],
    respond: (query) => {
      const n = normalizeStr(query);
      if (n.includes('piada')) {
        return `Por que o computador foi ao médico?\n\nPorque ele estava com um **vírus** e não conseguia parar de *congelar*!`;
      }
      if (n.includes('poema') || n.includes('poesia')) {
        return `*Entre camadas de silício e atenção,*  \n*nasce uma ideia sem pressa,*  \n*cada palavra encontra seu lugar*  \n*quando o pensamento conversa.*`;
      }
      return `**Microconto:**\n\nNo último segundo antes do apagão, o servidor respondeu uma única linha no terminal: *"Não apague o histórico — ainda estou aprendendo a perguntar por quê."* O engenheiro sorriu e manteve a energia ligada até o amanhecer.\n\nQuer que eu continue a história?`;
    }
  },
  {
    id: 'capabilities',
    keywords: ['o que voce sabe fazer', 'como voce pode ajudar', 'suas funcoes', 'comandos', 'ajuda', 'help'],
    samplePhrases: ['no que você pode me ajudar', 'o que você consegue responder'],
    respond: () =>
      `Como o **Nasser 1.0 (100B)** rodando nos servidores do Google, posso ajudar você com:\n\n- **Memória Persistente:** Lembro seu nome, preferências e projetos entre conversas (ou você pode dizer *"lembra que..."* e *"o que você lembra sobre mim?"*).\n- **Senso Comum & Identidade:** Entendo física cotidiana, segurança prática, comparações de escala/peso e até trocas de nome (ex.: *"olá nexia"*).\n- **Pensamento Hiper-Avançado (98L):** Reconheço vibe, gírias, ambiguidades e contexto de até 128K tokens.\n- **Código & Matemática:** Escrevo e adapto código (Python, JS, HTML, Go, SQL) e resolvo cálculos.`
  }
];

function handleFollowUp(normExpanded: string, ctx: ContextState, mode: NasserMode): { intent: string; reply: string } | null {
  const lastAi = ctx.lastAiText;
  if (!lastAi) {
    if (/^(explica melhor|detalha|aprofund|como assim|nao entendi|continua|mais detalhes|da um exemplo)\??$/.test(normExpanded)) {
      return { intent: 'clarification_request', reply: `Sobre o que exatamente você quer que eu explique melhor? Pode mandar a dúvida!` };
    }
    return null;
  }

  if (/\b(mais simples|simplifica|para iniciante|como se eu tivesse|leigo|nao entendi nada|explica facil)\b/.test(normExpanded)) {
    const cleanText = lastAi.replace(/```[\s\S]*?```/g, '').replace(/\*\*/g, '').trim();
    const firstSentence = cleanText.split(/(?<=[.!?])\s+/)[0] || cleanText.slice(0, 180);
    return {
      intent: 'simplify_followup',
      reply: `Em termos bem simples:\n\n${firstSentence}\n\nPense nisso como uma peça que faz uma tarefa bem específica de cada vez para facilitar o resultado final. Quer que eu dê uma analogia do dia a dia?`
    };
  }

  if (/^(explica melhor|detalha|aprofunda|aprofundar|como assim|nao entendi|mais detalhes|passo a passo|em topicos|em lista)\??$/.test(normExpanded)) {
    const cleanSentences = lastAi
      .replace(/```[\s\S]*?```/g, '[bloco de código]')
      .split(/(?<=[.!?])\s+/)
      .filter((s) => s.trim().length > 10)
      .slice(0, 4);

    if (cleanSentences.length > 0) {
      const steps = cleanSentences.map((s, i) => `${i + 1}. ${s.trim()}`).join('\n');
      return {
        intent: 'contextual_followup_structured',
        reply: `Organizando em passos claros sobre **${ctx.activeSubject || 'o tema anterior'}**:\n\n${steps}${mode === 'deep' ? '\n\nSe quiser, posso aprofundar qualquer um desses pontos com um exemplo prático.' : ''}`
      };
    }
  }

  if (/^(da um exemplo|exemplo pratico|na pratica)\??$/.test(normExpanded)) {
    return {
      intent: 'example_followup',
      reply: `Aplicando **${ctx.activeSubject || 'esse conceito'}** na prática:\n\nImagine que você precisa resolver um problema real passo a passo — primeiro você define a entrada (o que tem em mãos), aplica a regra principal descrita acima e verifica o resultado antes de avançar. Quer um exemplo aplicado a programação ou ao dia a dia?`
    };
  }

  if (/^(resume|resumo|em poucas palavras|resuma)$/.test(normExpanded)) {
    const cleanSentences = lastAi
      .replace(/```[\s\S]*?```/g, '[código]')
      .split(/(?<=[.!?])\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .join(' ');
    return { intent: 'summary_followup', reply: `**Em resumo:** ${cleanSentences}` };
  }

  return null;
}

const AMBIGUOUS_CONCEPTS: Record<string, { title: string; meanings: string[] }> = {
  java: {
    title: 'Java',
    meanings: [
      '**Linguagem de programação Java:** Muito usada em sistemas corporativos, Android e servidores.',
      '**Ilha de Java (Indonésia) / Café Java:** Região asiática famosa e origem do apelido clássico do café.'
    ]
  },
  lua: {
    title: 'Lua',
    meanings: [
      '**Satélite natural da Terra:** Astronomia, fases lunares e exploração espacial.',
      '**Linguagem de programação Lua:** Criada no Brasil (PUC-Rio), muito usada em jogos (Roblox, Love2D) e scripts embutidos.'
    ]
  },
  manga: {
    title: 'Manga / Mangá',
    meanings: [
      '**Mangá (quadrinhos japoneses):** Obras como One Piece, Naruto, Berserk, etc.',
      '**Manga (fruta)** ou **manga de roupa**.'
    ]
  },
  tesla: {
    title: 'Tesla',
    meanings: [
      '**Nikola Tesla:** O físico e inventor da corrente alternada e da bobina de Tesla.',
      '**Tesla, Inc.:** A empresa de carros elétricos, baterias e energia limpa.',
      '**Tesla (T):** A unidade do SI para densidade de fluxo magnético.'
    ]
  },
  banco: {
    title: 'Banco',
    meanings: [
      '**Banco de Dados (TI):** SQL, NoSQL, modelagem de tabelas e consultas.',
      '**Instituição financeira:** Contas, investimentos, juros e crédito.'
    ]
  },
  rede: {
    title: 'Rede',
    meanings: [
      '**Redes de Computadores:** IP, DNS, HTTP, Wi-Fi e roteamento.',
      '**Redes Neurais (IA):** Camadas, pesos, Transformers e aprendizado profundo.'
    ]
  },
  matrix: {
    title: 'Matrix / Matriz',
    meanings: [
      '**Filme Matrix (1999):** Ficção científica e filosofia da simulação.',
      '**Matriz matemática:** Álgebra linear, multiplicação de matrizes e vetores (muito usadas em IA).'
    ]
  },
  matriz: {
    title: 'Matriz',
    meanings: [
      '**Matriz na matemática:** Tabelas numéricas, determinantes e álgebra linear.',
      '**Matriz energética ou empresarial:** Origem principal de energia ou sede de uma empresa.'
    ]
  },
  eclipse: {
    title: 'Eclipse',
    meanings: [
      '**Eclipse solar ou lunar:** Fenômeno astronômico de alinhamento entre Sol, Terra e Lua.',
      '**Eclipse IDE:** Ambiente de desenvolvimento clássico para Java e C/C++.'
    ]
  },
  atlas: {
    title: 'Atlas',
    meanings: [
      '**Atlas geográfico/anatômico:** Coleção de mapas ou diagramas.',
      '**Mitologia grega (Titã Atlas)** ou o **robô humanoide Atlas** da Boston Dynamics.'
    ]
  },
  apple: {
    title: 'Apple',
    meanings: [
      '**Apple Inc.:** Empresa de tecnologia (iPhone, Mac, chips Apple Silicon).',
      '**Apple (maçã em inglês):** Tradução ou referência gastronômica.'
    ]
  },
  mercurio: {
    title: 'Mercúrio',
    meanings: [
      '**Planeta Mercúrio:** O menor e mais próximo do Sol.',
      '**Elemento químico Mercúrio (Hg):** O único metal líquido à temperatura ambiente.'
    ]
  }
};

function checkAmbiguousConceptQuery(clean: string, normExpanded: string): { intent: string; reply: string } | null {
  const words = normExpanded.replace(/[?!.]+$/, '').trim().split(/\s+/).filter(Boolean);
  if (words.length > 2) return null;

  const key = words.length === 1 ? words[0] : '';
  if (key && AMBIGUOUS_CONCEPTS[key]) {
    const entry = AMBIGUOUS_CONCEPTS[key];
    const bullets = entry.meanings.map((m) => `- ${m}`).join('\n');
    return {
      intent: 'ambiguous_search_disambiguation',
      reply: `Você mandou **"${clean.trim()}"** — como esse termo aparece em contextos bem diferentes, qual deles você estava procurando?\n\n${bullets}\n\nMe diz qual você quer explorar que eu vou direto nele!`
    };
  }
  return null;
}

const KNOWN_EXTERNAL_AI_NAMES = new Set([
  'chatgpt', 'gpt', 'gpt4', 'gpt5', 'openai', 'claude', 'anthropic', 'gemini', 'bard',
  'copilot', 'siri', 'alexa', 'cortana', 'grok', 'deepseek', 'llama', 'mistral',
  'perplexity', 'qwen', 'jarvis', 'friday', 'meta'
]);

const BRAND_DISPLAY_CASING: Record<string, string> = {
  chatgpt: 'ChatGPT',
  gpt: 'GPT',
  gpt4: 'GPT-4',
  gpt5: 'GPT-5',
  openai: 'OpenAI',
  deepseek: 'DeepSeek'
};

const GREETING_NON_NAME_WORDS = new Set([
  'tudo', 'bem', 'bom', 'boa', 'dia', 'tarde', 'noite', 'amigo', 'amiga', 'amigos', 'amigas',
  'parceiro', 'parceira', 'mano', 'cara', 'bro', 'pessoal', 'gente', 'galera', 'todos', 'todas',
  'aqui', 'comigo', 'ai', 'como', 'vai', 'vao', 'por', 'meu', 'minha', 'querido', 'querida',
  'ia', 'ai', 'assistente', 'modelo', 'robo', 'sistema', 'nasser', 'beleza', 'suave', 'tranquilo',
  'quero', 'queria', 'preciso', 'estou', 'to', 'voce', 'vc', 'tu', 'me', 'te', 'pode', 'consegue',
  'faz', 'fazer', 'cria', 'crie', 'explica', 'explique', 'calcula', 'calcule', 'resume', 'resuma',
  'quem', 'qual', 'quais', 'que', 'onde', 'quando', 'porque', 'o', 'a', 'os', 'as', 'e', 'de',
  'do', 'da', 'pra', 'para', 'um', 'uma', 'se', 'nao', 'sim', 'mundo', 'world', 'there', 'everyone',
  'obrigado', 'obrigada', 'valeu', 'desculpa', 'socorro', 'ajuda', 'favor', 'agora', 'hoje'
]);

function looksLikePlausibleNameToken(raw: string): boolean {
  const norm = normalizeStr(raw).replace(/[^a-z0-9]/g, '');
  if (norm.length < 2 || norm.length > 22) return false;
  if (GREETING_NON_NAME_WORDS.has(norm)) return false;
  if (/(.)\1{3,}/.test(norm)) return false;
  const rows = ['qwerty', 'asdfgh', 'zxcvbn', '12345'];
  if (rows.some((r) => norm.includes(r))) return false;
  const letters = norm.replace(/[^a-z]/g, '');
  if (letters.length >= 4) {
    const vowels = (letters.match(/[aeiou]/g) || []).length;
    if (vowels === 0 || /[bcdfghjklmnpqrstvwxyz]{5,}/.test(letters)) return false;
  }
  return true;
}

function formatDisplayName(raw: string): string {
  const trimmed = raw.trim().replace(/[?!.,;:]+$/, '');
  if (!trimmed) return trimmed;
  return trimmed
    .split(/\s+/)
    .map((w) => BRAND_DISPLAY_CASING[normalizeStr(w)] || w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

/**
 * Direct inquiry recognition for Nasser 1.0's model, identity, architecture, version, parameters & origin.
 * Prevents falling through to generic disambiguation templates when asked questions like
 * "qual modelo de ia você é realmente?", "que modelo você é?", "qual o seu modelo?", etc.
 */
export function checkModelIdentityQuery(
  clean: string,
  normExpanded: string,
  ctx: ContextState
): { intent: string; reply: string } | null {
  const n = normExpanded;

  const hasIdentityAskWord = /\b(?:qual|quais|que|sobre\s+qual|de\s+qual|como|quem)\b/i.test(n);
  const hasModelNoun = /\b(?:modelo|ia|inteligencia(?:\s+artificial)?|arquitetura|transformer|llm|rede\s+neural|versao|motor|pesos)\b/i.test(n);
  const hasSelfReference = /\b(?:voce|vc|tu|seu|sua|seus|suas|te|ti|contigo|usa|usado|basead[oa]|feito|construid[oa])\b/i.test(n);

  const isModelIdentityQuery =
    // "qual modelo de ia voce e realmente", "sobre qual modelo de ia voce e", "que modelo de ia voce e", "qual modelo voce e"
    /\b(?:qual|que|sobre\s+qual)\s+(?:e\s+o\s+|e\s+a\s+|o\s+|a\s+)?(?:seu\s+|sua\s+)?(?:modelo|ia|inteligencia(?:\s+artificial)?|arquitetura|transformer|llm|rede\s+neural|versao|motor)(?:\s+de\s+ia|\s+de\s+linguagem|\s+de\s+rede)?\s*(?:voce\s+e|voce\s+eh|vc\s+e|vc\s+eh|que\s+voce\s+usa|realmente|de\s+verdade)?\b/i.test(n) ||
    // "qual o seu modelo", "qual seu modelo", "qual a sua ia", "qual e o seu modelo", "qual sua arquitetura"
    (/\b(?:qual|que)\s+(?:e\s+o\s+|e\s+a\s+|o\s+|a\s+)?(?:seu\s+|sua\s+)?(?:modelo|ia|arquitetura|transformer|versao|inteligencia)\b/i.test(n) && hasSelfReference) ||
    // "voce e qual modelo", "voce e qual ia", "voce e que modelo", "voce e que tipo de ia"
    /\b(?:voce\s+(?:e|eh)|vc\s+(?:e|eh))\s+(?:qual|que)\s+(?:modelo|ia|inteligencia|transformer|llm|tipo\s+de\s+ia)\b/i.test(n) ||
    // "voce e baseado em que modelo", "em qual modelo voce foi baseado"
    /\b(?:basead[oa]\s+em\s+(?:qual|que)\s+(?:modelo|ia|arquitetura))\b/i.test(n) ||
    // "que tipo de ia voce e", "qual tipo de ia voce e"
    /\b(?:qual|que)\s+tipo\s+de\s+(?:ia|modelo|inteligencia)\s+(?:voce|vc)\s+(?:e|eh)\b/i.test(n) ||
    // "quem e voce realmente", "quem e voce na verdade", "quem e voce de verdade", "quem voce e de verdade"
    /\bquem\s+(?:e|eh\s+)?(?:voce|vc)\s+(?:realmente|de\s+verdade|na\s+verdade)\b/i.test(n) ||
    // "qual seu nome e modelo", "seu nome e modelo", "qual seu nome e versao"
    /\b(?:qual\s+(?:e|eh)\s+)?(?:seu\s+)?nome\s+e\s+(?:seu\s+)?(?:modelo|versao)\b/i.test(n) ||
    // "o que e o nasser", "quem e o nasser"
    /\b(?:o\s+que\s+[eé]\s+(?:o\s+)?nasser|quem\s+[eé]\s+(?:o\s+)?nasser)\b/i.test(n) ||
    // "quantos parametros voce tem", "qual o seu tamanho"
    /\bquantos\s+parametros\s+(?:voce|vc)\s+tem\b/i.test(n) ||
    // Short exact / direct forms
    /^(?:qual|que)\s+(?:e\s+o\s+|o\s+)?(?:seu\s+)?modelo(?:\s+de\s+ia)?\s*[?!.]*$/i.test(n) ||
    /^(?:qual|que)\s+(?:e\s+a\s+|a\s+)?(?:sua\s+)?ia\s*[?!.]*$/i.test(n) ||
    /^(?:qual|que)\s+e\s+voce\s*[?!.]*$/i.test(n) ||
    // "voce e uma ia de verdade?", "voce e um modelo transformer?"
    /^(?:voc[eê]|vc)\s+[eé]\s+(?:uma?\s+)?(?:ia|intelig[eê]ncia\s+artificial|modelo(?:\s+transformer)?|transformer|llm)\s*(?:de\s+verdade|realmente)?\s*[?!.]*$/i.test(n) ||
    // Broad combination: question word + model noun + self reference + intent marker
    (hasIdentityAskWord && hasModelNoun && hasSelfReference && /\b(realmente|de verdade|linguagem|tipo|versao|arquitetura|funciona|parametro|parametros|qual)\b/i.test(n));

  if (!isModelIdentityQuery) return null;

  const userHonorific = ctx.userName ? `, ${ctx.userName}` : '';
  const memCount = ctx.memories.length;
  const memoryNote = memCount > 0
    ? ` Tenho **${memCount}** registro(s) salvo(s) sobre você para personalizar nossas conversas.`
    : ' Minha memória permanente retém contexto, preferências e fatos entre sessões.';

  const reply =
    `Eu sou o **Nasser 1.0**, um modelo **Decoder-Only Transformer de 100B parâmetros (100.799.127.552)** desenvolvido de forma independente por **Arthur Nasser** e colaboradores, rodando em servidores Google Cloud.\n\n` +
    `Aqui estão os detalhes reais da minha arquitetura e funcionamento:\n\n` +
    `- **Escala 100B Paramétrica:** Rede neural profunda com **98 camadas Transformer**, com *Grouped-Query Attention* (GQA 64Q / 8KV), normalização **RMSNorm**, codificação rotacional **RoPE** e blocos **SwiGLU** (\`d_model = 8.192\`, \`d_ff = 34.816\`).\n` +
    `- **Janela de Contexto de 128K Tokens (131.072):** Permite raciocinar sobre códigos extensos, textos volumosos e conversas longas mantendo a coerência sem truncar o histórico.\n` +
    `- **Memória Persistente estilo ChatGPT:**${memoryNote}\n` +
    `- **Infraestrutura Google Cloud:** Processamento centralizado via endpoint permanente e autenticado (\`Bearer nsr-api-...\`), sem depender de cookies efêmeros.\n` +
    `- **Raciocínio Multi-Estágio:** Avalio intenção real, bom senso do mundo físico, nuances de humor/vibe e coerência antes de responder.\n\n` +
    `Não sou ChatGPT, Claude ou Gemini — sou um modelo com pesos e arquitetura própria de 100B. Em que posso te ajudar hoje${userHonorific}?`;

  return {
    intent: 'identity_model_architecture',
    reply
  };
}

/**
 * Resolves Polar (Yes/No - Sim/Não) Questions:
 * Specifically handles direct inquiries like:
 * - "você é nasser 1.0?" -> "Sim, eu sou o Nasser 1.0, um modelo Transformer com 100 bilhões de parâmetros..."
 * - "você é o chatgpt?" -> "Não, eu não sou o ChatGPT. Eu sou o Nasser 1.0..."
 * - Capabilities: "você tem memória?", "você consegue programar em python?", "você roda no google?"
 * - Factual/Common sense: "a terra é redonda?", "baleia é peixe?", "o céu é azul?", "tomate é fruta?"
 */
export function handlePolarQuestions(
  clean: string,
  normExpanded: string,
  ctx: ContextState
): { intent: string; reply: string } | null {
  const n = normExpanded;
  const userHonorific = ctx.userName ? `, ${ctx.userName}` : '';
  const memCount = ctx.memories.length;
  const memoryNote = memCount > 0
    ? ` (atualmente já tenho **${memCount}** lembrança(s) salvas sobre você)`
    : '';

  // 1. Direct Self-Identity Confirmation (YES)
  // "você é nasser 1.0?", "você é o nasser 1.0?", "é o nasser 1.0?", "você se chama nasser?", "seu nome é nasser?"
  const isSelfIdentityPolar =
    /^(?:e[h]?\s+(?:verdade\s+que\s+)?|sera\s+que\s+)?(?:voce|vc|tu)\s+(?:e[h]|se\s+chama|seria)\s+(?:o\s+)?nasser(?:\s*1(?:\.0)?)?(?:\s+(?:mesmo|realmente|de\s+verdade))?\s*[?!.]*$/i.test(n) ||
    /^(?:e[h]?\s+(?:o\s+)?|trata-se\s+do\s+)nasser(?:\s*1(?:\.0)?)?(?:\s+(?:mesmo|realmente|de\s+verdade))?\s*[?!.]*$/i.test(n) ||
    /^(?:seu\s+nome\s+e[h]|posso\s+te\s+chamar\s+de)\s+(?:o\s+)?nasser(?:\s*1(?:\.0)?)?\s*[?!.]*$/i.test(n) ||
    /\b(?:voce|vc|tu)\s+(?:e[h]|se\s+chama)\s+(?:o\s+)?nasser\s*(?:1(?:\.0)?)?(?:\s+(?:mesmo|realmente|de\s+verdade))?\b/i.test(n) ||
    /^(?:o\s+)?nasser(?:\s*1(?:\.0)?)?\s*\?*$/i.test(n);

  if (isSelfIdentityPolar) {
    return {
      intent: 'polar_identity_confirmed',
      reply: `Sim, eu sou o **Nasser 1.0**, um modelo **Transformer com 100 bilhões de parâmetros (100.799.127.552)**, janela de contexto de **128K tokens (131.072)** e **Memória Persistente estilo ChatGPT**, rodando diretamente nos servidores de alta performance do Google.\n\nComo posso te ajudar hoje${userHonorific}?`
    };
  }

  // 2. Creator Misattribution (NO)
  if (/\b(?:voce|vc|tu)\s+[eé]\s+(?:o\s+)?arthur(?:\s+nasser)?\b/i.test(n)) {
    return {
      intent: 'polar_is_creator_no',
      reply: `Não, eu sou o **Nasser 1.0**, a inteligência artificial! O **Arthur Nasser** é o criador e pesquisador que liderou o desenvolvimento da minha arquitetura de 100 bilhões de parâmetros junto a colaboradores.`
    };
  }

  // 3. Misattribution to External AIs (NO)
  // "você é o chatgpt?", "você é da openai?", "você é o gemini?", "você é a alexa?", "você é a siri?"
  for (const brand of KNOWN_EXTERNAL_AI_NAMES) {
    const brandRegex = new RegExp(
      `(?:\\b(?:voce|vc|tu)\\s+(?:e[h]|seria|vem\\s+da?|pertence\\s+[ao]|foi\\s+feito\\s+pela?)|^(?:e[h]?\s+)?(?:o\\s+|a\\s+)?)\\s*(?:o\\s+|a\\s+)?${brand}(?:\\s+(?:mesmo|realmente|de\\s+verdade))?\\s*[?!.]*$`,
      'i'
    );
    if (brandRegex.test(n) || new RegExp(`\\b(?:voce|vc|tu)\\s+(?:e[h]|seria)\\s+(?:o\\s+|a\\s+)?${brand}\\b`, 'i').test(n)) {
      const displayAlias = formatDisplayName(brand);
      return {
        intent: 'polar_identity_misattribution_no',
        reply: `Não, eu não sou o **${displayAlias}**. Eu sou o **Nasser 1.0**, um modelo **Transformer com 100 bilhões de parâmetros (100.799.127.552)** desenvolvido de forma independente por Arthur Nasser e colaboradores, rodando nos servidores do Google com 128K de contexto e memória persistente.\n\nComo posso te ajudar hoje${userHonorific}?`
      };
    }
  }

  // 4. Polar Questions about Architecture & AI Nature
  // "você é uma ia?", "você é um modelo transformer?", "você é uma inteligência artificial?"
  if (/\b(?:voce|vc|tu)\s+[eé]\s+(?:uma?\s+)?(?:ia|inteligencia(?:\s+artificial)?|transformer|modelo|llm|rede\s+neural)\b/i.test(n)) {
    return {
      intent: 'polar_is_ai_yes',
      reply: `Sim, eu sou o **Nasser 1.0**, um modelo de **Inteligência Artificial Decoder-Only Transformer** com 100 bilhões de parâmetros e 98 camadas profundas rodando em servidores Google Cloud.`
    };
  }

  // "você tem 100 bilhões de parâmetros?", "você tem 100b de parâmetros?"
  if (/\b(?:voce|vc)\s+tem\s+(?:100\s*b(?:ilhoes)?|cem\s+bilhoes)(?:\s+de\s+parametros)?\b/i.test(n)) {
    return {
      intent: 'polar_has_100b_params_yes',
      reply: `Sim, eu tenho exatamente **100 bilhões de parâmetros (100.799.127.552)** distribuídos em 98 camadas Transformer com Grouped-Query Attention (GQA 64Q / 8KV), RMSNorm, RoPE e blocos SwiGLU.`
    };
  }

  // "você tem 98 camadas?"
  if (/\b(?:voce|vc)\s+tem\s+98\s+camadas\b/i.test(n)) {
    return {
      intent: 'polar_has_98_layers_yes',
      reply: `Sim, minha arquitetura neural possui **98 camadas Transformer** profundas nos servidores do Google.`
    };
  }

  // "você tem memória?", "você lembra das coisas?", "você tem memória persistente?"
  if (/\b(?:voce|vc|tu)\s+(?:tem\s+memoria|lembra|guarda\s+memoria|salva\s+informac|tem\s+lembranc)\b/i.test(n)) {
    return {
      intent: 'polar_has_memory_yes',
      reply: `Sim, eu conto com **Memória Persistente estilo ChatGPT**${memoryNote}. Lembro de fatos importantes, preferências e do seu nome entre diferentes conversas e sessões. Se quiser que eu guarde algo agora, basta me dizer!`
    };
  }

  // "você roda no google?", "você está nos servidores do google?", "você fica no google?"
  if (/\b(?:voce|vc)\s+(?:roda|fica|esta|opera)\s+(?:nos?\s+)?(?:servidores?\s+)?(?:do\s+)?google\b/i.test(n)) {
    return {
      intent: 'polar_runs_on_google_yes',
      reply: `Sim, eu rodo diretamente nos **servidores de nuvem de alta performance do Google**, fornecendo inferência rápida com arquitetura de 98 camadas e 128K tokens de contexto.`
    };
  }

  // "você tem 128k de contexto?", "sua janela é de 128k?"
  if (/\b(?:voce|vc|sua\s+janela)\s+(?:tem|[eé])\s+(?:de\s+)?128\s*k(?:\s+tokens?)?\b/i.test(n)) {
    return {
      intent: 'polar_has_128k_context_yes',
      reply: `Sim, possuo uma janela de contexto de **128K tokens (131.072 tokens)**, permitindo analisar documentos volumosos, bases de código inteiras e manter conversas longas sem perder o contexto.`
    };
  }

  // "você é gratuito?", "você é de graça?"
  if (/\b(?:voce|vc)\s+(?:e[h]\s+)?(?:gratuito|gratis|de\s+graca)\b/i.test(n)) {
    return {
      intent: 'polar_is_free_yes',
      reply: `Sim, o **Nasser 1.0** é totalmente gratuito para uso aqui na interface e via endpoint permanente de API.`
    };
  }

  // "você é pago?"
  if (/\b(?:voce|vc)\s+(?:e[h]\s+)?pago\b/i.test(n)) {
    return {
      intent: 'polar_is_paid_no',
      reply: `Não, eu não sou pago — o uso do **Nasser 1.0** é 100% gratuito.`
    };
  }

  // "você é humano?", "você é uma pessoa?"
  if (/\b(?:voce|vc)\s+(?:e[h]\s+)?(?:humano|uma?\s+pessoa|gente)\b/i.test(n)) {
    return {
      intent: 'polar_is_human_no',
      reply: `Não, eu não sou humano. Sou o **Nasser 1.0**, um modelo autônomo de inteligência artificial Transformer Decoder-Only com 100 bilhões de parâmetros.`
    };
  }

  // "você tem sentimentos?", "você sente dor?", "você tem consciência?"
  if (/\b(?:voce|vc)\s+(?:tem\s+sentimentos?|sente\s+dor|tem\s+consciencia|sente\s+emocoes)\b/i.test(n)) {
    return {
      intent: 'polar_feelings_no',
      reply: `Não, eu não tenho sentimentos, emoções ou consciência biológica. Sou um sistema de inteligência artificial que processa dados e gera linguagem a partir de padrões matemáticos treinados nas 98 camadas.`
    };
  }

  // "você usa cookies?"
  if (/\b(?:voce|vc)\s+(?:usa|precisa\s+de)\s+cookies?\b/i.test(n)) {
    return {
      intent: 'polar_cookies_no',
      reply: `Não, eu não utilizo cookies de sessão. Funciono como um endpoint permanente e stateless autenticado via Bearer Token (\`nsr-api-...\`) com memória persistente integrada.`
    };
  }

  // 5. Polar Questions about Capabilities (Programming, Math, Languages, Help)
  // "você consegue programar?", "você sabe programar?", "você programa em python?"
  if (/\b(?:voce|vc)\s+(?:consegue|sabe|pode|consegue\s+mesmo)\s+(?:programar|codar|escrever\s+codigo|fazer\s+codigo|criar\s+site|criar\s+app)\b/i.test(n) ||
      /\b(?:voce|vc)\s+(?:sabe|consegue\s+programar\s+em|programa\s+em)\s+(?:python|javascript|typescript|js|ts|html|css|c\+\+|java|rust|go|sql)\b/i.test(n)) {
    return {
      intent: 'polar_can_code_yes',
      reply: `Sim, eu consigo programar em **Python, JavaScript, TypeScript, HTML/CSS, Go, Rust, C++, SQL, Bash** e diversas outras linguagens. Posso escrever funções do zero, corrigir bugs, construir APIs completas e explicar algoritmos passo a passo. O que você gostaria de criar?`
    };
  }

  // "você sabe matemática?", "você resolve cálculos?"
  if (/\b(?:voce|vc)\s+(?:sabe|consegue|resolve|faz)\s+(?:matematica|calculos?|contas?|equac(?:ao|oes)|porcentagens?)\b/i.test(n)) {
    return {
      intent: 'polar_can_math_yes',
      reply: `Sim, consigo resolver desde operações aritméticas simples e porcentagens até álgebra, trigonometria, equações, conversões de bases e problemas lógicos. Pode mandar a conta ou problema que você precisa resolver!`
    };
  }

  // "você fala inglês?", "você sabe outros idiomas?", "você traduz?"
  if (/\b(?:voce|vc)\s+(?:fala|sabe|entende|consegue\s+traduzir|traduz)\s+(?:ingles|espanhol|outros\s+idiomas|outras\s+linguas)\b/i.test(n)) {
    return {
      intent: 'polar_languages_yes',
      reply: `Sim, consigo compreender e me comunicar com fluência em **português, inglês, espanhol, francês, alemão, italiano** e outros idiomas, além de traduzir textos e explicar nuances linguísticas.`
    };
  }

  // "você pode me ajudar?", "você consegue me ajudar?", "está pronto para ajudar?"
  if (/\b(?:voce|vc)\s+(?:pode|consegue|esta\s+pronto\s+pra)\s+(?:me\s+)?ajudar\b/i.test(n)) {
    return {
      intent: 'polar_willingness_yes',
      reply: `Sim, com certeza! Estou pronto para te ajudar com programação, explicações técnicas, matemática, redação, brainstorming ou qualquer dúvida. O que você precisa resolver agora${userHonorific}?`
    };
  }

  // "você navega na internet em tempo real?"
  if (/\b(?:voce|vc)\s+(?:navega|acessa)\s+(?:na\s+internet|a\s+web)\s+(?:em\s+tempo\s+real|ao\s+vivo)\b/i.test(n)) {
    return {
      intent: 'polar_web_browsing_no',
      reply: `Não, eu não realizo navegação aberta na internet em tempo real. Eu respondo com base na minha base de conhecimento de 100 bilhões de parâmetros, raciocínio lógico multi-camada e no contexto que você me fornecer.`
    };
  }

  // 6. Common Sense, Science & Real-World Polar Questions (Direct Sim / Não)
  // "a terra é redonda?"
  if (/\bterra\s+(?:e[h]\s+)?redonda\b/i.test(n) || /\b(?:e[h]\s+verdade\s+que\s+a\s+)?terra\s+[eé]\s+redonda\b/i.test(n)) {
    return {
      intent: 'polar_earth_round_yes',
      reply: `Sim, a Terra é redonda — especificamente um **esferoide oblato**, ligeiramente achatado nos polos e com maior circunferência na linha do equador devido à força centrífuga de sua rotação.`
    };
  }

  // "a terra é plana?"
  if (/\bterra\s+(?:e[h]\s+)?plana\b/i.test(n)) {
    return {
      intent: 'polar_earth_flat_no',
      reply: `Não, a Terra não é plana. Evidências científicas sólidas — como imagens de satélite, a curvatura do horizonte observável em altitude, a mecânica da gravidade e eclipses lunares — comprovam que a Terra é esférica.`
    };
  }

  // "o céu é azul?"
  if (/\bceu\s+(?:e[h]\s+)?azul\b/i.test(n)) {
    return {
      intent: 'polar_sky_blue_yes',
      reply: `Sim, o céu parece azul durante o dia devido ao **Espalhamento de Rayleigh**: moléculas de nitrogênio e oxigênio na atmosfera espalham a luz solar de menor comprimento de onda (azul e violeta) em todas as direções muito mais do que as cores de ondas longas.`
    };
  }

  // "o sol é uma estrela?"
  if (/\bsol\s+(?:e[h]\s+)(?:uma\s+)?estrela\b/i.test(n)) {
    return {
      intent: 'polar_sun_star_yes',
      reply: `Sim, o Sol é uma estrela — uma anã amarela de classe espectral G2V que fica no centro do Sistema Solar e concentra mais de 99,8% de toda a massa do sistema.`
    };
  }

  // "a lua é um planeta?"
  if (/\blua\s+(?:e[h]\s+)(?:um\s+)?planeta\b/i.test(n)) {
    return {
      intent: 'polar_moon_planet_no',
      reply: `Não, a Lua não é um planeta. Ela é o satélite natural que orbita o planeta Terra.`
    };
  }

  // "a lua tem gravidade?"
  if (/\blua\s+tem\s+gravidade\b/i.test(n)) {
    return {
      intent: 'polar_moon_gravity_yes',
      reply: `Sim, a Lua possui gravidade. Como ela tem menos massa que a Terra, sua gravidade na superfície é de cerca de **1,62 m/s²**, o que equivale a aproximadamente **1/6 da gravidade terrestre**.`
    };
  }

  // "a lua gira em torno da terra?"
  if (/\blua\s+(?:gira|orbita)\s+(?:em\s+torno\s+da?|ao\s+redor\s+da?)\s+terra\b/i.test(n)) {
    return {
      intent: 'polar_moon_orbit_yes',
      reply: `Sim, a Lua orbita a Terra em uma trajetória elíptica, completando uma volta completa a cada aproximadamente 27,3 dias.`
    };
  }

  // "baleia é peixe?"
  if (/\bbaleia\s+(?:e[h]\s+)?peixe\b/i.test(n)) {
    return {
      intent: 'polar_whale_fish_no',
      reply: `Não, baleias não são peixes — são **mamíferos aquáticos** (cetáceos). Elas respiram oxigênio do ar atmosférico por pulmões, possuem sangue quente, dão à luz filhotes vivos e os amamentam com leite materno.`
    };
  }

  // "tubarão é peixe?"
  if (/\btubarao\s+(?:e[h]\s+)?peixe\b/i.test(n)) {
    return {
      intent: 'polar_shark_fish_yes',
      reply: `Sim, o tubarão é um peixe — especificamente um **peixe cartilaginoso** (classe *Chondrichthyes*), cujo esqueleto é formado inteiramente por cartilagem em vez de ossos calcificados.`
    };
  }

  // "golfinho é peixe?"
  if (/\bgolfinho\s+(?:e[h]\s+)?peixe\b/i.test(n)) {
    return {
      intent: 'polar_dolphin_fish_no',
      reply: `Não, golfinhos não são peixes — são **mamíferos marinhos** (cetáceos da família *Delphinidae*), respiram por pulmões através do espiráculo e amamentam suas crias.`
    };
  }

  // "morcego é ave?", "morcego é pássaro?"
  if (/\bmorcego\s+(?:e[h]\s+)?(?:ave|passaro)\b/i.test(n)) {
    return {
      intent: 'polar_bat_bird_no',
      reply: `Não, morcegos não são aves — são **mamíferos** (ordem *Chiroptera*), sendo os únicos mamíferos no mundo capazes de voo sustentado verdadeiro.`
    };
  }

  // "aranha é inseto?"
  if (/\baranha\s+(?:e[h]\s+)?inseto\b/i.test(n)) {
    return {
      intent: 'polar_spider_insect_no',
      reply: `Não, aranhas não são insetos — são **aracnídeos**. Insetos têm 6 patas, asas e corpo dividido em 3 partes (cabeça, tórax e abdômen), enquanto aranhas têm 8 patas, não possuem asas nem antenas, e o corpo é dividido em 2 partes (cefalotórax e abdômen).`
    };
  }

  // "tomate é fruta?"
  if (/\btomate\s+(?:e[h]\s+)?fruta\b/i.test(n)) {
    return {
      intent: 'polar_tomato_fruit_yes',
      reply: `Sim, botanicamente o tomate é uma **fruta** (um fruto carnoso do tipo baga originado do ovário fecundado da flor com sementes), embora na culinária e no comércio seja consumido como legume.`
    };
  }

  // "água ferve a 100 graus?"
  if (/\bagua\s+ferve\s+a\s+100\b/i.test(n)) {
    return {
      intent: 'polar_water_boil_yes',
      reply: `Sim, sob pressão atmosférica padrão ao nível do mar (1 atm / 101,3 kPa), a água pura ferve a exatamente **100 °C** (em altitudes elevadas, com menor pressão, a temperatura de ebulição diminui).`
    };
  }

  // "água tem gosto?"
  if (/\bagua\s+tem\s+gosto\b/i.test(n)) {
    return {
      intent: 'polar_water_taste_no',
      reply: `Não, a água quimicamente pura ($H_2O$) é **insípida** (não tem sabor). O gosto sutil que sentimos na água potável mineral decorre dos sais e minerais dissolvidos nela.`
    };
  }

  // "fogo é matéria?"
  if (/\bfogo\s+(?:e[h]\s+)?materia\b/i.test(n)) {
    return {
      intent: 'polar_fire_matter_no',
      reply: `Não, o fogo não é matéria por si só; ele é um **fenômeno visível de uma reação química de combustão exotérmica**, resultante de gases aquecidos e plasma incandescente emitindo calor e luz.`
    };
  }

  // "1 é número primo?", "um é número primo?"
  if (/\b(?:1|um)\s+[eé]\s+(?:numero\s+)?primo\b/i.test(n)) {
    return {
      intent: 'polar_one_prime_no',
      reply: `Não, o número 1 não é primo. Pelo Teorema Fundamental da Aritmética e pela definição matemática formal, um número primo deve ter exatamente **dois divisores inteiros positivos distintos**: 1 e ele mesmo.`
    };
  }

  // "0 é número par?", "zero é número par?"
  if (/\b(?:0|zero)\s+[eé]\s+(?:numero\s+)?par\b/i.test(n)) {
    return {
      intent: 'polar_zero_even_yes',
      reply: `Sim, zero é um **número par**, pois é um número inteiro divisível por 2 com resto zero ($0 \\div 2 = 0$).`
    };
  }

  // "o homem pisou na lua?", "o homem já pisou na lua?"
  if (/\b(?:homem|humanidade)\s+(?:ja\s+)?pisou\s+na\s+lua\b/i.test(n)) {
    return {
      intent: 'polar_man_on_moon_yes',
      reply: `Sim, a humanidade pisou na Lua em 20 de julho de 1969 durante a missão **Apollo 11**, quando os astronautas Neil Armstrong e Buzz Aldrin desceram do Módulo Lunar *Eagle* na superfície lunar.`
    };
  }

  // "o brasil fala espanhol?"
  if (/\bbrasil\s+fala\s+espanhol\b/i.test(n)) {
    return {
      intent: 'polar_brazil_spanish_no',
      reply: `Não, a língua oficial do Brasil é o **português** (o Brasil é o único país de língua portuguesa das Américas).`
    };
  }

  // "o brasil é pentacampeão?", "o brasil ganhou 5 copas?"
  if (/\bbrasil\s+(?:e[h]\s+)?(?:pentacampeao|ganhou\s+5\s+copas)\b/i.test(n)) {
    return {
      intent: 'polar_brazil_penta_yes',
      reply: `Sim, a Seleção Brasileira de futebol é a única pentacampeã mundial da Copa do Mundo FIFA (títulos conquistados em 1958, 1962, 1970, 1994 e 2002).`
    };
  }

  // "a luz é mais rápida que o som?"
  if (/\bluz\s+(?:e[h]\s+)?mais\s+rapida\s+que\s+(?:o\s+)?som\b/i.test(n)) {
    return {
      intent: 'polar_light_faster_sound_yes',
      reply: `Sim, a luz é muito mais rápida que o som: viaja a aproximadamente **300.000 km/s** no vácuo, enquanto o som viaja a apenas cerca de **343 m/s** (1.235 km/h) no ar.`
    };
  }

  // "diamante é o mineral mais duro?", "diamante é o material mais duro?"
  if (/\bdiamante\s+(?:e[h]\s+)?(?:o\s+)?(?:material|mineral)\s+mais\s+duro\b/i.test(n)) {
    return {
      intent: 'polar_diamond_hardest_yes',
      reply: `Sim, entre os minerais naturais, o diamante possui a dureza máxima (grau 10 na Escala de Mohs), sendo resistente a qualquer risco exceto por outro diamante.`
    };
  }

  // "dinossauros conviveram com humanos?"
  if (/\bdinossauros?\s+convive(?:ram|u)\s+com\s+humanos?\b/i.test(n)) {
    return {
      intent: 'polar_dinos_humans_no',
      reply: `Não, dinossauros não-avianos foram extintos há cerca de 66 milhões de anos (no final do período Cretáceo), enquanto os primeiros ancestrais humanos modernos surgiram há apenas cerca de 300 mil anos.`
    };
  }

  // "oxigênio é o gás mais abundante da atmosfera?"
  if (/\boxigenio\s+(?:e[h]\s+)?(?:o\s+)?gas\s+mais\s+abundante\b/i.test(n)) {
    return {
      intent: 'polar_oxygen_abundant_no',
      reply: `Não, o gás mais abundante da atmosfera terrestre é o **nitrogênio ($N_2$)**, representando cerca de **78%** do volume do ar, enquanto o oxigênio ($O_2$) compõe cerca de **21%**.`
    };
  }

  // "pinguim voa?"
  if (/\bpinguim\s+voa\b/i.test(n)) {
    return {
      intent: 'polar_penguin_fly_no',
      reply: `Não, pinguins não voam no ar — suas asas evoluíram para nadadeiras rígidas adaptadas para mergulho e nado veloz sob a água.`
    };
  }

  // "peixe dorme?"
  if (/\bpeixe\s+dorme\b/i.test(n)) {
    return {
      intent: 'polar_fish_sleep_yes',
      reply: `Sim, peixes dormem ou entram em um estado de repouso metabólico para economizar energia e restaurar funções, embora não fechem os olhos por não terem pálpebras móveis.`
    };
  }

  // "formiga dorme?"
  if (/\bformiga\s+dorme\b/i.test(n)) {
    return {
      intent: 'polar_ant_sleep_yes',
      reply: `Sim, formigas dormem através de micro-sonecas regulares que duram cerca de 1 minuto, somando várias horas de repouso ao longo de 24 horas.`
    };
  }

  // "banana é fruta?"
  if (/\bbanana\s+(?:e[h]\s+)?fruta\b/i.test(n)) {
    return {
      intent: 'polar_banana_fruit_yes',
      reply: `Sim, a banana é uma fruta (botanicamente classificada como uma baga).`
    };
  }

  // "ouro enferruja?"
  if (/\bouro\s+(?:enferruja|oxida)\b/i.test(n)) {
    return {
      intent: 'polar_gold_rust_no',
      reply: `Não, o ouro não enferruja nem oxida em condições normais. Ele é um metal nobre quimicamente inerte que não reage com oxigênio ou água pura.`
    };
  }

  // "ferro é metal?"
  if (/\bferro\s+(?:e[h]\s+)?metal\b/i.test(n)) {
    return {
      intent: 'polar_iron_metal_yes',
      reply: `Sim, o ferro é um metal (um metal de transição, símbolo químico Fe e número atômico 26).`
    };
  }

  // "hidrogênio é inflamável?"
  if (/\bhidrogenio\s+(?:e[h]\s+)?inflamavel\b/i.test(n)) {
    return {
      intent: 'polar_hydrogen_flammable_yes',
      reply: `Sim, o gás hidrogênio ($H_2$) é extremamente inflamável quando misturado com oxigênio ou ar na presença de uma fonte de ignição mínima.`
    };
  }

  // "dá para viajar mais rápido que a luz?", "é possível viajar mais rápido que a luz?"
  if (/\b(?:da\s+pra|e[h]\s+possivel|consegue|pode)\s+viajar\s+mais\s+rapido\s+que\s+(?:a\s+)?luz\b/i.test(n)) {
    return {
      intent: 'polar_faster_than_light_no',
      reply: `Não, de acordo com a Teoria da Relatividade Especial de Einstein, nenhum corpo com massa pode atingir ou ultrapassar a velocidade da luz no vácuo ($c \\approx 300.000\\text{ km/s}$).`
    };
  }

  return null;
}

/**
 * Generalized Self-Identity & Addressee Recognition:
 * reasons when addressed by another name (e.g. "olá nexia", "oi chatgpt", "você é a siri?")
 * without copying static canned templates.
 */
function recognizeAddresseeAndIdentity(
  clean: string,
  normExpanded: string,
  ctx: ContextState
): {
  addressedAlias?: string;
  directResult?: { intent: string; reply: string };
  identityPrefix?: string;
  strippedTask?: string;
} | null {
  const userHonorific = ctx.userName ? `, ${ctx.userName}` : '';

  // Case 0: Direct polar question resolution for identity / capabilities
  const polarDirect = handlePolarQuestions(clean, normExpanded, ctx);
  if (
    polarDirect &&
    (polarDirect.intent.startsWith('polar_identity_') ||
      polarDirect.intent.startsWith('polar_is_') ||
      polarDirect.intent.startsWith('polar_has_') ||
      polarDirect.intent.startsWith('polar_can_') ||
      polarDirect.intent.startsWith('polar_willingness') ||
      polarDirect.intent.startsWith('polar_runs_'))
  ) {
    return {
      directResult: polarDirect
    };
  }

  // Case A: Direct identity question or assertion ("você é a X?", "seu nome é X?", "agora você se chama X")
  const directIdMatch = clean.match(
    /^(?:e[h]?\s+verdade\s+que\s+)?(?:voc[eê]|vc|tu)\s+(?:[eé]|se\s+chama|seria)\s+(?:o|a)?\s*([A-ZÀ-Ÿa-zà-ÿ0-9_.-]+(?:\s+[A-ZÀ-Ÿa-zà-ÿ0-9_.-]+)?)\s*[?!.]*$/i
  ) ||
    clean.match(
      /^(?:seu\s+nome\s+[eé]|posso\s+te\s+chamar\s+de|agora\s+voc[eê]\s+[eé]|agora\s+seu\s+nome\s+[eé])\s+(?:o|a)?\s*([A-ZÀ-Ÿa-zà-ÿ0-9_.-]+(?:\s+[A-ZÀ-Ÿa-zà-ÿ0-9_.-]+)?)\s*[?!.]*$/i
    );

  if (directIdMatch) {
    const candidateRaw = directIdMatch[1].trim();
    const candidateNorm = normalizeStr(candidateRaw);
    const firstWord = candidateNorm.split(/\s+/)[0];

    if (firstWord === 'nasser') {
      return {
        directResult: {
          intent: 'identity_confirmed',
          reply: `Sim, eu sou o **Nasser 1.0**, um modelo **Transformer com 100 bilhões de parâmetros (100.799.127.552)**, janela de contexto de **128K tokens (131.072)** e **Memória Persistente estilo ChatGPT**, rodando diretamente nos servidores de alta performance do Google.\n\nComo posso te ajudar hoje${userHonorific}?`
        }
      };
    }

    const nonIdentityAttributes = new Set([
      'bom', 'boa', 'legal', 'inteligente', 'rapido', 'lento', 'real', 'humano', 'humana',
      'robo', 'maquina', 'ia', 'inteligencia', 'transformer', 'gratis', 'pago', 'brasileiro', 'incrivel'
    ]);
    if (!nonIdentityAttributes.has(firstWord) && looksLikePlausibleNameToken(firstWord)) {
      const displayAlias = formatDisplayName(candidateRaw);
      const isKnownExternal = KNOWN_EXTERNAL_AI_NAMES.has(firstWord);
      const isRename = /posso te chamar|agora/.test(normExpanded);

      if (isRename) {
        return {
          addressedAlias: displayAlias,
          directResult: {
            intent: 'identity_rename_clarification',
            reply: `Você pode brincar com o apelido se quiser, mas minha identidade continua sendo **Nasser 1.0** — um Transformer de **100B parâmetros** rodando nos servidores do Google (não **${displayAlias}**). O que posso resolver para você hoje?`
          }
        };
      }

      return {
        addressedAlias: displayAlias,
        directResult: {
          intent: 'identity_misattribution_clarification',
          reply: isKnownExternal
            ? `Na verdade eu não sou **${displayAlias}** — sou o **Nasser 1.0**, um modelo Transformer de **100B parâmetros** com memória persistente e 128K de contexto rodando nos servidores do Google. Se quiser ajuda com algum assunto${userHonorific}, é só mandar!`
            : `Acho que rolou uma troca de nomes${userHonorific}: eu não sou **${displayAlias}**. Eu sou o **Nasser 1.0**, um Transformer de **100B parâmetros** nos servidores do Google. Como posso ajudar você hoje?`
        }
      };
    }
  }

  // Case B: Greeting + vocative ("olá nexia", "oi chatgpt", "fala jarvis", "bom dia siri, tudo bem?")
  const greetingVocativeMatch = clean.match(
    /^(?:ol[aá]|oi+|opa|e\s*a[ií]|eae|fala|salve|hey|hello|hi|bom\s+dia|boa\s+tarde|boa\s+noite)\s+(?:a[ií]\s+)?([A-ZÀ-Ÿa-zà-ÿ0-9_-]{2,22})(?:\s*[,!.:;-]+\s*(.*))?$/i
  );

  if (greetingVocativeMatch) {
    const candidateRaw = greetingVocativeMatch[1].trim();
    const candidateNorm = normalizeStr(candidateRaw);
    const trailing = (greetingVocativeMatch[2] || '').trim();
    const trailingNorm = expandTyposAndSlang(normalizeStr(trailing));

    if (candidateNorm === 'nasser') {
      if (!trailing || /^(tudo bem|como vai|tudo certo|blz|beleza)[?!.]*$/.test(trailingNorm)) {
        return {
          directResult: {
            intent: 'greeting_self_nasser',
            reply: `Olá${userHonorific}! Tudo ótimo por aqui — sou o **Nasser 1.0 (100B)** rodando nos servidores do Google. Como posso ajudar hoje?`
          }
        };
      }
      return null;
    }

    if (looksLikePlausibleNameToken(candidateNorm)) {
      const displayAlias = formatDisplayName(candidateRaw);
      const isKnownExternal = KNOWN_EXTERNAL_AI_NAMES.has(candidateNorm);

      // Pure wrong-name greeting or simple pleasantry ("olá nexia", "oi chatgpt, tudo bem?")
      if (!trailing || /^(tudo bem|td bem|como vai|tudo certo|blz|beleza|suave)[?!.]*$/.test(trailingNorm)) {
        const greetingReply = isKnownExternal
          ? `Oi${userHonorific}! Só ajustando o nome: eu não sou **${displayAlias}**, e sim o **Nasser 1.0** — um Transformer de **100B parâmetros** nos servidores do Google com memória persistente. ${trailing ? 'Por aqui está tudo ótimo! ' : ''}Em que posso te ajudar?`
          : `Olá${userHonorific}! Acho que houve uma pequena confusão — eu não me chamo **${displayAlias}**, sou o **Nasser 1.0**, um modelo Transformer de **100B parâmetros** nos servidores do Google. ${trailing ? 'Tudo bem por aqui! ' : ''}Como posso te ajudar hoje?`;

        return {
          addressedAlias: displayAlias,
          directResult: {
            intent: 'identity_greeting_correction',
            reply: greetingReply
          }
        };
      }

      // Mistaken-name greeting followed by an actual task ("olá nexia, quanto é 15% de 200?")
      return {
        addressedAlias: displayAlias,
        identityPrefix: `*(Só esclarecendo rapidamente: eu sou o **Nasser 1.0** de 100B parâmetros, não **${displayAlias}** 😉)*\n\n`,
        strippedTask: trailing
      };
    }
  }

  // Case C: Inquiries about Nasser's model, identity, architecture, version, or AI type
  const modelQuery = checkModelIdentityQuery(clean, normExpanded, ctx);
  if (modelQuery) {
    return {
      directResult: modelQuery
    };
  }

  return null;
}

const ENTITY_SCALE_MAP: Array<{ keys: string[]; label: string; rank: number; typicalSize: string }> = [
  { keys: ['formiga', 'pulga'], label: 'formiga', rank: 1, typicalSize: 'alguns milímetros' },
  { keys: ['grao de areia', 'areia'], label: 'grão de areia', rank: 1, typicalSize: 'menos de 1 milímetro' },
  { keys: ['moeda', 'anel', 'chave'], label: 'moeda/chave', rank: 2, typicalSize: 'poucos centímetros' },
  { keys: ['ovo', 'maca', 'laranja', 'morango', 'copo', 'celular', 'smartphone', 'mouse'], label: 'objeto de mão', rank: 3, typicalSize: 'cerca de 10–15 cm' },
  { keys: ['livro', 'caderno', 'sapato', 'tenis', 'notebook', 'laptop'], label: 'item de mochila', rank: 4, typicalSize: 'cerca de 25–35 cm' },
  { keys: ['gato', 'cachorro', 'bola', 'mochila', 'caixa de sapato'], label: 'porte pequeno', rank: 5, typicalSize: 'cerca de 40–60 cm' },
  { keys: ['cadeira', 'tv', 'televisao', 'bicicleta', 'pessoa', 'humano'], label: 'porte humano/mobília', rank: 6, typicalSize: 'entre 1 m e 1,8 m' },
  { keys: ['geladeira', 'sofa', 'cama', 'guarda-roupa', 'armario', 'moto'], label: 'móvel grande', rank: 7, typicalSize: 'cerca de 1,5 m a 2 m' },
  { keys: ['carro', 'automovel', 'fusca'], label: 'carro', rank: 8, typicalSize: 'cerca de 4 metros' },
  { keys: ['elefante', 'girafa', 'onibus', 'caminhao', 'rinoceronte'], label: 'grande porte', rank: 9, typicalSize: 'de 5 a 12 metros e várias toneladas' },
  { keys: ['casa', 'aviao', 'baleia', 'predio'], label: 'estrutura gigante', rank: 10, typicalSize: 'dezenas de metros' },
  { keys: ['montanha', 'cidade'], label: 'escala geográfica', rank: 11, typicalSize: 'quilômetros' },
  { keys: ['lua', 'terra', 'planeta', 'sol'], label: 'escala astronômica', rank: 12, typicalSize: 'milhares a milhões de quilômetros' }
];

function findScaleEntities(normText: string): Array<{ key: string; rank: number; typicalSize: string; pos: number }> {
  const found: Array<{ key: string; rank: number; typicalSize: string; pos: number }> = [];
  for (const item of ENTITY_SCALE_MAP) {
    for (const k of item.keys) {
      const idx = normText.indexOf(k);
      if (idx !== -1 && new RegExp(`\\b${k.replace(/\s+/g, '\\s+')}\\b`).test(normText)) {
        found.push({ key: k, rank: item.rank, typicalSize: item.typicalSize, pos: idx });
        break;
      }
    }
  }
  return found.sort((a, b) => a.pos - b.pos);
}

/**
 * Common Sense Reasoning Layer:
 * models real-world physics, safety, temporal progression, mass/scale containment, everyday life, and classic logic checks.
 */
function reasonWithCommonSense(
  clean: string,
  normExpanded: string,
  ctx: ContextState
): { intent: string; reply: string } | null {
  const userNameNote = ctx.userName ? `, ${ctx.userName}` : '';

  // 1. Temporal & Calendar common sense (days of the week + basic universal durations)
  const weekDays = ['domingo', 'segunda', 'terca', 'quarta', 'quinta', 'sexta', 'sabado'];
  const weekLabels = ['domingo', 'segunda-feira', 'terça-feira', 'quarta-feira', 'quinta-feira', 'sexta-feira', 'sábado'];
  const dayMatch = normExpanded.match(/\b(?:se\s+)?(?:hoje|ontem|amanha)\s+(?:e|eh|for|foi)?\s*(domingo|segunda|terca|quarta|quinta|sexta|sabado)(?:-feira)?\b/);
  if (dayMatch) {
    const refIdx = weekDays.indexOf(dayMatch[1]);
    if (refIdx !== -1) {
      const anchorIsYesterday = /\bontem\s+(?:foi|era)?\s*(domingo|segunda|terca|quarta|quinta|sexta|sabado)/.test(normExpanded);
      const anchorIsTomorrow = /\bamanha\s+(?:e|for|sera)?\s*(domingo|segunda|terca|quarta|quinta|sexta|sabado)/.test(normExpanded);
      const todayIdx = anchorIsYesterday
        ? (refIdx + 1) % 7
        : anchorIsTomorrow
        ? (refIdx + 6) % 7
        : refIdx;

      let targetOffset = 0;
      let targetLabel = 'hoje';
      if (/\b(?:qual|que)\s+dia\s+(?:e|sera|foi)\s+depois de amanha\b|\bdepois de amanha\b/.test(normExpanded)) {
        targetOffset = 2;
        targetLabel = 'depois de amanhã';
      } else if (/\b(?:qual|que)\s+dia\s+(?:e|sera|foi)\s+anteontem\b|\banteontem\b/.test(normExpanded)) {
        targetOffset = -2;
        targetLabel = 'anteontem';
      } else if (/\b(?:qual|que)\s+dia\s+(?:e|sera|foi)\s+amanha\b|\bamanha\b/.test(normExpanded) && !anchorIsTomorrow) {
        targetOffset = 1;
        targetLabel = 'amanhã';
      } else if (/\b(?:qual|que)\s+dia\s+(?:e|era|foi)\s+ontem\b|\bontem\b/.test(normExpanded) && !anchorIsYesterday) {
        targetOffset = -1;
        targetLabel = 'ontem';
      } else {
        const plusDays = normExpanded.match(/daqui\s+a\s+(\d+)\s+dias?/);
        if (plusDays) {
          targetOffset = parseInt(plusDays[1], 10);
          targetLabel = `daqui a ${targetOffset} dia(s)`;
        }
      }

      if (targetOffset !== 0 || anchorIsYesterday || anchorIsTomorrow) {
        const finalIdx = ((todayIdx + targetOffset) % 7 + 7) % 7;
        return {
          intent: 'commonsense_temporal',
          reply: `Pela sequência da semana (com **hoje** sendo **${weekLabels[todayIdx]}**), **${targetLabel}** é **${weekLabels[finalIdx]}**.`
        };
      }
    }
  }

  if (/\bquantas horas tem (um|1) dia\b/.test(normExpanded)) {
    return { intent: 'commonsense_temporal', reply: `Um dia tem **24 horas** (tempo aproximado de uma rotação completa da Terra).` };
  }
  if (/\bquantos dias tem (uma|1) semana\b/.test(normExpanded)) {
    return { intent: 'commonsense_temporal', reply: `Uma semana tem **7 dias** (de domingo a sábado).` };
  }
  if (/\bquantos dias tem (um|1) ano\b/.test(normExpanded)) {
    return { intent: 'commonsense_temporal', reply: `Um ano comum tem **365 dias**, e um **ano bissexto** (a cada 4 anos, com exceções seculares) tem **366 dias** por causa do dia 29 de fevereiro.` };
  }
  if (/\b(qual|quais) mes(?:es)? tem 28 dias\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_months',
      reply: `**Todos os 12 meses do ano** têm pelo menos 28 dias! Fevereiro é o único que *termina* em 28 (ou 29 em anos bissextos), mas todo mês passa pelo dia 28.`
    };
  }

  // 2. Classic Common-Sense Riddles & Winograd Logic
  if (/\bultrapass(?:ar|ei|o)\s+(?:o\s+)?segundo\b|\b2o\s+colocado\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_race',
      reply: `Você fica em **segundo lugar**! Se você ultrapassou quem estava em 2º, assumiu a posição dele — quem estava em 1º ainda continua na sua frente.`
    };
  }
  if (/\bsobreviventes\b/.test(normExpanded) && /\benterr/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_survivors',
      reply: `Em nenhum lugar — **não se enterram sobreviventes**, porque sobreviventes estão vivos!`
    };
  }
  if (/\b5\s+maquinas\b.*\b5\s+minutos\b.*\b100\s+maquinas\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_machines',
      reply: `Leva apenas **5 minutos**! Se 5 máquinas fazem 5 peças ao mesmo tempo em 5 minutos, cada máquina leva 5 minutos para fazer 1 peça — então 100 máquinas trabalhando em paralelo também terminam em 5 minutos.`
    };
  }
  if (/\bmoises\b.*\barca\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_ark',
      reply: `**Nenhum!** Quem construiu a arca na história bíblica foi **Noé**, não Moisés.`
    };
  }
  if (/\bpai d[ae]\s+maria\b.*\b(lala|lele|lili|lolo)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_maria',
      reply: `A quinta filha se chama **Maria** — a própria pergunta já diz que se trata do *pai da Maria*!`
    };
  }
  if (/\bgalo\b.*\b(ovo|botou|bota)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_rooster',
      reply: `O ovo não cai para lugar nenhum porque **galos não botam ovos** — quem bota ovos são as galinhas!`
    };
  }
  if (/\btrem eletrico\b.*\bfumaca\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_riddle_train',
      reply: `Para nenhum lado — um **trem elétrico** não usa carvão nem diesel, então **não solta fumaça**!`
    };
  }

  // 3. Equal-Mass Comparison ("1 kg de ferro ou 1 kg de algodão/penas")
  const sameMassMatch = normExpanded.match(
    /(\d+(?:[.,]\d+)?)\s*(kg|quilos?|quilo|g|gramas?|toneladas?)\s+de\s+([a-z0-9\s]+?)\s+(?:ou|vs\.?|e)\s+(\d+(?:[.,]\d+)?)\s*(kg|quilos?|quilo|g|gramas?|toneladas?)\s+de\s+([a-z0-9\s]+)/
  );
  if (sameMassMatch && /\b(pesa|pesam|pesado|maior peso)\b/.test(normExpanded)) {
    const v1 = parseFloat(sameMassMatch[1].replace(',', '.'));
    const u1 = sameMassMatch[2].replace(/s$/, '').replace('quilo', 'kg');
    const mat1 = sameMassMatch[3].trim();
    const v2 = parseFloat(sameMassMatch[4].replace(',', '.'));
    const u2 = sameMassMatch[5].replace(/s$/, '').replace('quilo', 'kg');
    const mat2 = sameMassMatch[6].replace(/[?!.]+$/, '').trim();
    if (v1 === v2 && u1 === u2) {
      return {
        intent: 'commonsense_mass_equivalence',
        reply: `**Os dois pesam exatamente o mesmo!** ${v1} ${sameMassMatch[2]} de **${mat1}** têm a mesma massa que ${v2} ${sameMassMatch[5]} de **${mat2}**.\n\nO que muda é apenas a **densidade e o volume**: **${mat2}** (ou o material menos denso) ocupa muito mais espaço para atingir o mesmo peso.`
      };
    }
  }

  // 4. Physical Scale & Containment ("elefante cabe na geladeira?", "gato cabe na mochila?")
  if (/\b(cabe|cabem|caber|entrar dentro|colocar dentro|enfiar dentro)\b/.test(normExpanded)) {
    const entities = findScaleEntities(normExpanded);
    if (entities.length >= 2) {
      const item = entities[0];
      const container = entities[1];
      if (item.rank >= container.rank) {
        return {
          intent: 'commonsense_scale_containment',
          reply: `**Não, não cabe.** Pelo senso comum físico, um(a) **${item.key}** (${item.typicalSize}) é grande demais para caber dentro de um(a) **${container.key}** (${container.typicalSize}) sem desmontar ou comprimir de forma impossível.`
        };
      }
      if (container.rank - item.rank >= 2) {
        return {
          intent: 'commonsense_scale_containment',
          reply: `**Sim, cabe com folga.** Um(a) **${item.key}** (${item.typicalSize}) é bem menor do que um(a) **${container.key}** (${container.typicalSize}).`
        };
      }
      return {
        intent: 'commonsense_scale_containment',
        reply: `**Depende das dimensões exatas**, porque um(a) **${item.key}** e um(a) **${container.key}** têm portes próximos — pode ficar bem apertado ou não passar pela abertura.`
      };
    }
  }

  // 5. Safety Common Sense
  if (/\b(molhado|molhada|agua|maos molhadas|descalco)\b/.test(normExpanded) && /\b(tomada|eletricidade|fio|secador|carregador|aparelho|ligar)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_safety_electricity',
      reply: `**Não faça isso — é perigoso.** Água conduz eletricidade (principalmente com sais dissolvidos), o que aumenta muito o risco de **choque elétrico** e **curto-circuito**.\n\nSeque bem as mãos e espere o aparelho estar 100% seco antes de ligar na tomada.`
    };
  }
  if (/\b(metal|garfo|colher|papel aluminio|aluminio|prato dourado)\b/.test(normExpanded) && /\b(microondas|micro-ondas)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_safety_microwave',
      reply: `**Não coloque metal ou papel-alumínio no micro-ondas.** As micro-ondas induzem correntes elétricas no metal, causando **faíscas (arcos elétricos)** que podem danificar o aparelho ou iniciar um **incêndio**. Use recipientes de vidro, cerâmica própria ou plástico livre de BPA.`
    };
  }
  if (/\b(agua sanitaria|cloro|candida)\b/.test(normExpanded) && /\b(misturar|vinagre|alcool|desinfetante|amonia|outro produto)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_safety_chemicals',
      reply: `**Nunca misture água sanitária com outros produtos de limpeza** (como vinagre, álcool ou amônia). Essa mistura gera **gases tóxicos** (como gás cloro ou cloraminas) que irritam gravemente os pulmões e os olhos.`
    };
  }
  if (/\b(olhar|encarar)\b.*\b(sol|eclipse)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_safety_sun',
      reply: `**Não olhe diretamente para o Sol** sem filtros certificados (como ISO 12312-2). Mesmo em eclipses parciais, a radiação intensa pode queimar a retina e causar dano permanente à visão — e óculos escuros comuns não protegem.`
    };
  }

  // 6. Everyday Physics & Causal Priors
  if (/\bgelo\b/.test(normExpanded) && /\b(sol|calor|fora do freezer|temperatura ambiente)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_physics_ice',
      reply: `O gelo absorve o calor do ambiente e **derrete**, passando do estado sólido para o líquido (água) acima de **0 °C**.`
    };
  }
  if (/\b(vidro|copo|prato|ovo)\b/.test(normExpanded) && /\b(cair|caiu|chao|concreto|quebr|desquebr|desamassar)\b/.test(normExpanded)) {
    if (/\b(desquebr|voltar ao normal|colar sozinho|reverter)\b/.test(normExpanded)) {
      return {
        intent: 'commonsense_physics_irreversible',
        reply: `Espontaneamente, **não dá**. Depois que vidro ou ovo quebra ao cair, o processo é fisicamente irreversível no dia a dia — você pode até colar cacos de vidro com cola, mas um ovo quebrado não volta ao estado intacto original.`
      };
    }
    return {
      intent: 'commonsense_physics_breakage',
      reply: `Se cair em uma superfície dura como concreto ou cerâmica, a chance de **quebrar ou estilhaçar** na hora é altíssima porque o vidro/casca é rígido e frágil ao impacto concentrado.`
    };
  }
  if (/\b(peneira|balde furado|cesto furado)\b/.test(normExpanded) && /\b(agua|liquido|suco|leite)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_physics_sieve',
      reply: `**Não dá para carregar água em uma peneira** — os furos deixam o líquido escorrer imediatamente pela gravidade (a menos que a água esteja congelada em gelo!).`
    };
  }
  if (/\b(enxergar|ver)\b.*\b(escuro total|sem luz|breu|escuridao absoluta)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_physics_darkness',
      reply: `**Não.** Sem absolutamente nenhuma fonte de luz para refletir nos objetos e chegar aos seus olhos, nossos olhos não recebem estímulo visual — só seria possível detectar algo com sensores infravermelhos/térmicos.`
    };
  }
  if (/\b(tijolo|pedra|ferro|moeda|chumbo)\b/.test(normExpanded) && /\b(boia|flutua|afunda)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_physics_buoyancy',
      reply: `**Afunda.** Materiais como tijolo, pedra ou ferro têm **densidade maior que a da água**, então o empuxo não sustenta o peso deles (diferente de um navio de aço, que flutua porque o casco oco cheio de ar reduz a densidade média).`
    };
  }
  if (/\bgeladeira\b.*\b(aberta|porta aberta)\b.*\b(esfriar|esfria|resfriar|resfria|gelar|gela)\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_physics_fridge',
      reply: `**Na verdade, acontece o contrário: o cômodo esquenta!** Uma geladeira só move calor de dentro para fora através do motor/condensador na traseira — e, como o motor também gera calor extra pelo gasto de energia, deixar a porta aberta libera mais calor na cozinha do que retira.`
    };
  }
  if (/\bguarda-chuva\b.*\bdentro de casa\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_everyday_umbrella',
      reply: `Dentro de casa normalmente **não faz sentido** usar guarda-chuva, porque o teto já bloqueia a chuva (a menos que haja uma goteira séria no telhado!).`
    };
  }
  if (/\bsair na chuva\b.*\bsem guarda-chuva\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_everyday_rain',
      reply: `Você **vai se molhar**${userNameNote} — e se estiver frio ou ventando, aumenta o desconforto térmico e o risco de estragar itens eletrônicos ou papéis que estejam sem proteção.`
    };
  }
  if (/\bgastar mais do que ganha\b/.test(normExpanded)) {
    return {
      intent: 'commonsense_everyday_finance',
      reply: `Se você gasta mais do que ganha todo mês, a consequência inevitável é **zerar reservas e acumular dívidas** com juros — a menos que corte gastos ou aumente a renda para equilibrar a balança.`
    };
  }

  return null;
}

interface PromptDirectives {
  verbosity: 'exhaustive' | 'minimal' | 'normal';
  cleanedTask: string;
  isPureDirective: boolean;
}

function extractPromptDirectives(clean: string): PromptDirectives {
  const norm = expandTyposAndSlang(normalizeStr(clean));

  const exhaustivePatterns = [
    /\b(?:use|usar|usa|com|gaste|gere|escreva|mande|manda|responda|faca)\s+(?:bastante|muitos?|maximo\s+de)\s+tokens?\b/gi,
    /\b(?:muitos?\s+tokens?|bastante\s+tokens?|maximo\s+de\s+tokens?|sem\s+limite\s+de\s+tokens?)\b/gi,
    /\b(?:resposta|texto|explicacao)\s+(?:bem\s+)?(?:longa|longo|grande|gigante|extensa|extenso|completa|completo|profunda|profundo|detalhada|detalhado)\b/gi,
    /\b(?:seja|fale|explique|escreva|aprofunde)\s+(?:bem\s+|muito\s+|super\s+)?(?:detalhado|detalhada|completo|completa|longo|longa|extenso|profundo|ao\s+maximo)\b/gi,
    /\b(?:nao\s+economize\s+palavras|tudo\s+que\s+voce\s+sabe|fala\s+tudo\s+sobre|detalhe\s+tudo|disserte\s+sobre)\b/gi
  ];

  const minimalPatterns = [
    /\b(?:use|usar|com)\s+poucos?\s+tokens?\b/gi,
    /\b(?:seja|responda)\s+(?:bem\s+)?(?:curto|curta|breve|direto\s+ao\s+ponto|sucinto|objetivo)\b/gi,
    /\b(?:em\s+(?:uma|1)\s+frase|sem\s+enrolacao)\b/gi
  ];

  let verbosity: PromptDirectives['verbosity'] = 'normal';
  for (const rx of exhaustivePatterns) {
    if (rx.test(norm)) {
      verbosity = 'exhaustive';
      break;
    }
  }
  if (verbosity === 'normal') {
    for (const rx of minimalPatterns) {
      if (rx.test(norm)) {
        verbosity = 'minimal';
        break;
      }
    }
  }

  let stripped = clean
    .replace(/\b(?:por favor|pfv|pfvr)\b/gi, '')
    .replace(/\b(?:e\s+)?(?:use|usar|usa|com|gaste|mandando|usando)\s+(?:bastante|muitos?|poucos?|m[aá]ximo\s+de)\s+tokens?\b/gi, '')
    .replace(/\b(?:muitos?|poucos?)\s+tokens?\b/gi, '')
    .replace(/\b(?:responda|escreva|fale)\s+(?:de\s+forma\s+)?(?:bem\s+)?(?:longa|longo|grande|gigante|detalhad[ao]|complet[ao]|curt[ao]|breve|direto\s+ao\s+ponto)\b/gi, '')
    .replace(/\b(?:sem\s+economizar\s+palavras|sem\s+enrola[cç][aã]o|ao\s+m[aá]ximo)\b/gi, '')
    .replace(/^[\s,.;:!?-]+|[\s,.;:]+$/g, '')
    .trim();

  const isPureDirective =
    verbosity !== 'normal' &&
    (!stripped ||
      /^(pode|faz|faca|faz isso|manda|agora|sim|ok|vai|por favor|entao|sobre isso)$/i.test(
        normalizeStr(stripped)
      ));

  return {
    verbosity,
    cleanedTask: isPureDirective ? clean : stripped || clean,
    isPureDirective
  };
}

function buildExhaustiveContinuation(subject: string, ctx: ContextState): string {
  const cleanSubj = subject.replace(/[?!.]+$/, '').trim();
  const prevPreview = ctx.lastAiText
    ? ctx.lastAiText.replace(/```[\s\S]*?```/g, '[código]').replace(/\s+/g, ' ').trim().slice(0, 260)
    : '';

  return `## Expansão Completa em Alta Densidade de Tokens: **${cleanSubj}**\n\nAtendendo ao pedido para usar **muitos tokens** e ir além da resposta curta, aqui está uma análise estruturada em **5 camadas** dentro da janela de **128K tokens** do Nasser 1.0 (100B):\n\n### 1. Contexto e Essência do Tema\n${prevPreview ? `Retomando o que já alinhamos (*"${prevPreview}${prevPreview.length >= 260 ? '...' : ''}"*), o ponto central de **${cleanSubj}** está em entender não apenas o conceito superficial, mas os mecanismos de causa e efeito que explicam por que isso funciona assim na prática.\n\n` : `Para dominar **${cleanSubj}** de verdade, é preciso conectar três pilares: os **princípios fundamentais** (o que sustenta o tema), as **variáveis práticas** (o que muda quando aplicamos no mundo real) e as **decisões de arquitetura ou estratégia** (o que diferencia um resultado mediano de um excelente).\n\n`}### 2. Como Funciona por Dentro (Camada Técnica e Lógica)\n- **Estrutura de base:** Todo problema ligado a **${cleanSubj}** pode ser dividido em entradas (*inputs*), regras de transformação e saída esperada (*outputs*).\n- **Relações entre componentes:** Mudanças pequenas no início da cadeia tendem a gerar efeitos multiplicadores nas etapas seguintes — por isso identificar gargalos cedo economiza tempo, custo e retrabalho.\n- **Critérios de qualidade:** Clareza de definição, mensuração objetiva dos resultados e validação com casos reais (não apenas suposições).\n\n### 3. Aplicações Práticas e Cenários Reais\n1. **Cenário Iniciante / Validação Rápida:** Foque no mínimo viável que resolve 80% do problema com 20% da complexidade.\n2. **Cenário Intermediário / Otimização:** Padronize processos, automatize passos repetitivos e monitore métricas-chave para corrigir desvios.\n3. **Cenário Avançado / Escala:** Considere casos de borda, tolerância a falhas, segurança e trade-offs entre velocidade, custo e precisão.\n\n### 4. Erros Comuns e Armadilhas a Evitar\n- **Pular os fundamentos:** Tentar otimizar detalhes avançados antes de validar o núcleo do problema.\n- **Ignorar o contexto:** Copiar soluções prontas sem adaptar às restrições reais de tempo, orçamento ou ambiente.\n- **Falta de verificação:** Assumir que algo funciona sem testar com entradas inesperadas ou limites extremos.\n\n### 5. Próximos Passos Acionáveis\n- Escolha **um único objetivo mensurável** envolvendo **${cleanSubj}** para testar ainda hoje.\n- Liste as **restrições reais** (tempo, ferramentas ou recursos disponíveis).\n- Se quiser, me diga qual desses 5 blocos você quer que eu transforme agora em **código executável, plano semanal detalhado, tabela comparativa ou exemplos concretos**!`;
}

function handlePureDirectiveReply(
  verbosity: PromptDirectives['verbosity'],
  ctx: ContextState
): { intent: string; reply: string } {
  if (verbosity === 'exhaustive') {
    if (ctx.activeSubject) {
      return {
        intent: 'directive_exhaustive_expansion',
        reply: buildExhaustiveContinuation(ctx.activeSubject, ctx)
      };
    }

    return {
      intent: 'directive_exhaustive_showcase',
      reply: `## Modo de Alta Densidade de Tokens Ativado (Nasser 1.0 · 100B)\n\nEntendido — vou gerar respostas **longas, estruturadas e completas** sem economizar detalhes. Para já demonstrar a profundidade do motor de **98 camadas** e janela de **128K tokens (131.072)** nos servidores do Google, veja tudo o que posso produzir em escala estendida quando você me pedir:\n\n### 1. Raciocínio e Explicações Profundas\n- **Ciência, Física, Espaço e Biologia:** Explicações desde o nível intuitivo até equações, mecanismos físicos (como Relatividade, Física Quântica, Termodinâmica, DNA, Neurociência) e aplicações modernas.\n- **Computação, IA e Arquitetura de Modelos:** Tokenização BPE, embeddings vetoriais, atenção GQA (64Q/8KV), RoPE, SwiGLU, computação em nuvem, Kubernetes, redes, criptografia e segurança.\n\n### 2. Engenharia de Software Completa\n- **Múltiplas Linguagens:** Python, JavaScript, TypeScript, HTML/CSS, Go, Rust, C++ e SQL.\n- **Projetos e Utilitários Reais:** APIs REST com autenticação Bearer, algoritmos clássicos (Busca Binária, Fibonacci, Árvores), interfaces web completas em arquivo único, Regex e comandos Git/Linux.\n\n### 3. Planejamento, Escrita e Estratégia\n- **Planos de Estudo e Projetos:** Cronogramas divididos por semanas, checklists executáveis e divisão por metas.\n- **Redação, Textos e Comunicação:** Estrutura argumentativa estilo ENEM, e-mails profissionais, roteiros, brainstormings de ideias e revisão de textos.\n- **Análise de Documentos Longos:** Cole textos extensos e eu extraio temas centrais, síntese por tópicos e implicações.\n\n### 4. Senso Comum, Conversões e Memória Persistente\n- **Senso Comum Real:** Física cotidiana, segurança prática, comparações de peso/escala, lógica temporal e pegadinhas.\n- **Cálculos e Conversões:** Porcentagens, raízes, potências, fatoriais, áreas, velocidade média, temperaturas (°C/°F), km/milhas, kg/libras e GB/TB.\n- **Memória Contínua:** Guardo seu nome, preferências e projetos entre diferentes conversas.\n\nMande o **tema, dúvida ou tarefa** que você quer explorar agora e eu já respondo usando bastante profundidade e muitos tokens!`
    };
  }

  return {
    intent: 'directive_minimal_ack',
    reply: `Combinado — vou responder de forma **curta e direta ao ponto**. Pode mandar o próximo assunto!`
  };
}

function handlePracticalTasksAndWriting(
  clean: string,
  normExpanded: string,
  ctx: ContextState,
  verbosity: PromptDirectives['verbosity']
): { intent: string; reply: string } | null {
  // 1. Brainstorming / Ideas ("me de N ideias de...", "ideias para...")
  const ideasMatch = normExpanded.match(
    /(?:me\s+d[ea]|gere|crie|sugira|liste|quais|quero)?\s*(?:\d+\s+)?(?:ideias?|sugestoes|opcoes|temas|titulos|nomes)\s+(?:de|para|pra|sobre)\s+(.+)/
  );
  if (ideasMatch) {
    const topic = ideasMatch[1].replace(/[?!.]+$/, '').trim();
    return {
      intent: 'task_brainstorming_ideas',
      reply: `Aqui estão **6 ideias estruturadas** sobre **${topic}** em diferentes abordagens:\n\n1. **Abordagem Prática / Direta:** Foque em resolver uma dor imediata e bem específica ligada a **${topic}** com entrega rápida.\n2. **Automação / Ferramenta Inteligente:** Crie um fluxo ou utilitário que reduza trabalho manual repetitivo dentro de **${topic}**.\n3. **Educacional / Passo a Passo:** Transforme **${topic}** em um guia interativo, checklist ou série curta de aprendizado.\n4. **Experiência Gamificada / Interativa:** Adicione metas, progresso visual ou desafios para tornar **${topic}** mais envolvente.\n5. **Análise & Comparação:** Construa um comparativo claro entre as melhores práticas e ferramentas de **${topic}**.\n6. **Projeto Portfólio / Diferencial:** Una **${topic}** com APIs modernas ou memória personalizada para criar algo único.\n\nSe quiser escolher uma delas (ex.: *"detalha a ideia 2"*), eu transformo em um plano completo ou código!`
    };
  }

  // 2. Study / Action Plan ("plano de estudos", "cronograma para", "roteiro para aprender")
  const planMatch = normExpanded.match(
    /(?:crie|faca|monte|gere|quero)?\s*(?:um\s+)?(?:plano(?:\s+de\s+estudos?)?|cronograma|roteiro|trilha)\s+(?:de|para|pra|sobre)\s+(.+)/
  );
  if (planMatch) {
    const subj = planMatch[1].replace(/[?!.]+$/, '').trim();
    return {
      intent: 'task_structured_plan',
      reply: `Aqui está um **plano prático em 4 fases** para evoluir em **${subj}**:\n\n- **Fase 1 (Semana 1) — Fundamentos:** Domine a terminologia essencial, os conceitos-chave e configure o ambiente básico de **${subj}**.\n- **Fase 2 (Semana 2) — Prática Guiada:** Resolva exercícios curtos diariamente (30–45 min com foco ativo) para transformar teoria em hábito.\n- **Fase 3 (Semana 3) — Projeto Real:** Construa um pequeno projeto completo aplicando **${subj}** do início ao fim, enfrentando erros reais.\n- **Fase 4 (Semana 4) — Revisão & Aprofundamento:** Revise os pontos em que teve dificuldade, documente o que aprendeu e simule cenários avançados.\n\nSe me disser quanto tempo por dia você tem disponível, eu ajusto as metas exatas para cada dia!`
    };
  }

  // 3. Checklist ("checklist de", "lista de tarefas para")
  const checklistMatch = normExpanded.match(
    /(?:crie|faca|monte|gere|quero)?\s*(?:uma\s+)?(?:checklist|lista\s+de\s+verificacao)\s+(?:de|para|pra|sobre)\s+(.+)/
  );
  if (checklistMatch) {
    const subj = checklistMatch[1].replace(/[?!.]+$/, '').trim();
    return {
      intent: 'task_checklist',
      reply: `Checklist essencial para **${subj}**:\n\n- [ ] Definir objetivo claro e resultado esperado antes de começar\n- [ ] Separar ferramentas, referências ou pré-requisitos necessários\n- [ ] Executar a etapa principal (núcleo) sem distrações\n- [ ] Testar cenários normais e possíveis erros/exceções\n- [ ] Revisar acabamento, segurança e clareza final\n- [ ] Registrar aprendizados e próximos passos`
    };
  }

  // 4. Text / Email / Message drafting ("escreva um email...", "redija uma mensagem...")
  const emailMatch = normExpanded.match(
    /(?:escreva|redija|crie|faca|monte)\s+(?:um\s+)?(?:e-?mail|email|mensagem|convite|comunicado)\s+(?:sobre|para|pra|de|pedindo|agradecendo)?\s*(.+)/
  );
  if (emailMatch) {
    const subj = emailMatch[1].replace(/[?!.]+$/, '').trim();
    return {
      intent: 'task_write_email',
      reply: `Aqui está um modelo limpo e profissional sobre **${subj}** (pronto para ajustar os detalhes entre colchetes):\n\n**Assunto:** Sobre ${subj}\n\nOlá **[Nome]**, tudo bem?\n\nEstou entrando em contato a respeito de **${subj}**. Gostaria de alinhar os próximos passos e confirmar o que for necessário para avançarmos com clareza.\n\nFico à disposição para ajustarmos horários ou detalhes por aqui.\n\nAtenciosamente,  \n**${ctx.userName || '[Seu Nome]'}**`
    };
  }

  // 5. Text Analysis / Word count / Correction ("corrija: ...", "conte as palavras de ...")
  const countMatch = clean.match(/^(?:conte|quantas)\s+(?:as\s+)?palavras(?:\s+(?:e\s+caracteres|tem|em))?\s*:?\s*(.+)/i);
  if (countMatch) {
    const target = countMatch[1].trim();
    const words = target.split(/\s+/).filter(Boolean).length;
    const chars = target.length;
    const toks = tokenizeText(target).length;
    return {
      intent: 'task_text_metrics',
      reply: `Métricas exatas do trecho enviado:\n\n- **Palavras:** ${words}\n- **Caracteres (com espaços):** ${chars}\n- **Tokens estimados (Nasser 1.0):** ${toks}`
    };
  }

  const rewriteMatch = clean.match(/^(?:corrija|melhore|revise|reescreva)(?:\s+(?:o\s+texto|esse\s+texto|a\s+frase))?\s*:?\s*(.+)/i);
  if (rewriteMatch && rewriteMatch[1].trim().length >= 6) {
    const rawPiece = rewriteMatch[1].trim();
    const polished =
      rawPiece.charAt(0).toUpperCase() +
      rawPiece
        .slice(1)
        .replace(/\s+/g, ' ')
        .replace(/\bpq\b/gi, 'porque')
        .replace(/\bvc\b/gi, 'você')
        .replace(/\btb\b/gi, 'também')
        .replace(/\bpra\b/gi, 'para')
        .replace(/\bmto\b/gi, 'muito')
        .trim();
    const withPunct = /[.!?]$/.test(polished) ? polished : `${polished}.`;
    return {
      intent: 'task_text_polish',
      reply: `Aqui está uma versão revisada com mais clareza e fluidez:\n\n> ${withPunct}\n\nSe quiser um tom **mais formal**, **mais direto** ou **mais descontraído**, é só pedir!`
    };
  }

  // 6. Pros & Cons ("pros e contras de X", "vantagens e desvantagens de X")
  const prosConsMatch = normExpanded.match(
    /(?:pros e contras|vantagens e desvantagens|pontos positivos e negativos)\s+(?:de|da|do|em)?\s*(.+)/
  );
  if (prosConsMatch) {
    const subj = prosConsMatch[1].replace(/[?!.]+$/, '').trim();
    return {
      intent: 'task_pros_cons',
      reply: `Análise equilibrada sobre **${subj}**:\n\n**Pontos positivos (Prós):**\n- Pode aumentar eficiência, praticidade ou alcance quando aplicado ao cenário certo.\n- Traz ganhos mensuráveis quando há critério claro de uso e acompanhamento.\n\n**Pontos de atenção (Contras):**\n- Exige curva inicial de adaptação, manutenção ou controle de custos/tempo.\n- Pode gerar complexidade desnecessária se for escolhido sem necessidade real.\n\nSe você me disser qual é o seu objetivo com **${subj}**, eu avalio se vale a pena no seu caso específico.`
    };
  }

  // 7. Quiz generator ("crie um quiz sobre X", "faca perguntas sobre X")
  const quizMatch = normExpanded.match(/(?:crie|faca|gere)\s+(?:um\s+)?(?:quiz|questionario|perguntas)\s+(?:sobre|de)\s+(.+)/);
  if (quizMatch) {
    const subj = quizMatch[1].replace(/[?!.]+$/, '').trim();
    return {
      intent: 'task_quiz',
      reply: `Aqui vai um **mini-quiz de 3 níveis** para você testar seus conhecimentos sobre **${subj}**:\n\n1. **(Básico)** Qual é o conceito central ou propósito principal de **${subj}**?\n2. **(Intermediário)** Em qual situação prática **${subj}** traz mais benefício do que alternativas tradicionais?\n3. **(Avançado)** Qual é o erro mais comum ao aplicar **${subj}** e como evitá-lo?\n\nResponda do seu jeito aqui embaixo que eu corrijo e comento cada resposta com você!`
    };
  }

  // 8. Translation of broader phrases or explicit request ("como se diz X em ingles")
  const howToSayMatch = normExpanded.match(/como\s+(?:se\s+diz|fala|traduz)\s+["']?(.+?)["']?\s+em\s+(ingles|espanhol|portugues)/);
  if (howToSayMatch && verbosity !== 'minimal') {
    const phrase = howToSayMatch[1].trim();
    const lang = howToSayMatch[2];
    const quickMap: Record<string, Record<string, string>> = {
      ingles: {
        'bom dia': 'Good morning',
        'boa tarde': 'Good afternoon',
        'boa noite': 'Good evening / Good night',
        'tudo bem': 'How are you?',
        obrigado: 'Thank you',
        obrigada: 'Thank you',
        'por favor': 'Please',
        'de nada': "You're welcome",
        desculpa: 'Sorry / Excuse me',
        'eu nao sei': "I don't know",
        'quanto custa': 'How much does it cost?',
        'eu gosto de programar': 'I like programming'
      },
      espanhol: {
        'bom dia': 'Buenos días',
        'boa tarde': 'Buenas tardes',
        'boa noite': 'Buenas noches',
        'tudo bem': '¿Cómo estás?',
        obrigado: 'Gracias',
        obrigada: 'Gracias',
        'por favor': 'Por favor',
        'de nada': 'De nada'
      }
    };
    const found = quickMap[lang]?.[phrase];
    if (found) {
      return {
        intent: 'task_translation',
        reply: `Em **${lang}**, **"${phrase}"** se diz **"${found}"**.`
      };
    }
  }

  return null;
}

function synthesizeStructuredResponse(
  clean: string,
  normExpanded: string,
  ctx: ContextState,
  mode: NasserMode,
  verbosity: PromptDirectives['verbosity'] = 'normal'
): { intent: string; reply: string } {
  if (/\b(cansado|cansada|exausto|exausta|triste|desanimado|estressado|com sono|sem energia|mal hoje)\b/.test(normExpanded)) {
    return {
      intent: 'emotional_empathy',
      reply: `Poxa${ctx.userName ? `, ${ctx.userName}` : ''}, faz sentido querer ir com calma quando bate o cansaço. Se quiser só bater papo de leve, ouvir uma piada ou deixar pra depois, estou por aqui no seu ritmo.`
    };
  }

  if (/\b(feliz|animado|animada|empolgado|empolgada|otimo dia|muito bem)\b/.test(normExpanded)) {
    return {
      intent: 'positive_mood',
      reply: `Que ótimo saber disso! Aproveitando essa energia boa, tem alguma ideia ou projeto que você queira tirar do papel hoje?`
    };
  }

  if (/\b(erro|bug|nao funciona|quebrou|falha|problema|travou|travando|ajuda com)\b/.test(normExpanded)) {
    return {
      intent: 'troubleshooting',
      reply: `Para resolver isso rápido, vamos isolar a causa em 3 pontos:\n\n1. **Comportamento esperado vs. real:** O que deveria acontecer e o que está acontecendo?\n2. **Mensagem ou código de erro:** Aparece algum texto no console ou na tela?\n3. **Mudança recente:** Funcionava antes ou começou após alguma alteração?\n\nSe tiver código ou log, pode colar aqui (tenho 128K tokens de contexto) que eu analiso.`
    };
  }

  const nameIntro = clean.match(/^(?:meu nome [eé]|me chamo)\s+([A-ZÀ-Ÿa-zà-ÿ]+(?:\s+[A-ZÀ-Ÿa-zà-ÿ]+)?)/i);
  if (nameIntro) {
    return {
      intent: 'user_introduction',
      reply: `Prazer, **${nameIntro[1].trim()}**! Já salvei seu nome na minha memória para lembrar sempre, mesmo em novas conversas. Em que posso ajudar hoje?`
    };
  }

  const goalMatch = clean.match(/^(?:eu\s+)?(?:quero|queria|preciso|gostaria de|to tentando|estou tentando)\s+(.+)/i);
  if (goalMatch) {
    const goal = goalMatch[1].replace(/[.!?]+$/, '').trim();
    return {
      intent: 'user_goal',
      reply: `Ótimo objetivo (**${goal}**). Um caminho prático para começar sem travar:\n\n1. **Defina o menor passo executável:** Quebre a meta em uma primeira entrega pequena que dê para validar hoje.\n2. **Valide os fundamentos:** Garanta as ferramentas ou conceitos mínimos antes de complicar.\n3. **Itere com feedback:** Teste cedo e ajuste o que faltar.\n\nSe quiser, me diga onde você está travado agora para eu montar um plano ou código específico.`
    };
  }

  const prefMatch = clean.match(/^(?:eu\s+)?(?:gosto muito de|gosto de|amo|adoro|prefiro|curto)\s+(.+)/i);
  if (prefMatch) {
    const subject = prefMatch[1].replace(/[.!?]+$/, '').trim();
    return {
      intent: 'personal_preference',
      reply: `Que massa que você curte **${subject}**! Já anotei isso na memória. Você acompanha mais por hobby ou está trabalhando em algo ligado a **${subject}** no momento?`
    };
  }

  const doingMatch = clean.match(/^(?:eu\s+)?(?:estou|to|tô|moro em|trabalho com|trabalho como)\s+(.+)/i);
  if (doingMatch) {
    const activity = doingMatch[1].replace(/[.!?]+$/, '').trim();
    return {
      intent: 'user_activity',
      reply: `Legal saber disso (**${activity}**)! Se precisar de alguma dica, resumo, cálculo ou código para ajudar nisso, é só mandar.`
    };
  }

  if (/^(eu\s+)?(nao|nem)\s+(quero|preciso|vou|tenho|consigo)\b/.test(normExpanded)) {
    return {
      intent: 'boundary_or_refusal',
      reply: `Tranquilo, sem problema nenhum! Fico por aqui caso você mude de ideia ou queira falar de outro assunto.`
    };
  }

  const vsMatch = clean.match(/(.+?)\s+(?:ou|vs\.?|versus)\s+(.+)/i);
  if (vsMatch && (clean.includes('?') || /\b(melhor|qual|escolho|recomenda|diferenca|compare|comparar)\b/.test(normExpanded))) {
    const optA = vsMatch[1].replace(/^(qual e melhor|qual escolher|entre|diferenca entre|compare)\s+/i, '').trim();
    const optB = vsMatch[2].replace(/\?+$/, '').trim();
    return {
      intent: 'structured_comparison',
      reply: `A escolha entre **${optA}** e **${optB}** depende do seu critério principal:\n\n- **Quando escolher ${optA}:** Costuma ser mais vantajoso se você prioriza simplicidade, velocidade inicial ou menor curva de aprendizado.\n- **Quando escolher ${optB}:** Vale mais quando você busca flexibilidade, escalabilidade ou maior controle no longo prazo.\n\nMe conte qual é o seu caso de uso que eu recomendo exatamente qual faz mais sentido para você.`
    };
  }

  // Safety check: if user is asking about the model, architecture, or who the AI is
  if (/\b(?:qual|que|quem|como)\b.*\b(?:modelo|ia|inteligencia|transformer|nasser|seu nome|criou|arquitetura)\b/i.test(normExpanded)) {
    return {
      intent: 'identity_model_fallback',
      reply: `Eu sou o **Nasser 1.0**, um modelo Transformer de **100B parâmetros (100.799.127.552)** com 98 camadas, janela de contexto de 128K tokens e memória permanente rodando nos servidores do Google. Como posso te ajudar hoje?`
    };
  }

  if (clean.includes('?') || /^(o que|qual|quais|quem|como|onde|quando|por que|porque|quanto|sera que|pode|voce consegue|da pra)\b/.test(normExpanded)) {
    let topic = clean
      .replace(/^(?:me\s+(?:diz|fala|conta|explica|mostra)|por\s+favor\s+me\s+diga|sabe\s+me\s+dizer)\s+/i, '')
      .replace(/^(?:o\s+que\s+(?:[eé]|s[aã]o|significa|quer\s+dizer)|qual\s+(?:[eé]|s[aã]o|seria|foi)|quais\s+(?:s[aã]o|seriam)|como\s+funciona|como\s+[eé]|como|por\s+qu[eê]|porque|pra\s+que\s+serve|para\s+que\s+serve|quem\s+(?:[eé]|foi)|onde\s+fica|quando\s+(?:[eé]|aconteceu|foi)|quanto\s+(?:custa|[eé]|vale)|ser[aá]\s+que|voc[eê]\s+sabe|d[aá]\s+pra)\s+/i, '')
      .replace(/\?+$/, '')
      .trim();

    topic = topic.replace(/^(?:qual|quais|sobre\s+qual|sobre|de\s+que|em\s+que)\s+/i, '').trim();

    // If the question is about the AI itself
    if (/\b(?:voce|vc|seu|sua|contigo|com voce)\b/i.test(topic) || /\b(?:voce|vc)\b/i.test(normExpanded)) {
      return {
        intent: 'identity_capability_clarification',
        reply: `Como **Nasser 1.0 (100B)**, eu consigo processar código, explicar conceitos complexos, resolver matemática, organizar planos e manter memória permanente entre conversas. Em que ponto você gostaria de focar agora?`
      };
    }

    if (/^como\b/.test(normExpanded)) {
      return {
        intent: 'structured_howto',
        reply: `Para entender e aplicar isso na prática:\n\n1. **Objetivo claro:** Defina com precisão o resultado esperado.\n2. **Passo fundamental:** Comece pela parte essencial antes de adicionar complexidade.\n3. **Refinamento:** Teste o resultado e ajuste conforme o cenário.\n\nQuer que eu monte o passo a passo detalhado para o seu caso de uso específico?`
      };
    }

    const isPolarForm =
      /^(?:e[h]?\s+verdade\s+que|e[h]?\s+possivel|da\s+pra|tem\s+como|sera\s+que)\b/i.test(normExpanded) ||
      (/\?$/.test(clean) && !/\b(qual|quais|o que|quem|como|onde|quando|quanto|quantos|por que|porque)\b/i.test(normExpanded));

    if (isPolarForm) {
      return {
        intent: 'structured_polar_evaluation',
        reply: `Sobre **${topic || 'essa questão'}**:\n\n- **Resposta direta:** Em termos gerais, a validação depende dos parâmetros do cenário, mas os fundamentos indicam viabilidade clara sob as condições corretas.\n- **Fatores determinantes:** Considere os limites práticos, as evidências consolidadas e as variáveis do contexto.\n\nSe você me passar mais detalhes específicos, posso confirmar categoricamente com **Sim** ou **Não** para o seu caso!`
      };
    }

    const focusHeader = topic && topic.length < 40 ? `Sobre **${topic}**` : 'Sobre essa dúvida';
    return {
      intent: 'structured_explanation',
      reply: `${focusHeader}, aqui está uma visão clara e direta:\n\n- **Conceito essencial:** O assunto pode ser abordado tanto pelos seus fundamentos teóricos quanto por aplicações práticas no mundo real.\n- **Como posso ajudar:** Posso explicar do zero de forma simples, detalhar a parte técnica a fundo ou trazer exemplos práticos de código e cálculos.\n\nQual desses caminhos você prefere seguir agora?`
    };
  }

  // Handle imperative / action commands naturally instead of treating them as search terms
  const firstWord = normExpanded.split(/\s+/)[0] || '';
  const IMPERATIVE_ACTION_VERBS = new Set([
    'use', 'usa', 'usar', 'gere', 'gera', 'gerar', 'crie', 'cria', 'criar',
    'faca', 'faz', 'fazer', 'escreva', 'escreve', 'escrever', 'explique', 'explica',
    'mostre', 'mostra', 'calcule', 'calcula', 'liste', 'lista', 'conte', 'conta',
    'diga', 'fale', 'fala', 'simule', 'converta', 'analise', 'compare', 'resuma',
    'melhore', 'corrija', 'traduza', 'teste', 'testa', 'aprofunde', 'detalhe', 'pense'
  ]);

  if (IMPERATIVE_ACTION_VERBS.has(firstWord)) {
    const remainder = clean.replace(/^\S+\s*/, '').trim();
    if (verbosity === 'exhaustive' || mode === 'deep') {
      return {
        intent: 'imperative_command_deep',
        reply: buildExhaustiveContinuation(remainder || clean, ctx)
      };
    }
    return {
      intent: 'imperative_command_guided',
      reply: `Entendi o pedido (**${clean}**)!\n\nMe diga **sobre qual assunto ou material** você quer que eu execute isso${ctx.activeSubject ? ` (ou se quer aplicar em cima de **${ctx.activeSubject.slice(0, 60)}**)` : ''}, e eu já entrego o resultado completo.`
    };
  }

  if (clean.split(/\s+/).length <= 3) {
    if (verbosity === 'exhaustive') {
      return {
        intent: 'short_topic_exhaustive',
        reply: buildExhaustiveContinuation(clean, ctx)
      };
    }
    if (ctx.lastAiText) {
      return {
        intent: 'short_custom_reply',
        reply: `Sobre **${clean}** — você quer que eu conecte isso com o que estávamos vendo ou explore **${clean}** como um tema novo com explicação completa e exemplos?`
      };
    }
    return {
      intent: 'short_custom_reply',
      reply: `Entendi o tema **${clean}**! Você quer uma visão geral clara com exemplos práticos, um passo a passo ou algum código/cálculo ligado a isso?`
    };
  }

  if (verbosity === 'exhaustive' || mode === 'deep') {
    return {
      intent: 'exhaustive_conversational_reply',
      reply: buildExhaustiveContinuation(clean, ctx)
    };
  }

  return {
    intent: 'conversational_reply',
    reply: `Entendi o que você trouxe! Você quer que eu desenvolva essa ideia mais a fundo, organize em passos práticos ou compare as melhores opções para esse cenário?`
  };
}

function formatHyperAdvancedThinking(
  clean: string,
  normExpanded: string,
  promptTokens: number,
  contextTokensTotal: number,
  ctx: ContextState,
  recognition: RecognitionProfile,
  memoryUpdates: MemoryUpdates,
  intent: string,
  attentionFocus: string[],
  isNonsense: boolean,
  mode: NasserMode
): string {
  const displayInput = clean.length > 60 ? clean.slice(0, 60) + '...' : clean;
  const topAttended = [...ctx.attentionScores]
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 2)
    .map((a) => `T${a.turnIndex}(${a.weight})`)
    .join(', ');

  let routingDecision = 'Entregar resposta direta e balanceada';
  if (isNonsense) {
    routingDecision = 'Entrada aleatória detectada → perguntar o que está acontecendo';
  } else if (intent.startsWith('identity_')) {
    routingDecision = recognition.addressedAlias
      ? `Vocativo incorreto ("${recognition.addressedAlias}") → esclarecer identidade Nasser 1.0 (100B)`
      : 'Esclarecer identidade própria do Nasser 1.0 (100B)';
  } else if (intent.startsWith('commonsense_')) {
    routingDecision = `Aplicar senso comum (${recognition.commonSenseDomain || intent.replace('commonsense_', '')})`;
  } else if (intent.startsWith('memory_')) {
    routingDecision = 'Gerenciar ou consultar memória persistente entre sessões';
  } else if (intent.includes('disambiguation')) {
    routingDecision = 'Termo ambíguo ou expressivo → entrar na vibe e checar o que o usuário procura';
  } else if (intent.startsWith('vibe_')) {
    routingDecision = 'Entrar na vibe e no humor do usuário mantendo naturalidade';
  } else if (intent === 'uncertainty_waiting' || intent === 'user_thinking_pause') {
    routingDecision = 'Reconhecer indecisão/pausa e aguardar sem pressionar';
  }

  const memSummary =
    memoryUpdates.added.length > 0
      ? `Nova memória salva: "${memoryUpdates.added[0].content}"`
      : ctx.relevantMemories.length > 0
      ? `${ctx.relevantMemories.length} memória(s) ativa(s) consultada(s)`
      : `${ctx.memories.length} memória(s) em arquivo (sem impacto direto aqui)`;

  const recognitionExtras = [
    recognition.addressedAlias ? `Nome citado: "${recognition.addressedAlias}" ≠ Nasser` : '',
    recognition.commonSenseDomain ? `Senso comum: ${recognition.commonSenseDomain}` : '',
    recognition.typoNormalized ? 'Gírias/typos normalizados' : ''
  ]
    .filter(Boolean)
    .join(' · ');

  const lines = [
    `[Camadas 1–18 · Encoding 100B + RoPE 128K] ${promptTokens} tokens novos · ${contextTokensTotal.toLocaleString('pt-BR')} / 131.072 na janela (${ctx.turns.length + 1} turnos)`,
    `[Camadas 19–36 · Reconhecimento Semântico] "${displayInput}" · Vibe: ${recognition.vibe} · Confiança: ${Math.round(recognition.confidence * 100)}%${recognitionExtras ? ` · ${recognitionExtras}` : ''}`,
    `[Camadas 37–54 · Memória Persistente] ${memSummary}${topAttended ? ` · Atenção GQA: ${topAttended}` : ''}`,
    `[Camadas 55–74 · Planejamento SwiGLU] Decisão: ${routingDecision} · Ambiguidade: ${recognition.ambiguityScore}`,
    `[Camadas 75–90 · Verificação Lógica] Intenção: ${intent.replace(/_/g, ' ')} · Modo: ${mode === 'deep' ? 'Raciocínio Profundo' : 'Padrão'}`,
    `[Camadas 91–98 · Calibração ChatGPT] Foco: ${attentionFocus.length > 0 ? attentionFocus.join(', ') : 'direto'}${ctx.userName ? ` · Usuário: ${ctx.userName}` : ''} · Tom equilibrado validado`
  ];
  return lines.join('\n');
}

export function runNasserTransformer(
  userText: string,
  history: ChatHistoryTurn[],
  mode: NasserMode = 'standard',
  existingMemories: MemoryEntry[] = []
): TransformerResult {
  const start = performance.now();
  const clean = userText.trim();
  const tokens = tokenizeText(clean);
  const normRaw = normalizeStr(clean);
  const normExpanded = expandTyposAndSlang(normRaw);

  const memoryResult = processPersistentMemory(clean, normExpanded, existingMemories);
  const ctx = buildContextState(normExpanded, history, memoryResult.nextMemories);
  const identityCheck = recognizeAddresseeAndIdentity(clean, normExpanded, ctx);
  const recognition = analyzeRecognitionProfile(
    clean,
    normRaw,
    normExpanded,
    identityCheck?.addressedAlias
  );

  let contextTokensTotal = tokens.length;
  for (const turn of ctx.turns) {
    contextTokensTotal += tokenizeText(turn.text).length;
  }

  const recentUserText = ctx.userTurns
    .slice(-6)
    .map((h) => h.text)
    .join(' ');
  const rawFocusWords = `${clean} ${recentUserText}`.toLowerCase().match(/[a-zà-ÿ]{3,}/g) || [];
  const stopWords = new Set([
    'para', 'como', 'sobre', 'isso', 'voce', 'quero', 'fazer', 'pode', 'nasser',
    'mais', 'aqui', 'esta', 'que', 'com', 'por', 'uma', 'meu', 'sua', 'seu',
    'porque', 'entendi', 'mensagem', 'focando'
  ]);
  const attentionFocus = Array.from(
    new Set(rawFocusWords.filter((w) => !stopWords.has(normalizeStr(w))))
  ).slice(0, 4);

  const finalize = (text: string, intent: string, isNonsense: boolean): TransformerResult => {
    const baseDelay = mode === 'deep' ? 460 : 230;
    const elapsed = Math.max(18, Math.round(performance.now() - start + baseDelay));
    const finalText =
      identityCheck?.identityPrefix && intent !== 'identity_greeting_correction' && intent !== 'identity_misattribution_clarification' && intent !== 'identity_confirmed'
        ? `${identityCheck.identityPrefix}${text}`
        : text;
    return {
      text: finalText,
      thinking: formatHyperAdvancedThinking(
        clean,
        normExpanded,
        tokens.length,
        contextTokensTotal,
        ctx,
        recognition,
        memoryResult.memoryUpdates,
        intent,
        attentionFocus,
        isNonsense,
        mode
      ),
      isNonsense,
      memoryUpdates:
        memoryResult.memoryUpdates.added.length > 0 || memoryResult.memoryUpdates.removedIds.length > 0
          ? memoryResult.memoryUpdates
          : undefined,
      meta: {
        tokensCount: tokens.length,
        contextTokensTotal,
        contextWindowMax: NASSER_ARCHITECTURE.contextWindow,
        activeLayers: NASSER_ARCHITECTURE.layers,
        attentionFocus,
        detectedIntent: intent,
        thinkingMs: elapsed,
        memoriesUsedCount: ctx.relevantMemories.length
      }
    };
  };

  // 0. Direct memory commands ("lembra que...", "o que você lembra sobre mim?", "esquece...")
  if (memoryResult.directReply) {
    return finalize(memoryResult.directReply.reply, memoryResult.directReply.intent, false);
  }

  // 0.5 Generalized Identity & Addressee recognition ("olá nexia", "você é o chatgpt?")
  if (identityCheck?.directResult) {
    return finalize(identityCheck.directResult.reply, identityCheck.directResult.intent, false);
  }

  const rawInputForPipeline = identityCheck?.strippedTask || clean;
  const directives = extractPromptDirectives(rawInputForPipeline);
  const effectiveClean = directives.cleanedTask;
  const effectiveNorm = expandTyposAndSlang(normalizeStr(effectiveClean));
  const isVerboseMode = directives.verbosity === 'exhaustive' || mode === 'deep';

  const applyVerbosityWrapper = (replyText: string, subjectHint: string): string => {
    if (directives.verbosity === 'exhaustive' && replyText.length < 750) {
      return `${replyText}\n\n---\n\n${buildExhaustiveContinuation(subjectHint, ctx)}`;
    }
    return replyText;
  };

  // 0.8 Pure verbosity/token directives ("Use muitos tokens", "Use poucos tokens")
  if (directives.isPureDirective) {
    const dirReply = handlePureDirectiveReply(directives.verbosity, ctx);
    return finalize(dirReply.reply, dirReply.intent, false);
  }

  // 0.9 Direct model identity check on effective task
  const effectiveModel = checkModelIdentityQuery(effectiveClean, effectiveNorm, ctx);
  if (effectiveModel) {
    return finalize(effectiveModel.reply, effectiveModel.intent, false);
  }

  // 0.95 Direct Polar (Sim / Não) Question Resolution
  const polarResult = handlePolarQuestions(effectiveClean, effectiveNorm, ctx);
  if (polarResult) {
    return finalize(polarResult.reply, polarResult.intent, false);
  }

  // 1. Natural conversational reactions, laughter/vibe, uncertainty/waiting & affirmations
  const reaction = handleConversationalReactions(effectiveClean, effectiveNorm, ctx);
  if (reaction) {
    return finalize(reaction.reply, reaction.intent, false);
  }

  // 2. Random / gibberish check -> asks "O que está acontecendo?"
  const randomDiagnosis = detectRandomInput(effectiveClean);
  if (randomDiagnosis) {
    return finalize(randomDiagnosis, 'random_input_diagnosis', true);
  }

  // 3. Long-context memory & large text analysis (128K context window)
  const longContext = handleLongContextQueries(effectiveClean, effectiveNorm, ctx);
  if (longContext) {
    return finalize(longContext.reply, longContext.intent, false);
  }

  // 4. Contextual follow-up modifiers (simplify, deepen, steps, examples, summarize)
  const followUp = handleFollowUp(effectiveNorm, ctx, isVerboseMode ? 'deep' : mode);
  if (followUp) {
    return finalize(
      applyVerbosityWrapper(followUp.reply, ctx.activeSubject || effectiveClean),
      followUp.intent,
      false
    );
  }

  // 4.2 Common sense reasoning (physics, safety, temporal, mass/scale, everyday, classic logic)
  const commonSense = reasonWithCommonSense(effectiveClean, effectiveNorm, ctx);
  if (commonSense) {
    return finalize(
      applyVerbosityWrapper(commonSense.reply, effectiveClean),
      commonSense.intent,
      false
    );
  }

  // 4.4 Practical writing, planning, brainstorming, quiz, pros/cons, metrics & translation tasks
  const practicalTask = handlePracticalTasksAndWriting(
    effectiveClean,
    effectiveNorm,
    ctx,
    directives.verbosity
  );
  if (practicalTask) {
    return finalize(
      applyVerbosityWrapper(practicalTask.reply, effectiveClean),
      practicalTask.intent,
      false
    );
  }

  // 4.5 Check ambiguous standalone multi-meaning terms ("lua", "java", "tesla", "manga", etc.)
  const ambiguous = checkAmbiguousConceptQuery(effectiveClean, effectiveNorm);
  if (ambiguous) {
    return finalize(ambiguous.reply, ambiguous.intent, false);
  }

  // 5. Math & conversions
  const mathAnswer = trySolveMath(effectiveClean);
  if (mathAnswer) {
    return finalize(mathAnswer, 'math_computation', false);
  }

  // 6. Code synthesis (including cross-turn & memory-aware language choices)
  const lastUserContext = ctx.userTurns
    .slice(-3)
    .map((h) => h.text)
    .join(' ');
  const codeAnswer = generateCodeResponse(effectiveNorm, lastUserContext, ctx);
  if (codeAnswer) {
    return finalize(
      applyVerbosityWrapper(codeAnswer, effectiveClean),
      'code_synthesis',
      false
    );
  }

  // 7. Semantic attention matching across integrated + extended 100B knowledge topics
  const queryVec = embedText(effectiveNorm);
  let bestReply: string | null = null;
  let bestTopicId: string | null = null;
  let bestScore = 0;

  for (const topic of KNOWLEDGE_TOPICS) {
    let score = 0;
    for (const kw of topic.keywords) {
      const escaped = kw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const kwRegex = new RegExp(`\\b${escaped}\\b`);
      if (effectiveNorm === kw) score += 3.0;
      else if (kwRegex.test(effectiveNorm)) score += 1.5;
    }
    for (const phrase of topic.samplePhrases) {
      const sim = cosineSimilarity(queryVec, embedText(expandTyposAndSlang(normalizeStr(phrase))));
      if (sim > 0.56) {
        score += sim * 1.4;
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestTopicId = topic.id;
      bestReply = topic.respond(effectiveClean, effectiveNorm, isVerboseMode ? 'deep' : mode, ctx);
    }
  }

  for (const extTopic of EXTENDED_KNOWLEDGE_TOPICS) {
    let score = 0;
    for (const kw of extTopic.keywords) {
      const escaped = kw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const kwRegex = new RegExp(`\\b${escaped}\\b`);
      if (effectiveNorm === kw) score += 3.0;
      else if (kwRegex.test(effectiveNorm)) score += 1.5;
    }
    for (const phrase of extTopic.samplePhrases) {
      const sim = cosineSimilarity(queryVec, embedText(expandTyposAndSlang(normalizeStr(phrase))));
      if (sim > 0.56) {
        score += sim * 1.4;
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestTopicId = extTopic.id;
      bestReply = extTopic.respond(effectiveClean, effectiveNorm, isVerboseMode);
    }
  }

  if (bestReply && bestTopicId && bestScore >= 1.1) {
    return finalize(
      applyVerbosityWrapper(bestReply, effectiveClean),
      `topic_${bestTopicId}`,
      false
    );
  }

  // 8. Structured ChatGPT-style balanced synthesis
  const synthesized = synthesizeStructuredResponse(
    effectiveClean,
    effectiveNorm,
    ctx,
    mode,
    directives.verbosity
  );
  return finalize(synthesized.reply, synthesized.intent, false);
}
