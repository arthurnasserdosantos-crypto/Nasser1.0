/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef } from 'react';
import {
  MessageSquare,
  Plus,
  Trash2,
  Edit2,
  Check,
  ArrowUp,
  Download,
  Upload,
  BrainCircuit,
  Code2,
  Copy,
  CheckCheck,
  PanelLeft,
  RotateCcw,
  ShieldAlert,
  Search,
  Square,
  ChevronDown,
  ChevronRight,
  Sparkles,
  FileText,
  Terminal,
  Compass,
  BookmarkCheck,
  Database,
  KeyRound,
  Play,
  Smartphone,
  X
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import type {
  MemoryCategory,
  MemoryEntry,
  MemoryUpdates,
  NasserMode,
  TransformerArchitecture,
  TransformerInferenceMeta
} from './engine/transformerEngine';

const SERVER_NASSER_ARCHITECTURE: TransformerArchitecture = {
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

interface Message {
  id: string;
  sender: 'user' | 'ai';
  text: string;
  thinking?: string;
  isNonsense?: boolean;
  memoryNote?: string;
  meta?: TransformerInferenceMeta;
  timestamp: string;
}

interface Conversation {
  id: string;
  title: string;
  updatedAt: number;
  messages: Message[];
}

interface PublicApiKey {
  id: string;
  name: string;
  maskedKey: string;
  createdAt: number;
  lastUsedAt: number | null;
}

interface CreatedApiKeyOnce {
  id: string;
  name: string;
  secretKey: string;
  bearerHeader: string;
}

type MobileOS = 'android' | 'ios' | 'desktop';

interface DeviceInfo {
  isMobile: boolean;
  os: MobileOS;
  isTouch: boolean;
}

function detectDevice(): DeviceInfo {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') {
    return { isMobile: false, os: 'desktop', isTouch: false };
  }
  const ua = navigator.userAgent || '';
  const isIos =
    /iPhone|iPad|iPod/i.test(ua) ||
    (typeof navigator.platform === 'string' &&
      navigator.platform === 'MacIntel' &&
      navigator.maxTouchPoints > 1);
  const isAndroid = /Android/i.test(ua);
  const isTouch = navigator.maxTouchPoints > 0;
  const isSmallScreen = window.innerWidth <= 768;
  const isMobile = isIos || isAndroid || isSmallScreen;

  return {
    isMobile,
    os: isIos ? 'ios' : isAndroid ? 'android' : 'desktop',
    isTouch
  };
}

const STORAGE_KEY = 'nasser_1_0_state_v14';
const LEGACY_STORAGE_KEYS = [
  'nasser_1_0_state_v13',
  'nasser_1_0_state_v12',
  'nasser_1_0_state_v11',
  'nasser_1_0_state_v10',
  'nasser_1_0_state_v9',
  'nasser_1_0_state_v8',
  'nasser_1_0_state_v7',
  'nasser_1_0_state_v6',
  'nasser_1_0_state_v5',
  'nasser_1_0_state_v4'
];

const MEMORY_CATEGORY_LABELS: Record<MemoryCategory, string> = {
  identity: 'Identidade',
  preference: 'Preferência',
  project: 'Projeto',
  fact: 'Fato salvo'
};

function makeId(prefix: string) {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
}

function createInitialConversation(): Conversation {
  return {
    id: makeId('conv'),
    title: 'Nova conversa',
    updatedAt: Date.now(),
    messages: []
  };
}

function renderInlineMarkdown(line: string, keyPrefix: string): React.ReactNode[] {
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  const parts = line.split(tokenRegex);

  return parts.map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={key} className="font-semibold text-zinc-50">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={key}
          className="px-1.5 py-0.5 mx-0.5 rounded bg-zinc-800/90 text-sky-300 font-mono text-[0.86em] border border-zinc-700/60"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return (
        <em key={key} className="italic text-zinc-300">
          {part.slice(1, -1)}
        </em>
      );
    }
    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

const STARTER_PROMPTS = [
  {
    title: 'Escrever código limpo',
    description: 'Crie uma função ou jogo rápido em Python, JS ou HTML',
    prompt: 'Crie uma calculadora simples em Python',
    icon: Terminal
  },
  {
    title: 'Resumir texto longo',
    description: 'Extraia temas e pontos centrais na janela de 128K',
    prompt:
      'Resuma os principais pontos: Modelos Transformer modernos utilizam mecanismos de autoatenção GQA em 98 camadas para compreender contexto extenso de até 128K tokens sem perder coerência entre parágrafos distantes.',
    icon: FileText
  },
  {
    title: 'Explicar um conceito',
    description: 'Entenda a arquitetura de 100B parâmetros e raciocínio',
    prompt: 'Como funciona o seu modelo de 100B parâmetros?',
    icon: Compass
  },
  {
    title: 'Testar memória persistente',
    description: 'Salve preferências para o Nasser lembrar em novas conversas',
    prompt: 'Lembra que eu prefiro respostas diretas com exemplos em TypeScript',
    icon: Sparkles
  }
];

function mergeMemories(current: MemoryEntry[], updates?: MemoryUpdates): MemoryEntry[] {
  if (!updates) return current;
  const removed = new Set(updates.removedIds || []);
  const filtered = current.filter((m) => !removed.has(m.id));
  const seen = new Set(filtered.map((m) => m.content.toLowerCase()));
  const next = [...filtered];
  for (const item of updates.added || []) {
    if (!seen.has(item.content.toLowerCase())) {
      next.push(item);
      seen.add(item.content.toLowerCase());
    }
  }
  return next.slice(-100);
}

export default function App() {
  const [state, setState] = useState<{
    currentConvId: string;
    architecture: TransformerArchitecture;
    conversations: Record<string, Conversation>;
    memories: MemoryEntry[];
  }>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && parsed.conversations && Object.keys(parsed.conversations).length > 0) {
          return {
            ...parsed,
            architecture: SERVER_NASSER_ARCHITECTURE,
            memories: Array.isArray(parsed.memories) ? parsed.memories : []
          };
        }
      }

      for (const oldKey of LEGACY_STORAGE_KEYS) {
        const legacyRaw = localStorage.getItem(oldKey);
        if (legacyRaw) {
          const legacyParsed = JSON.parse(legacyRaw);
          if (legacyParsed && legacyParsed.conversations && Object.keys(legacyParsed.conversations).length > 0) {
            const migratedConversations: Record<string, Conversation> = {};
            for (const [cid, conv] of Object.entries(legacyParsed.conversations as Record<string, Conversation>)) {
              migratedConversations[cid] = {
                ...conv,
                messages: (conv.messages || []).map((m, idx) => ({
                  ...m,
                  id: m.id || `${cid}_m_${idx}`,
                  meta: m.meta
                    ? {
                        ...m.meta,
                        contextTokensTotal: m.meta.contextTokensTotal ?? m.meta.tokensCount ?? 0,
                        contextWindowMax: m.meta.contextWindowMax ?? SERVER_NASSER_ARCHITECTURE.contextWindow
                      }
                    : undefined
                }))
              };
            }
            const validConvId = migratedConversations[legacyParsed.currentConvId]
              ? legacyParsed.currentConvId
              : Object.keys(migratedConversations)[0];
            return {
              currentConvId: validConvId,
              architecture: SERVER_NASSER_ARCHITECTURE,
              conversations: migratedConversations,
              memories: Array.isArray(legacyParsed.memories) ? legacyParsed.memories : []
            };
          }
        }
      }
    } catch (e) {
      console.warn('Falha ao carregar localStorage', e);
    }

    const initialConv = createInitialConversation();
    return {
      currentConvId: initialConv.id,
      architecture: SERVER_NASSER_ARCHITECTURE,
      conversations: {
        [initialConv.id]: initialConv
      },
      memories: []
    };
  });

  const [input, setInput] = useState('');
  const [mode, setMode] = useState<NasserMode>('standard');
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [memoryModalOpen, setMemoryModalOpen] = useState(false);
  const [newMemoryText, setNewMemoryText] = useState('');
  const [apiKeysModalOpen, setApiKeysModalOpen] = useState(false);
  const [apiKeys, setApiKeys] = useState<PublicApiKey[]>([]);
  const [maxApiKeys, setMaxApiKeys] = useState(2);
  const [apiKeysLoading, setApiKeysLoading] = useState(false);
  const [isCreatingKey, setIsCreatingKey] = useState(false);
  const [newKeyName, setNewKeyName] = useState('');
  const [apiKeyError, setApiKeyError] = useState<string | null>(null);
  const [createdKeyOnce, setCreatedKeyOnce] = useState<CreatedApiKeyOnce | null>(null);
  const [copiedApiField, setCopiedApiField] = useState<'secret' | 'bearer' | 'curl' | 'endpoint' | null>(null);
  const [isTestingKey, setIsTestingKey] = useState(false);
  const [keyTestResult, setKeyTestResult] = useState<{ ok: boolean; message: string } | null>(null);
  const [editingConvId, setEditingConvId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [deviceInfo, setDeviceInfo] = useState<DeviceInfo>(() => detectDevice());
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => {
    if (typeof window !== 'undefined') {
      return window.innerWidth > 768;
    }
    return true;
  });
  const [searchFilter, setSearchFilter] = useState('');
  const [copiedCodeIndex, setCopiedCodeIndex] = useState<string | null>(null);
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [expandedThinking, setExpandedThinking] = useState<Record<string, boolean>>({});

  const chatScrollRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const modelMenuRef = useRef<HTMLDivElement>(null);
  const streamCancelRef = useRef<boolean>(false);
  const abortControllerRef = useRef<AbortController | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const memoriesRef = useRef<MemoryEntry[]>(state.memories);

  useEffect(() => {
    memoriesRef.current = state.memories;
  }, [state.memories]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (e) {
      console.error('Erro ao salvar', e);
    }
  }, [state]);

  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [state.currentConvId, state.conversations, isGenerating]);

  useEffect(() => {
    const handleResize = () => {
      setDeviceInfo(detectDevice());
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (modelMenuRef.current && !modelMenuRef.current.contains(event.target as Node)) {
        setModelMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const fetchApiKeys = async () => {
    setApiKeysLoading(true);
    setApiKeyError(null);
    try {
      const res = await fetch('/api/keys');
      if (!res.ok) throw new Error('Falha ao carregar chaves.');
      const data = (await res.json()) as { keys?: PublicApiKey[]; maxKeys?: number };
      setApiKeys(Array.isArray(data.keys) ? data.keys : []);
      if (typeof data.maxKeys === 'number') {
        setMaxApiKeys(data.maxKeys);
      }
    } catch {
      setApiKeyError('Não foi possível carregar as chaves do servidor.');
    } finally {
      setApiKeysLoading(false);
    }
  };

  useEffect(() => {
    void fetchApiKeys();
  }, []);

  useEffect(() => {
    if (apiKeysModalOpen) {
      void fetchApiKeys();
    }
  }, [apiKeysModalOpen]);

  const currentConv = state.conversations[state.currentConvId] || Object.values(state.conversations)[0];

  const showNotice = (msg: string) => {
    setStatusNotice(msg);
    setTimeout(() => setStatusNotice(null), 3200);
  };

  const copyApiField = (text: string, field: 'secret' | 'bearer' | 'curl' | 'endpoint') => {
    navigator.clipboard.writeText(text);
    setCopiedApiField(field);
    setTimeout(() => setCopiedApiField(null), 1800);
  };

  const handleCreateApiKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isCreatingKey || apiKeys.length >= maxApiKeys) return;
    setIsCreatingKey(true);
    setApiKeyError(null);
    setKeyTestResult(null);

    try {
      const res = await fetch('/api/keys', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: newKeyName.trim() })
      });
      const data = (await res.json()) as {
        error?: string;
        key?: PublicApiKey;
        secretKey?: string;
        bearerHeader?: string;
        maxKeys?: number;
      };

      if (!res.ok || !data.key || !data.secretKey || !data.bearerHeader) {
        setApiKeyError(data.error || 'Não foi possível gerar a chave de API.');
        return;
      }

      setApiKeys((prev) => [...prev, data.key!]);
      if (typeof data.maxKeys === 'number') setMaxApiKeys(data.maxKeys);
      setCreatedKeyOnce({
        id: data.key.id,
        name: data.key.name,
        secretKey: data.secretKey,
        bearerHeader: data.bearerHeader
      });
      setNewKeyName('');
      showNotice('Chave de API gerada.');
    } catch {
      setApiKeyError('Erro de conexão ao gerar chave de API.');
    } finally {
      setIsCreatingKey(false);
    }
  };

  const handleRevokeApiKey = async (id: string) => {
    setApiKeyError(null);
    try {
      const res = await fetch(`/api/keys/${encodeURIComponent(id)}`, {
        method: 'DELETE'
      });
      const data = (await res.json()) as {
        error?: string;
        keys?: PublicApiKey[];
        maxKeys?: number;
      };
      if (!res.ok) {
        setApiKeyError(data.error || 'Falha ao revogar chave.');
        return;
      }
      setApiKeys(Array.isArray(data.keys) ? data.keys : []);
      if (createdKeyOnce?.id === id) {
        setCreatedKeyOnce(null);
        setKeyTestResult(null);
      }
      showNotice('Chave revogada.');
    } catch {
      setApiKeyError('Erro de conexão ao revogar chave.');
    }
  };

  const handleTestBearerKey = async () => {
    if (!createdKeyOnce || isTestingKey) return;
    setIsTestingKey(true);
    setKeyTestResult(null);
    try {
      const res = await fetch('/api/nasser', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${createdKeyOnce.secretKey}`
        },
        body: JSON.stringify({
          message: 'olá',
          mode: 'standard'
        })
      });
      const data = (await res.json()) as { apiKeyVerified?: boolean; authenticatedKeyName?: string; error?: string };
      if (!res.ok || !data.apiKeyVerified) {
        setKeyTestResult({
          ok: false,
          message: data.error || `Falha na verificação (${res.status}).`
        });
        return;
      }
      setKeyTestResult({
        ok: true,
        message: `200 OK · Cabeçalho Bearer validado no servidor (${data.authenticatedKeyName || createdKeyOnce.name})`
      });
      void fetchApiKeys();
    } catch {
      setKeyTestResult({
        ok: false,
        message: 'Erro de rede ao testar cabeçalho Bearer.'
      });
    } finally {
      setIsTestingKey(false);
    }
  };

  const stopGeneration = () => {
    streamCancelRef.current = true;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsGenerating(false);
  };

  const runServerInference = async (
    convId: string,
    userText: string,
    historyBeforeTurn: Message[],
    aiMsgId: string,
    nextMessages: Message[],
    nextTitle: string
  ) => {
    setState((prev) => {
      const targetConv = prev.conversations[convId];
      if (!targetConv) return prev;
      return {
        ...prev,
        conversations: {
          ...prev.conversations,
          [convId]: {
            ...targetConv,
            title: nextTitle,
            updatedAt: Date.now(),
            messages: nextMessages
          }
        }
      };
    });

    streamCancelRef.current = false;
    const controller = new AbortController();
    abortControllerRef.current = controller;
    setIsGenerating(true);

    try {
      const response = await fetch('/api/nasser', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          message: userText,
          mode,
          memories: memoriesRef.current,
          history: historyBeforeTurn.slice(-64).map((m) => ({
            sender: m.sender,
            text: m.text,
            isNonsense: m.isNonsense
          }))
        })
      });

      if (!response.ok) {
        throw new Error(`Servidor retornou status ${response.status}`);
      }

      const inference = (await response.json()) as {
        text: string;
        thinking: string;
        isNonsense: boolean;
        memoryUpdates?: MemoryUpdates;
        meta: TransformerInferenceMeta;
      };

      if (streamCancelRef.current) {
        setIsGenerating(false);
        return;
      }

      const memNote = inference.memoryUpdates?.updatedNote;

      if (inference.isNonsense) {
        setState((prev) => {
          const targetConv = prev.conversations[convId];
          if (!targetConv) return prev;
          return {
            ...prev,
            memories: mergeMemories(prev.memories, inference.memoryUpdates),
            conversations: {
              ...prev.conversations,
              [convId]: {
                ...targetConv,
                updatedAt: Date.now(),
                messages: targetConv.messages.map((m) =>
                  m.id === aiMsgId
                    ? {
                        ...m,
                        text: inference.text,
                        thinking: inference.thinking,
                        isNonsense: true,
                        memoryNote: memNote,
                        meta: inference.meta
                      }
                    : m
                )
              }
            }
          };
        });
        setIsGenerating(false);
        return;
      }

      setState((prev) => {
        const targetConv = prev.conversations[convId];
        if (!targetConv) return prev;
        return {
          ...prev,
          memories: mergeMemories(prev.memories, inference.memoryUpdates),
          conversations: {
            ...prev.conversations,
            [convId]: {
              ...targetConv,
              messages: targetConv.messages.map((m) =>
                m.id === aiMsgId
                  ? { ...m, thinking: inference.thinking, memoryNote: memNote, meta: inference.meta }
                  : m
              )
            }
          }
        };
      });

      await new Promise((resolve) => setTimeout(resolve, mode === 'deep' ? 280 : 140));

      const chunks = inference.text.match(/\S+\s*|\n+/g) || [inference.text];
      let currentText = '';

      for (let i = 0; i < chunks.length; i++) {
        if (streamCancelRef.current) break;
        currentText += chunks[i];
        const snapshot = currentText;

        setState((prev) => {
          const targetConv = prev.conversations[convId];
          if (!targetConv) return prev;
          return {
            ...prev,
            conversations: {
              ...prev.conversations,
              [convId]: {
                ...targetConv,
                updatedAt: Date.now(),
                messages: targetConv.messages.map((m) =>
                  m.id === aiMsgId ? { ...m, text: snapshot } : m
                )
              }
            }
          };
        });

        await new Promise((resolve) => setTimeout(resolve, 11));
      }
    } catch (error) {
      if ((error as Error)?.name !== 'AbortError') {
        setState((prev) => {
          const targetConv = prev.conversations[convId];
          if (!targetConv) return prev;
          return {
            ...prev,
            conversations: {
              ...prev.conversations,
              [convId]: {
                ...targetConv,
                updatedAt: Date.now(),
                messages: targetConv.messages.map((m) =>
                  m.id === aiMsgId
                    ? {
                        ...m,
                        text: 'Não foi possível alcançar o servidor do Nasser 1.0 (100B) agora. Tente enviar novamente.'
                      }
                    : m
                )
              }
            }
          };
        });
      }
    } finally {
      abortControllerRef.current = null;
      setIsGenerating(false);
    }
  };

  const handleSendMessage = async (textToSend?: string) => {
    if (isGenerating) return;

    const text = (textToSend !== undefined ? textToSend : input).trim();
    if (!text) return;

    const timeStr = new Date().toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit' });
    const convId = currentConv.id;
    const isFirstPrompt = currentConv.title === 'Nova conversa' || currentConv.title === 'Nova Conversa';
    const newTitle = isFirstPrompt ? (text.length > 32 ? text.slice(0, 32) + '...' : text) : currentConv.title;

    const userMsg: Message = { id: makeId('msg'), sender: 'user', text, timestamp: timeStr };
    const aiMsgId = makeId('msg');
    const placeholderAiMsg: Message = {
      id: aiMsgId,
      sender: 'ai',
      text: '',
      isNonsense: false,
      timestamp: timeStr
    };

    if (textToSend === undefined) {
      setInput('');
      if (textareaRef.current) {
        textareaRef.current.style.height = 'auto';
      }
    }

    await runServerInference(
      convId,
      text,
      currentConv.messages,
      aiMsgId,
      [...currentConv.messages, userMsg, placeholderAiMsg],
      newTitle
    );
  };

  const handleRegenerateMessage = async (aiIndex: number) => {
    if (isGenerating) return;
    const msgs = currentConv.messages;
    let prevUserMsg: Message | null = null;
    for (let i = aiIndex - 1; i >= 0; i--) {
      if (msgs[i].sender === 'user') {
        prevUserMsg = msgs[i];
        break;
      }
    }
    if (!prevUserMsg) return;

    const historyBeforeUser = msgs.slice(0, msgs.indexOf(prevUserMsg));
    const timeStr = new Date().toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit' });
    const newAiId = makeId('msg');
    const placeholderAiMsg: Message = {
      id: newAiId,
      sender: 'ai',
      text: '',
      isNonsense: false,
      timestamp: timeStr
    };

    const truncated = [...msgs.slice(0, aiIndex), placeholderAiMsg];
    await runServerInference(
      currentConv.id,
      prevUserMsg.text,
      historyBeforeUser,
      newAiId,
      truncated,
      currentConv.title
    );
  };

  const createNewChat = () => {
    if (isGenerating) stopGeneration();
    const newConv = createInitialConversation();
    setState((prev) => ({
      ...prev,
      currentConvId: newConv.id,
      conversations: {
        ...prev.conversations,
        [newConv.id]: newConv
      }
    }));
    setEditingConvId(null);
    if (deviceInfo.isMobile) setSidebarOpen(false);
    textareaRef.current?.focus();
  };

  const deleteConv = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    const keys = Object.keys(state.conversations);
    if (keys.length <= 1) {
      createNewChat();
      return;
    }

    const updated = { ...state.conversations };
    delete updated[id];
    const nextId = state.currentConvId === id ? Object.keys(updated)[0] : state.currentConvId;

    setState((prev) => ({
      ...prev,
      currentConvId: nextId,
      conversations: updated
    }));
  };

  const startRename = (id: string, currentTitle: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setEditingConvId(id);
    setEditingTitle(currentTitle);
  };

  const saveRename = (id: string) => {
    if (!editingTitle.trim()) return;
    setState((prev) => ({
      ...prev,
      conversations: {
        ...prev.conversations,
        [id]: {
          ...prev.conversations[id],
          title: editingTitle.trim(),
          updatedAt: Date.now()
        }
      }
    }));
    setEditingConvId(null);
  };

  const clearCurrentChat = () => {
    if (isGenerating) stopGeneration();
    setState((prev) => ({
      ...prev,
      conversations: {
        ...prev.conversations,
        [currentConv.id]: {
          ...currentConv,
          title: 'Nova conversa',
          updatedAt: Date.now(),
          messages: []
        }
      }
    }));
  };

  const exportModelJSON = () => {
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(state, null, 2));
    const dlAnchor = document.createElement('a');
    dlAnchor.setAttribute('href', dataStr);
    dlAnchor.setAttribute('download', `nasser-1.0-100b-${Date.now()}.json`);
    document.body.appendChild(dlAnchor);
    dlAnchor.click();
    dlAnchor.remove();
    showNotice('Conversas e memória exportadas.');
  };

  const handleImportJSON = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (evt) => {
      try {
        const parsed = JSON.parse(evt.target?.result as string);
        if (parsed && parsed.conversations && parsed.currentConvId) {
          setState({
            ...parsed,
            architecture: SERVER_NASSER_ARCHITECTURE,
            memories: Array.isArray(parsed.memories) ? parsed.memories : []
          });
          showNotice('Conversas importadas.');
        } else {
          showNotice('Arquivo JSON inválido.');
        }
      } catch {
        showNotice('Erro ao ler o arquivo JSON.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const copyCodeToClipboard = (codeText: string, idxKey: string) => {
    navigator.clipboard.writeText(codeText);
    setCopiedCodeIndex(idxKey);
    setTimeout(() => setCopiedCodeIndex(null), 1800);
  };

  const copyFullMessage = (text: string, msgId: string) => {
    navigator.clipboard.writeText(text);
    setCopiedMessageId(msgId);
    setTimeout(() => setCopiedMessageId(null), 1800);
  };

  const renderMarkdownBlock = (blockText: string, keyPrefix: string) => {
    const lines = blockText.split('\n');
    return (
      <div key={keyPrefix} className="space-y-2">
        {lines.map((line, lIdx) => {
          const lineKey = `${keyPrefix}-l-${lIdx}`;
          const trimmed = line.trim();

          if (!trimmed) {
            return <div key={lineKey} className="h-1" />;
          }

          if (trimmed.startsWith('### ')) {
            return (
              <h4 key={lineKey} className="text-[15px] font-semibold text-zinc-100 pt-1.5">
                {renderInlineMarkdown(trimmed.slice(4), lineKey)}
              </h4>
            );
          }

          if (trimmed.startsWith('## ')) {
            return (
              <h3 key={lineKey} className="text-base font-semibold text-zinc-100 pt-2">
                {renderInlineMarkdown(trimmed.slice(3), lineKey)}
              </h3>
            );
          }

          if (trimmed.startsWith('# ')) {
            return (
              <h2 key={lineKey} className="text-lg font-semibold text-zinc-100 pt-2">
                {renderInlineMarkdown(trimmed.slice(2), lineKey)}
              </h2>
            );
          }

          if (/^[-*]\s+/.test(trimmed)) {
            return (
              <div key={lineKey} className="flex items-start gap-2.5 pl-1">
                <span className="text-zinc-500 mt-1.5 text-[10px]">•</span>
                <span className="flex-1 leading-[1.7] text-zinc-200">
                  {renderInlineMarkdown(trimmed.replace(/^[-*]\s+/, ''), lineKey)}
                </span>
              </div>
            );
          }

          const numMatch = trimmed.match(/^(\d+\.)\s+(.*)$/);
          if (numMatch) {
            return (
              <div key={lineKey} className="flex items-start gap-2.5 pl-1">
                <span className="text-zinc-400 font-mono text-xs mt-1 tabular-nums shrink-0">
                  {numMatch[1]}
                </span>
                <span className="flex-1 leading-[1.7] text-zinc-200">
                  {renderInlineMarkdown(numMatch[2], lineKey)}
                </span>
              </div>
            );
          }

          return (
            <p key={lineKey} className="leading-[1.7] text-zinc-200">
              {renderInlineMarkdown(line, lineKey)}
            </p>
          );
        })}
      </div>
    );
  };

  const renderFormattedMessageText = (text: string, msgIndex: number) => {
    const parts = text.split(/(```[\s\S]*?```)/g);

    return parts.map((part, pIdx) => {
      if (part.startsWith('```') && part.endsWith('```')) {
        const inner = part.slice(3, -3);
        const firstNewline = inner.indexOf('\n');
        let lang = 'código';
        let codeContent = inner.trim();

        if (firstNewline !== -1) {
          const headerLang = inner.slice(0, firstNewline).trim();
          const body = inner.slice(firstNewline + 1).replace(/\n$/, '');
          if (headerLang && !headerLang.includes(' ')) {
            lang = headerLang;
            codeContent = body;
          }
        }

        const idxKey = `${msgIndex}-${pIdx}`;
        const isCopied = copiedCodeIndex === idxKey;

        return (
          <div
            key={pIdx}
            className="my-3.5 rounded-xl overflow-hidden border border-zinc-800 bg-[#0d0e11] font-mono text-[13px]"
          >
            <div className="flex items-center justify-between px-4 py-2 bg-[#17181d] border-b border-zinc-800/80 text-zinc-400">
              <span className="flex items-center gap-1.5 text-xs text-zinc-300">
                <Code2 className="w-3.5 h-3.5 text-zinc-400" />
                {lang}
              </span>
              <button
                type="button"
                onClick={() => copyCodeToClipboard(codeContent, idxKey)}
                className="flex items-center gap-1.5 text-xs text-zinc-300 hover:text-white px-2 py-1 rounded-md hover:bg-zinc-800 transition-colors"
              >
                {isCopied ? <CheckCheck className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                {isCopied ? 'Copiado' : 'Copiar código'}
              </button>
            </div>
            <pre className="p-4 overflow-x-auto text-zinc-200 leading-relaxed">
              <code>{codeContent}</code>
            </pre>
          </div>
        );
      }

      if (!part) return null;
      return renderMarkdownBlock(part, `${msgIndex}-${pIdx}`);
    });
  };

  const startOfToday = new Date();
  startOfToday.setHours(0, 0, 0, 0);
  const todayMs = startOfToday.getTime();

  const filteredConversations = Object.values(state.conversations)
    .filter((c) => c.title.toLowerCase().includes(searchFilter.toLowerCase()))
    .sort((a, b) => b.updatedAt - a.updatedAt);

  const todayConversations = filteredConversations.filter((c) => c.updatedAt >= todayMs);
  const olderConversations = filteredConversations.filter((c) => c.updatedAt < todayMs);

  const renderConversationRow = (conv: Conversation) => {
    const isActive = conv.id === currentConv.id;
    const isEditing = editingConvId === conv.id;

    return (
      <div
        key={conv.id}
        onClick={() => {
          if (!isEditing) {
            if (isGenerating) stopGeneration();
            setState((prev) => ({ ...prev, currentConvId: conv.id }));
            if (deviceInfo.isMobile) setSidebarOpen(false);
          }
        }}
        className={`group flex items-center justify-between px-3 py-2 rounded-lg cursor-pointer text-[13px] transition-colors ${
          isActive
            ? 'bg-[#22242a] text-zinc-100 font-medium'
            : 'text-zinc-400 hover:bg-[#1d1f24] hover:text-zinc-200'
        }`}
      >
        {isEditing ? (
          <div className="flex items-center gap-1.5 flex-1 mr-1" onClick={(e) => e.stopPropagation()}>
            <input
              type="text"
              value={editingTitle}
              onChange={(e) => setEditingTitle(e.target.value)}
              autoFocus
              className="w-full bg-[#131417] border border-zinc-600 rounded-md px-2 py-1 text-xs text-zinc-100 outline-none"
              onKeyDown={(e) => {
                if (e.key === 'Enter') saveRename(conv.id);
                if (e.key === 'Escape') setEditingConvId(null);
              }}
            />
            <button
              type="button"
              onClick={() => saveRename(conv.id)}
              className="p-1 bg-zinc-700 hover:bg-zinc-600 text-zinc-100 rounded-md"
              aria-label="Salvar título"
            >
              <Check className="w-3.5 h-3.5" />
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-2.5 min-w-0 flex-1">
            <MessageSquare className={`w-3.5 h-3.5 shrink-0 ${isActive ? 'text-zinc-200' : 'text-zinc-500'}`} />
            <span className="truncate">{conv.title}</span>
          </div>
        )}

        {!isEditing && (
          <div className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity shrink-0 ml-2">
            <button
              type="button"
              onClick={(e) => startRename(conv.id, conv.title, e)}
              className="p-1 text-zinc-400 hover:text-zinc-100 hover:bg-zinc-700/60 rounded transition-colors"
              title="Renomear"
            >
              <Edit2 className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={(e) => deleteConv(conv.id, e)}
              className="p-1 text-zinc-400 hover:text-red-400 hover:bg-red-950/40 rounded transition-colors"
              title="Excluir"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          </div>
        )}
      </div>
    );
  };

  const isEmptyChat = currentConv.messages.length === 0;

  return (
    <div className="flex h-[100dvh] min-h-[100dvh] w-screen bg-[#131417] text-zinc-100 overflow-hidden font-sans relative">
      {/* Responsive ChatGPT/Claude Sidebar Drawer */}
      <AnimatePresence initial={false}>
        {sidebarOpen && (
          <>
            {deviceInfo.isMobile && (
              <motion.div
                key="sidebar-overlay"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.16 }}
                onClick={() => setSidebarOpen(false)}
                className="fixed inset-0 z-40 bg-black/65 backdrop-blur-xs md:hidden"
              />
            )}
            <motion.aside
              key="sidebar-aside"
              initial={deviceInfo.isMobile ? { x: -300, opacity: 0 } : { width: 0, opacity: 0 }}
              animate={deviceInfo.isMobile ? { x: 0, opacity: 1 } : { width: 264, opacity: 1 }}
              exit={deviceInfo.isMobile ? { x: -300, opacity: 0 } : { width: 0, opacity: 0 }}
              transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
              className={
                deviceInfo.isMobile
                  ? "fixed inset-y-0 left-0 z-50 w-72 max-w-[85vw] flex flex-col bg-[#17181c] border-r border-zinc-800 shadow-2xl overflow-hidden"
                  : "flex flex-col bg-[#17181c] border-r border-zinc-800/80 shrink-0 z-20 overflow-hidden"
              }
            >
              <div className="p-3.5 flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={createNewChat}
                  className="flex-1 flex items-center justify-between px-3 py-2 text-[13px] font-medium bg-[#202228] hover:bg-[#272930] active:bg-[#2e3038] text-zinc-100 border border-zinc-800 rounded-lg transition-colors whitespace-nowrap min-h-[40px]"
                >
                  <span className="flex items-center gap-2">
                    <Plus className="w-4 h-4 text-zinc-300" />
                    <span>Nova conversa</span>
                  </span>
                </button>
                {deviceInfo.isMobile && (
                  <button
                    type="button"
                    onClick={() => setSidebarOpen(false)}
                    className="p-2 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 active:bg-zinc-700 transition-colors shrink-0 min-h-[40px] min-w-[40px] flex items-center justify-center"
                    title="Fechar menu"
                    aria-label="Fechar menu"
                  >
                    <X className="w-4 h-4" />
                  </button>
                )}
              </div>

            <div className="px-3.5 pb-2.5">
              <div className="relative">
                <Search className="absolute left-2.5 top-2.5 w-3.5 h-3.5 text-zinc-500" />
                <input
                  type="text"
                  placeholder="Buscar conversas..."
                  value={searchFilter}
                  onChange={(e) => setSearchFilter(e.target.value)}
                  className="w-full bg-[#121316] border border-zinc-800/80 rounded-lg pl-8 pr-3 py-1.5 text-xs text-zinc-200 placeholder-zinc-500 outline-none focus:border-zinc-600 transition-colors"
                />
              </div>
            </div>

            <div className="flex-1 overflow-y-auto px-2.5 py-2 space-y-5">
              {filteredConversations.length === 0 ? (
                <div className="text-center py-8 text-xs text-zinc-500">
                  Nenhuma conversa encontrada.
                </div>
              ) : (
                <>
                  {todayConversations.length > 0 && (
                    <div className="space-y-0.5">
                      <div className="px-3 pb-1.5 text-[11px] font-medium text-zinc-500">
                        Hoje
                      </div>
                      {todayConversations.map(renderConversationRow)}
                    </div>
                  )}
                  {olderConversations.length > 0 && (
                    <div className="space-y-0.5">
                      <div className="px-3 pb-1.5 text-[11px] font-medium text-zinc-500">
                        Anteriores
                      </div>
                      {olderConversations.map(renderConversationRow)}
                    </div>
                  )}
                </>
              )}
            </div>

            <div className="p-3 border-t border-zinc-800/80 space-y-2.5">
              <button
                type="button"
                onClick={() => {
                  setApiKeysModalOpen(true);
                  if (deviceInfo.isMobile) setSidebarOpen(false);
                }}
                className="w-full flex items-center justify-between px-3 py-2 text-xs text-zinc-200 hover:text-white bg-[#1e2026] hover:bg-[#252830] active:bg-[#2c303a] rounded-lg border border-zinc-800 transition-colors whitespace-nowrap min-h-[38px]"
              >
                <span className="flex items-center gap-2">
                  <KeyRound className="w-3.5 h-3.5 text-zinc-400" />
                  <span>Chaves API</span>
                </span>
                <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
                  {apiKeys.length}/{maxApiKeys}
                </span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setMemoryModalOpen(true);
                  if (deviceInfo.isMobile) setSidebarOpen(false);
                }}
                className="w-full flex items-center justify-between px-3 py-2 text-xs text-zinc-200 hover:text-white bg-[#1e2026] hover:bg-[#252830] active:bg-[#2c303a] rounded-lg border border-zinc-800 transition-colors whitespace-nowrap min-h-[38px]"
              >
                <span className="flex items-center gap-2">
                  <Database className="w-3.5 h-3.5 text-zinc-400" />
                  <span>Memória persistente</span>
                </span>
                <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
                  {state.memories.length}
                </span>
              </button>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={exportModelJSON}
                  className="flex-1 flex items-center justify-center gap-1.5 px-2.5 py-1.5 text-xs text-zinc-300 hover:text-white bg-[#1e2026] hover:bg-[#252830] rounded-lg border border-zinc-800 transition-colors whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Exportar</span>
                </button>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="flex-1 flex items-center justify-center gap-1.5 px-2.5 py-1.5 text-xs text-zinc-300 hover:text-white bg-[#1e2026] hover:bg-[#252830] rounded-lg border border-zinc-800 transition-colors whitespace-nowrap"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>Importar</span>
                </button>
                <input
                  type="file"
                  ref={fileInputRef}
                  onChange={handleImportJSON}
                  accept=".json"
                  className="hidden"
                />
              </div>
              <div className="flex items-center justify-between px-1 text-[11px] text-zinc-500 tabular-nums">
                <span className="truncate">Nasser 1.0 · Servidor Google</span>
                <span className="font-mono shrink-0">100B · 128K</span>
              </div>
              {deviceInfo.isMobile && (
                <div className="flex items-center gap-1.5 px-2 py-1.5 rounded-lg bg-[#121316] border border-zinc-800/80 text-[11px] text-zinc-400">
                  <Smartphone className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                  <span className="truncate">
                    {deviceInfo.os === 'android' ? 'Android' : deviceInfo.os === 'ios' ? 'iOS' : 'Celular'} · Touch otimizado
                  </span>
                </div>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>

      {/* Main Conversational Workspace */}
      <main className="flex-1 flex flex-col min-w-0 bg-[#131417] h-full">
        {/* Top Bar — Clean Responsive Header */}
        <header className="flex items-center justify-between gap-2 sm:gap-4 px-3 sm:px-5 py-2.5 sm:py-3 border-b border-zinc-800/70 shrink-0">
          <div className="flex items-center gap-2 sm:gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              className="p-2 min-w-[38px] min-h-[38px] flex items-center justify-center rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-[#1e2026] active:bg-[#252830] transition-colors shrink-0"
              title="Alternar barra lateral"
              aria-label="Menu"
            >
              <PanelLeft className="w-4 h-4" />
            </button>

            {/* Interactive Model Switcher */}
            <div className="relative" ref={modelMenuRef}>
              <button
                type="button"
                onClick={() => setModelMenuOpen((prev) => !prev)}
                className="flex items-center gap-2 px-3 py-1.5 rounded-lg hover:bg-[#1e2026] text-left transition-colors whitespace-nowrap"
              >
                <span className="text-[15px] font-semibold tracking-tight text-zinc-100">
                  Nasser 1.0
                </span>
                <span className="text-xs text-zinc-400 font-mono tabular-nums">
                  100B {mode === 'deep' ? '· Raciocínio' : ''}
                </span>
                <ChevronDown className="w-3.5 h-3.5 text-zinc-400" />
              </button>

              {modelMenuOpen && (
                <div className="absolute left-0 mt-1.5 w-80 rounded-xl bg-[#1b1d22] border border-zinc-800 shadow-2xl p-2 z-30">
                  <div className="px-2.5 py-1.5 text-[11px] text-zinc-400 border-b border-zinc-800/80 mb-1.5 tabular-nums">
                    100.799.127.552 parâmetros · 98L / 64H · Memória
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setMode('standard');
                      setModelMenuOpen(false);
                    }}
                    className={`w-full text-left px-3 py-2 rounded-lg transition-colors flex items-start justify-between gap-2 ${
                      mode === 'standard' ? 'bg-[#252830] text-zinc-100' : 'text-zinc-300 hover:bg-[#22242a]'
                    }`}
                  >
                    <div>
                      <div className="text-xs font-semibold">Nasser 1.0 Padrão</div>
                      <div className="text-[11px] text-zinc-400 mt-0.5">
                        Respostas ágeis com contexto de 128K e memória
                      </div>
                    </div>
                    {mode === 'standard' && <Check className="w-3.5 h-3.5 text-zinc-100 mt-0.5 shrink-0" />}
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setMode('deep');
                      setModelMenuOpen(false);
                    }}
                    className={`w-full text-left px-3 py-2 rounded-lg transition-colors flex items-start justify-between gap-2 mt-1 ${
                      mode === 'deep' ? 'bg-[#252830] text-zinc-100' : 'text-zinc-300 hover:bg-[#22242a]'
                    }`}
                  >
                    <div>
                      <div className="text-xs font-semibold">Nasser 1.0 Raciocínio</div>
                      <div className="text-[11px] text-zinc-400 mt-0.5">
                        Análise hiper-avançada de 98 camadas com verificação extra
                      </div>
                    </div>
                    {mode === 'deep' && <Check className="w-3.5 h-3.5 text-zinc-100 mt-0.5 shrink-0" />}
                  </button>
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-1.5 sm:gap-3 shrink-0">
            {statusNotice && (
              <span className="hidden md:inline text-xs text-emerald-400 whitespace-nowrap">
                {statusNotice}
              </span>
            )}
            <button
              type="button"
              onClick={() => {
                setApiKeysModalOpen(true);
                if (deviceInfo.isMobile) setSidebarOpen(false);
              }}
              className="flex items-center gap-1 px-2 py-1.5 sm:px-3 text-xs font-medium text-zinc-300 hover:text-zinc-100 bg-[#1b1d22] hover:bg-[#23252c] active:bg-[#292c35] rounded-lg border border-zinc-800 transition-colors whitespace-nowrap shrink-0 tabular-nums min-h-[36px]"
              title="Gerenciar chaves de API (máx. 2)"
            >
              <KeyRound className="w-3.5 h-3.5 text-zinc-400" />
              <span className="hidden sm:inline">API</span>
              <span className="font-mono text-[11px] text-zinc-300">({apiKeys.length}/{maxApiKeys})</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setMemoryModalOpen(true);
                if (deviceInfo.isMobile) setSidebarOpen(false);
              }}
              className="flex items-center gap-1 px-2 py-1.5 sm:px-3 text-xs font-medium text-zinc-300 hover:text-zinc-100 bg-[#1b1d22] hover:bg-[#23252c] active:bg-[#292c35] rounded-lg border border-zinc-800 transition-colors whitespace-nowrap shrink-0 tabular-nums min-h-[36px]"
              title="Gerenciar memória persistente"
            >
              <Database className="w-3.5 h-3.5 text-zinc-400" />
              <span className="hidden sm:inline">Memória</span>
              <span className="font-mono text-[11px] text-zinc-300">({state.memories.length})</span>
            </button>
            <button
              type="button"
              onClick={clearCurrentChat}
              disabled={isEmptyChat}
              className="flex items-center gap-1.5 px-2 py-1.5 sm:px-3 text-xs font-medium text-zinc-300 hover:text-zinc-100 bg-[#1b1d22] hover:bg-[#23252c] active:bg-[#292c35] disabled:opacity-40 rounded-lg border border-zinc-800 transition-colors whitespace-nowrap shrink-0 min-h-[36px]"
              title="Limpar chat atual"
              aria-label="Limpar chat"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Limpar</span>
            </button>
          </div>
        </header>

        {/* Scrollable Thread or Centered ChatGPT/Claude Greeting */}
        <div ref={chatScrollRef} className="flex-1 overflow-y-auto px-4 sm:px-6">
          {isEmptyChat ? (
            <div className="min-h-full max-w-3xl mx-auto flex flex-col justify-center py-10">
              <div className="text-center mb-8">
                <div className="w-11 h-11 rounded-2xl bg-[#1e2026] border border-zinc-800 flex items-center justify-center text-base font-semibold text-zinc-100 mx-auto mb-5">
                  N
                </div>
                <h2 className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-100 text-balance">
                  Como posso ajudar hoje?
                </h2>
                <p className="text-xs text-zinc-400 mt-2.5 tabular-nums">
                  Nasser 1.0 · 100B parâmetros · 128K tokens de contexto · Memória ativa · Servidor Google
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {STARTER_PROMPTS.map((item) => {
                  const Icon = item.icon;
                  return (
                    <button
                      key={item.title}
                      type="button"
                      disabled={isGenerating}
                      onClick={() => handleSendMessage(item.prompt)}
                      className="text-left p-4 rounded-xl bg-[#181a1f] hover:bg-[#1f2128] border border-zinc-800/80 hover:border-zinc-700 transition-colors group"
                    >
                      <div className="flex items-center gap-2 text-[13px] font-medium text-zinc-200 group-hover:text-white">
                        <Icon className="w-3.5 h-3.5 text-zinc-400 group-hover:text-zinc-200 transition-colors shrink-0" />
                        <span>{item.title}</span>
                      </div>
                      <p className="text-xs text-zinc-400 mt-1.5 leading-relaxed">
                        {item.description}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="max-w-3xl mx-auto py-8 space-y-7">
              {currentConv.messages.map((msg, idx) => {
                const isUser = msg.sender === 'user';
                const isStreamingThis = isGenerating && idx === currentConv.messages.length - 1 && !isUser;
                const isMsgCopied = copiedMessageId === msg.id;

                if (isUser) {
                  return (
                    <motion.div
                      key={msg.id}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.16 }}
                      className="flex justify-end"
                    >
                      <div className="max-w-[82%] bg-[#22242b] text-zinc-100 rounded-2xl px-4 py-3 text-[15px] leading-relaxed border border-zinc-800/60">
                        <p className="whitespace-pre-wrap break-words">{msg.text}</p>
                      </div>
                    </motion.div>
                  );
                }

                return (
                  <motion.div
                    key={msg.id}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.16 }}
                    className="flex items-start gap-4"
                  >
                    <div
                      className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 text-xs font-semibold mt-0.5 ${
                        msg.isNonsense
                          ? 'bg-amber-500/15 text-amber-400 border border-amber-500/30'
                          : 'bg-[#1e2026] text-zinc-200 border border-zinc-800'
                      }`}
                    >
                      {msg.isNonsense ? <ShieldAlert className="w-3.5 h-3.5" /> : 'N'}
                    </div>

                    <div className="flex-1 min-w-0">
                      {msg.memoryNote && (
                        <button
                          type="button"
                          onClick={() => setMemoryModalOpen(true)}
                          className="mb-1.5 inline-flex items-center gap-1.5 text-xs text-zinc-400 hover:text-zinc-200 transition-colors"
                        >
                          <BookmarkCheck className="w-3.5 h-3.5 text-emerald-400" />
                          <span>{msg.memoryNote}</span>
                        </button>
                      )}

                      {msg.thinking && (
                        <div className="mb-2">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedThinking((prev) => ({
                                ...prev,
                                [msg.id]: !prev[msg.id]
                              }))
                            }
                            className="inline-flex items-center gap-1.5 text-xs text-zinc-400 hover:text-zinc-200 transition-colors py-1"
                          >
                            <BrainCircuit className="w-3.5 h-3.5 text-zinc-400" />
                            <span>
                              {isStreamingThis && !msg.text
                                ? 'Pensando no servidor do Google...'
                                : `Raciocínio do modelo${msg.meta?.thinkingMs ? ` · ${msg.meta.thinkingMs} ms` : ''}`}
                            </span>
                            {expandedThinking[msg.id] ? (
                              <ChevronDown className="w-3.5 h-3.5" />
                            ) : (
                              <ChevronRight className="w-3.5 h-3.5" />
                            )}
                          </button>

                          {expandedThinking[msg.id] && (
                            <div className="mt-1.5 mb-3 p-3 rounded-xl bg-[#181a1f] border border-zinc-800/80 text-xs text-zinc-400 font-mono whitespace-pre-wrap leading-relaxed">
                              {msg.thinking}
                            </div>
                          )}
                        </div>
                      )}

                      <div
                        className={
                          msg.isNonsense
                            ? 'p-4 rounded-xl bg-amber-950/25 border border-amber-500/30 text-amber-100 text-[15px]'
                            : 'text-[15px] text-zinc-200'
                        }
                      >
                        {msg.text ? (
                          renderFormattedMessageText(msg.text, idx)
                        ) : isStreamingThis ? (
                          <div className="text-sm text-zinc-400 py-1">
                            Processando nos servidores do Google (Nasser 1.0 · 100B)...
                          </div>
                        ) : null}
                      </div>

                      {msg.text && !isStreamingThis && (
                        <div className="flex flex-wrap items-center justify-between gap-3 mt-2.5 pt-1 text-xs text-zinc-500">
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              onClick={() => copyFullMessage(msg.text, msg.id)}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-[#1e2026] transition-colors"
                              title="Copiar resposta"
                            >
                              {isMsgCopied ? (
                                <CheckCheck className="w-3.5 h-3.5 text-emerald-400" />
                              ) : (
                                <Copy className="w-3.5 h-3.5" />
                              )}
                              <span>{isMsgCopied ? 'Copiado' : 'Copiar'}</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => handleRegenerateMessage(idx)}
                              disabled={isGenerating}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-[#1e2026] disabled:opacity-40 transition-colors"
                              title="Regenerar resposta"
                            >
                              <RotateCcw className="w-3.5 h-3.5" />
                              <span>Regenerar</span>
                            </button>
                          </div>

                          <div className="flex items-center gap-2 tabular-nums">
                            <span>{msg.timestamp}</span>
                            {msg.meta && (msg.meta.contextTokensTotal ?? msg.meta.tokensCount) !== undefined && (
                              <>
                                <span aria-hidden="true">·</span>
                                <span className="font-mono">
                                  {(msg.meta.contextTokensTotal ?? msg.meta.tokensCount ?? 0).toLocaleString('pt-BR')} / 131.072 tokens
                                </span>
                              </>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  </motion.div>
                );
              })}
            </div>
          )}
        </div>

        {/* Unified ChatGPT/Claude Composer with Mobile Ergonomics */}
        <div className="px-3 sm:px-6 pt-2 pb-[max(0.75rem,env(safe-area-inset-bottom))] bg-[#131417] shrink-0">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSendMessage();
            }}
            className="max-w-3xl mx-auto rounded-2xl bg-[#1b1d23] border border-zinc-800 focus-within:border-zinc-600 transition-colors p-2.5 sm:p-3"
          >
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                e.target.style.height = 'auto';
                e.target.style.height = Math.min(e.target.scrollHeight, deviceInfo.isMobile ? 120 : 160) + 'px';
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSendMessage();
                }
              }}
              placeholder={
                deviceInfo.isMobile
                  ? "Envie uma mensagem..."
                  : "Envie uma mensagem para o Nasser 1.0..."
              }
              className="w-full resize-none bg-transparent px-2 py-1.5 text-base sm:text-[15px] text-zinc-100 placeholder-zinc-500 outline-none leading-relaxed"
            />

            <div className="flex items-center justify-between gap-3 pt-2 mt-1 border-t border-zinc-800/60">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setMode((prev) => (prev === 'standard' ? 'deep' : 'standard'))}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap min-h-[36px] ${
                    mode === 'deep'
                      ? 'bg-zinc-200 text-zinc-950 font-semibold'
                      : 'text-zinc-400 hover:text-zinc-200 hover:bg-[#252830]'
                  }`}
                >
                  <BrainCircuit className="w-3.5 h-3.5" />
                  <span>Raciocínio</span>
                </button>
                <span className="hidden sm:inline text-xs text-zinc-500 tabular-nums">
                  Nasser 1.0 · 100B
                </span>
              </div>

              {isGenerating ? (
                <button
                  type="button"
                  onClick={stopGeneration}
                  className="inline-flex items-center justify-center w-10 h-10 min-w-[40px] min-h-[40px] rounded-xl bg-zinc-200 hover:bg-white active:bg-zinc-300 text-zinc-950 transition-colors shrink-0"
                  title="Parar geração"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!input.trim()}
                  className="inline-flex items-center justify-center w-10 h-10 min-w-[40px] min-h-[40px] rounded-xl bg-zinc-100 hover:bg-white active:bg-zinc-200 disabled:opacity-30 disabled:hover:bg-zinc-100 text-zinc-950 transition-colors shrink-0"
                  title="Enviar mensagem"
                >
                  <ArrowUp className="w-4 h-4" />
                </button>
              )}
            </div>
          </form>

          <p className="text-center mt-2 text-[10px] sm:text-[11px] text-zinc-500 px-2 leading-tight">
            Nasser 1.0 (100B) nos servidores do Google · Memória Persistente
            {deviceInfo.isMobile && (
              <span className="hidden xs:inline">
                {' · '}{deviceInfo.os === 'android' ? 'Android' : deviceInfo.os === 'ios' ? 'iOS' : 'Celular'}
              </span>
            )}
          </p>
        </div>
      </main>

      {/* ChatGPT-style Memory Management Modal */}
      <AnimatePresence>
        {memoryModalOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.15 }}
            onClick={() => setMemoryModalOpen(false)}
            className="fixed inset-0 z-50 bg-black/65 backdrop-blur-xs flex items-center justify-center p-3 sm:p-4"
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.97, y: 8 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.97, y: 8 }}
              transition={{ duration: 0.16 }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-lg rounded-2xl bg-[#181a1f] border border-zinc-800 shadow-2xl overflow-hidden flex flex-col max-h-[88dvh]"
            >
              <div className="flex items-center justify-between px-5 py-4 border-b border-zinc-800">
                <div className="flex items-center gap-2.5">
                  <Database className="w-4 h-4 text-zinc-300" />
                  <div>
                    <h3 className="text-sm font-semibold text-zinc-100">Memória do Nasser 1.0</h3>
                    <p className="text-xs text-zinc-400">
                      Fatos lembrados automaticamente entre todas as suas conversas.
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setMemoryModalOpen(false)}
                  className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors"
                  aria-label="Fechar memória"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="p-5 overflow-y-auto space-y-3 flex-1">
                {state.memories.length === 0 ? (
                  <div className="py-8 text-center text-xs text-zinc-400 leading-relaxed">
                    Nenhuma memória salva ainda.
                    <br />
                    Diga algo como &quot;meu nome é...&quot;, &quot;eu prefiro Python&quot; ou &quot;lembra que...&quot; no chat.
                  </div>
                ) : (
                  state.memories.map((mem) => (
                    <div
                      key={mem.id}
                      className="flex items-start justify-between gap-3 p-3 rounded-xl bg-[#131417] border border-zinc-800/80"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="text-[11px] font-medium text-zinc-400 mb-0.5">
                          {MEMORY_CATEGORY_LABELS[mem.category] || 'Fato salvo'}
                        </div>
                        <p className="text-[13px] text-zinc-200 leading-relaxed break-words">
                          {mem.content}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          setState((prev) => ({
                            ...prev,
                            memories: prev.memories.filter((item) => item.id !== mem.id)
                          }));
                        }}
                        className="p-1.5 rounded-lg text-zinc-500 hover:text-red-400 hover:bg-red-950/30 transition-colors shrink-0"
                        title="Remover memória"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const cleanMem = newMemoryText.trim();
                  if (!cleanMem) return;
                  const entry: MemoryEntry = {
                    id: makeId('mem'),
                    content: cleanMem.slice(0, 240),
                    category: 'fact',
                    createdAt: Date.now()
                  };
                  setState((prev) => ({
                    ...prev,
                    memories: mergeMemories(prev.memories, { added: [entry], removedIds: [] })
                  }));
                  setNewMemoryText('');
                }}
                className="px-5 py-3.5 border-t border-zinc-800 bg-[#15171b] flex flex-col gap-3"
              >
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={newMemoryText}
                    onChange={(e) => setNewMemoryText(e.target.value)}
                    placeholder="Adicionar memória manualmente..."
                    className="flex-1 bg-[#121316] border border-zinc-800 rounded-lg px-3 py-2 text-base sm:text-xs text-zinc-100 placeholder-zinc-500 outline-none focus:border-zinc-600 min-h-[40px]"
                  />
                  <button
                    type="submit"
                    disabled={!newMemoryText.trim()}
                    className="px-3.5 py-2 rounded-lg text-xs font-medium bg-zinc-200 hover:bg-white active:bg-zinc-300 disabled:opacity-40 text-zinc-950 transition-colors whitespace-nowrap shrink-0 min-h-[40px]"
                  >
                    Salvar
                  </button>
                </div>

                {state.memories.length > 0 && (
                  <div className="flex items-center justify-between pt-1">
                    <span className="text-[11px] text-zinc-500 tabular-nums">
                      {state.memories.length} memória{state.memories.length === 1 ? '' : 's'} salva{state.memories.length === 1 ? '' : 's'}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setState((prev) => ({ ...prev, memories: [] }));
                        showNotice('Memória limpa.');
                      }}
                      className="text-xs text-red-400 hover:text-red-300 transition-colors whitespace-nowrap"
                    >
                      Limpar tudo
                    </button>
                  </div>
                )}
              </form>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* API Keys Generator & Bearer Header Modal */}
      <AnimatePresence>
        {apiKeysModalOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.15 }}
            onClick={() => setApiKeysModalOpen(false)}
            className="fixed inset-0 z-50 bg-black/65 backdrop-blur-xs flex items-center justify-center p-3 sm:p-4"
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.97, y: 8 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.97, y: 8 }}
              transition={{ duration: 0.16 }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-xl rounded-2xl bg-[#181a1f] border border-zinc-800 shadow-2xl overflow-hidden flex flex-col max-h-[88dvh]"
            >
              <div className="flex items-center justify-between px-5 py-4 border-b border-zinc-800">
                <div className="flex items-center gap-2.5">
                  <KeyRound className="w-4 h-4 text-zinc-300" />
                  <div>
                    <h3 className="text-sm font-semibold text-zinc-100">Chaves de API · Nasser 1.0</h3>
                    <p className="text-xs text-zinc-400">
                      Gere até {maxApiKeys} chaves no padrão <span className="font-mono text-zinc-300">nsr-api-...</span> com autenticação Bearer.
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setApiKeysModalOpen(false)}
                  className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors"
                  aria-label="Fechar chaves de API"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="p-5 overflow-y-auto space-y-5 flex-1">
                {/* Permanent Stateless Endpoint & Active Quota Row */}
                {(() => {
                  const currentOrigin = typeof window !== 'undefined' ? window.location.origin : '';
                  const permanentOrigin = currentOrigin.includes('://ais-dev-')
                    ? currentOrigin.replace('://ais-dev-', '://ais-pre-')
                    : currentOrigin;
                  const permanentEndpointUrl = permanentOrigin ? `${permanentOrigin}/api/nasser` : '/api/nasser';
                  const isDevPreviewOrigin = currentOrigin.includes('://ais-dev-');

                  return (
                    <div className="space-y-2 pb-3 border-b border-zinc-800/80 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0 flex-1">
                          <span className="text-zinc-400 shrink-0">Endpoint permanente:</span>
                          <code className="font-mono text-zinc-200 truncate select-all">
                            {permanentEndpointUrl}
                          </code>
                          <button
                            type="button"
                            onClick={() => copyApiField(permanentEndpointUrl, 'endpoint')}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors whitespace-nowrap shrink-0"
                          >
                            {copiedApiField === 'endpoint' ? (
                              <CheckCheck className="w-3.5 h-3.5 text-emerald-400" />
                            ) : (
                              <Copy className="w-3.5 h-3.5" />
                            )}
                            <span>{copiedApiField === 'endpoint' ? 'Copiado' : 'Copiar URL'}</span>
                          </button>
                        </div>
                        <div className="font-mono text-zinc-300 tabular-nums shrink-0">
                          {apiKeys.length} / {maxApiKeys} chaves ativas
                        </div>
                      </div>
                      <p className="text-[11px] text-zinc-400 leading-relaxed">
                        Autenticação via cabeçalho <span className="font-mono text-zinc-300">Authorization: Bearer</span> (sem cookies).
                        {isDevPreviewOrigin
                          ? ' A URL ais-dev exige login do preview no navegador; publique/compartilhe o app como público para chamar esta URL permanente (ais-pre) de qualquer cliente.'
                          : ''}
                      </p>
                    </div>
                  );
                })()}

                {/* Create API Key Form */}
                <form onSubmit={handleCreateApiKey} className="space-y-2">
                  <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
                    <input
                      type="text"
                      value={newKeyName}
                      onChange={(e) => setNewKeyName(e.target.value)}
                      maxLength={40}
                      disabled={apiKeys.length >= maxApiKeys || isCreatingKey}
                      placeholder={
                        apiKeys.length >= maxApiKeys
                          ? 'Limite de 2 chaves atingido'
                          : 'Nome da chave (ex.: App principal)'
                      }
                      className="flex-1 bg-[#121316] border border-zinc-800 rounded-lg px-3 py-2 text-base sm:text-xs text-zinc-100 placeholder-zinc-500 outline-none focus:border-zinc-600 disabled:opacity-50 min-h-[40px]"
                    />
                    <button
                      type="submit"
                      disabled={apiKeys.length >= maxApiKeys || isCreatingKey}
                      className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-zinc-100 hover:bg-white active:bg-zinc-200 disabled:opacity-40 disabled:hover:bg-zinc-100 text-zinc-950 transition-colors whitespace-nowrap shrink-0 min-h-[40px]"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>{isCreatingKey ? 'Gerando...' : 'Gerar chave API'}</span>
                    </button>
                  </div>

                  {apiKeys.length >= maxApiKeys && (
                    <p className="text-[11px] text-amber-400">
                      Limite máximo de {maxApiKeys} chaves atingido para evitar excesso de uso. Revogue uma chave abaixo para criar outra.
                    </p>
                  )}

                  {apiKeyError && <p className="text-[11px] text-red-400">{apiKeyError}</p>}
                </form>

                {/* One-time Newly Generated Key + Bearer Header Copy */}
                {createdKeyOnce && (
                  <div className="p-4 rounded-xl bg-[#131417] border border-emerald-500/35 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <div className="text-xs font-semibold text-emerald-400">
                          Chave gerada: {createdKeyOnce.name}
                        </div>
                        <p className="text-[11px] text-zinc-400 mt-0.5">
                          Copie agora. Por segurança, o segredo completo não é salvo no navegador nem exibido novamente.
                        </p>
                      </div>
                    </div>

                    {/* Raw Key */}
                    <div className="space-y-1">
                      <div className="text-[11px] text-zinc-400">Chave de API (padrão nsr-api-)</div>
                      <div className="flex items-center justify-between gap-2 bg-[#0d0e11] border border-zinc-800 rounded-lg px-3 py-2">
                        <code className="font-mono text-xs text-zinc-100 truncate select-all">
                          {createdKeyOnce.secretKey}
                        </code>
                        <button
                          type="button"
                          onClick={() => copyApiField(createdKeyOnce.secretKey, 'secret')}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#1e2026] hover:bg-[#272930] text-xs text-zinc-200 transition-colors whitespace-nowrap shrink-0"
                        >
                          {copiedApiField === 'secret' ? (
                            <CheckCheck className="w-3.5 h-3.5 text-emerald-400" />
                          ) : (
                            <Copy className="w-3.5 h-3.5" />
                          )}
                          <span>{copiedApiField === 'secret' ? 'Copiada' : 'Copiar chave'}</span>
                        </button>
                      </div>
                    </div>

                    {/* Bearer Header */}
                    <div className="space-y-1">
                      <div className="text-[11px] text-zinc-400">Cabeçalho Authorization Bearer</div>
                      <div className="flex items-center justify-between gap-2 bg-[#0d0e11] border border-zinc-800 rounded-lg px-3 py-2">
                        <code className="font-mono text-xs text-sky-300 truncate select-all">
                          {createdKeyOnce.bearerHeader}
                        </code>
                        <button
                          type="button"
                          onClick={() => copyApiField(createdKeyOnce.bearerHeader, 'bearer')}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#1e2026] hover:bg-[#272930] text-xs text-zinc-200 transition-colors whitespace-nowrap shrink-0"
                        >
                          {copiedApiField === 'bearer' ? (
                            <CheckCheck className="w-3.5 h-3.5 text-emerald-400" />
                          ) : (
                            <Copy className="w-3.5 h-3.5" />
                          )}
                          <span>{copiedApiField === 'bearer' ? 'Copiado' : 'Copiar Bearer'}</span>
                        </button>
                      </div>
                    </div>

                    {/* curl & Live Server Test */}
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <button
                        type="button"
                        onClick={() => {
                          const currentOrigin = typeof window !== 'undefined' ? window.location.origin : '';
                          const permanentOrigin = currentOrigin.includes('://ais-dev-')
                            ? currentOrigin.replace('://ais-dev-', '://ais-pre-')
                            : currentOrigin;
                          const endpoint = permanentOrigin ? `${permanentOrigin}/api/nasser` : '/api/nasser';
                          const curlCmd = `curl -X POST "${endpoint}" \\\n  -H "Content-Type: application/json" \\\n  -H "${createdKeyOnce.bearerHeader}" \\\n  -d '{"message":"Olá Nasser 1.0","mode":"standard"}'`;
                          copyApiField(curlCmd, 'curl');
                        }}
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#1b1d22] hover:bg-[#23252c] border border-zinc-800 text-xs text-zinc-300 hover:text-white transition-colors whitespace-nowrap shrink-0"
                      >
                        {copiedApiField === 'curl' ? (
                          <CheckCheck className="w-3.5 h-3.5 text-emerald-400" />
                        ) : (
                          <Terminal className="w-3.5 h-3.5" />
                        )}
                        <span>{copiedApiField === 'curl' ? 'cURL copiado' : 'Copiar cURL'}</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleTestBearerKey}
                        disabled={isTestingKey}
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#1b1d22] hover:bg-[#23252c] border border-zinc-800 text-xs text-zinc-200 hover:text-white disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
                      >
                        <Play className="w-3.5 h-3.5 text-emerald-400" />
                        <span>{isTestingKey ? 'Testando...' : 'Testar Bearer no servidor'}</span>
                      </button>
                    </div>

                    {keyTestResult && (
                      <div
                        className={`text-xs pt-1 ${
                          keyTestResult.ok ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        {keyTestResult.message}
                      </div>
                    )}
                  </div>
                )}

                {/* Existing Keys Table/List */}
                <div className="space-y-2">
                  <div className="text-xs font-medium text-zinc-400">Chaves registradas</div>

                  {apiKeysLoading ? (
                    <div className="py-6 text-center text-xs text-zinc-500">
                      Carregando chaves do servidor...
                    </div>
                  ) : apiKeys.length === 0 ? (
                    <div className="py-8 text-center text-xs text-zinc-400 border border-zinc-800/80 rounded-xl bg-[#131417]">
                      Nenhuma chave ativa ainda.
                      <br />
                      Gere até {maxApiKeys} chaves <span className="font-mono text-zinc-300">nsr-api-...</span> acima.
                    </div>
                  ) : (
                    <div className="rounded-xl border border-zinc-800/80 bg-[#131417] divide-y divide-zinc-800/80">
                      {apiKeys.map((item) => (
                        <div
                          key={item.id}
                          className="flex items-center justify-between gap-3 px-3.5 py-3"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-2.5 min-w-0">
                              <span className="text-[13px] font-medium text-zinc-100 truncate">
                                {item.name}
                              </span>
                              <code className="font-mono text-xs text-zinc-400 tabular-nums shrink-0">
                                {item.maskedKey}
                              </code>
                            </div>
                            <div className="text-[11px] text-zinc-500 mt-0.5 tabular-nums">
                              Criada em {new Date(item.createdAt).toLocaleString('pt-BR')}
                              {' · '}
                              {item.lastUsedAt
                                ? `Último uso ${new Date(item.lastUsedAt).toLocaleString('pt-BR')}`
                                : 'Nunca usada'}
                            </div>
                          </div>

                          <button
                            type="button"
                            onClick={() => handleRevokeApiKey(item.id)}
                            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs text-zinc-400 hover:text-red-400 hover:bg-red-950/30 transition-colors whitespace-nowrap shrink-0"
                            title="Revogar chave"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                            <span>Revogar</span>
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
