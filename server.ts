import express from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import {
  NASSER_ARCHITECTURE,
  runNasserTransformer,
  type ChatHistoryTurn,
  type MemoryCategory,
  type MemoryEntry,
  type NasserMode
} from './src/engine/transformerEngine.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const VALID_MEMORY_CATEGORIES = new Set<MemoryCategory>(['identity', 'preference', 'project', 'fact']);
const MAX_API_KEYS = 2;
const KEY_PREFIX = 'nsr-api-';
const KEYS_STORE_PATH = path.resolve(__dirname, '.nasser-api-keys.json');

interface StoredApiKey {
  id: string;
  name: string;
  maskedKey: string;
  keyHash: string;
  createdAt: number;
  lastUsedAt: number | null;
}

interface PublicApiKey {
  id: string;
  name: string;
  maskedKey: string;
  createdAt: number;
  lastUsedAt: number | null;
}

function assertSafeStorePath(): string {
  const rootWithSep = __dirname.endsWith(path.sep) ? __dirname : __dirname + path.sep;
  if (!KEYS_STORE_PATH.startsWith(rootWithSep)) {
    throw new Error('Caminho inválido para armazenamento de chaves.');
  }
  return KEYS_STORE_PATH;
}

function readStoredKeys(): StoredApiKey[] {
  const storePath = assertSafeStorePath();
  try {
    if (!fs.existsSync(storePath)) return [];
    const raw = fs.readFileSync(storePath, 'utf8');
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item): item is StoredApiKey =>
          Boolean(item) &&
          typeof item === 'object' &&
          typeof item.id === 'string' &&
          typeof item.name === 'string' &&
          typeof item.maskedKey === 'string' &&
          typeof item.keyHash === 'string' &&
          /^[a-f0-9]{64}$/i.test(item.keyHash) &&
          typeof item.createdAt === 'number'
      )
      .slice(0, MAX_API_KEYS);
  } catch {
    return [];
  }
}

function writeStoredKeys(keys: StoredApiKey[]): void {
  const storePath = assertSafeStorePath();
  fs.writeFileSync(storePath, JSON.stringify(keys.slice(0, MAX_API_KEYS), null, 2), {
    encoding: 'utf8',
    mode: 0o600
  });
}

function toPublicApiKey(record: StoredApiKey): PublicApiKey {
  return {
    id: record.id,
    name: record.name,
    maskedKey: record.maskedKey,
    createdAt: record.createdAt,
    lastUsedAt: record.lastUsedAt
  };
}

function hashApiKey(rawKey: string): string {
  return crypto.createHash('sha256').update(rawKey, 'utf8').digest('hex');
}

function findMatchingStoredKey(keys: StoredApiKey[], rawToken: string): StoredApiKey | null {
  if (!rawToken.startsWith(KEY_PREFIX) || rawToken.length < KEY_PREFIX.length + 12) {
    return null;
  }
  const incomingDigest = crypto.createHash('sha256').update(rawToken, 'utf8').digest();
  let matched: StoredApiKey | null = null;
  for (const record of keys) {
    const storedDigest = Buffer.from(record.keyHash, 'hex');
    if (storedDigest.length === incomingDigest.length && crypto.timingSafeEqual(storedDigest, incomingDigest)) {
      matched = record;
    }
  }
  return matched;
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: '4mb' }));

  // Stateless, cookie-free CORS & cache rules for permanent /api/* endpoints
  app.use('/api', (req, res, next) => {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
    res.setHeader('Access-Control-Max-Age', '86400');
    res.setHeader('Cache-Control', 'no-store');
    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.get('/api/nasser/status', (_req, res) => {
    res.json({
      status: 'online',
      authMode: 'Bearer Token (cookie-free)',
      runtime: 'Google Cloud Server (Remote Inference)',
      architecture: NASSER_ARCHITECTURE
    });
  });

  app.get('/api/nasser', (_req, res) => {
    res.json({
      status: 'online',
      endpoint: '/api/nasser',
      method: 'POST',
      authHeader: 'Authorization: Bearer nsr-api-...',
      cookiesRequired: false,
      runtime: 'Google Cloud Server (Remote Inference)',
      architecture: NASSER_ARCHITECTURE
    });
  });

  app.get('/api/keys', (_req, res) => {
    const keys = readStoredKeys();
    res.json({
      keys: keys.map(toPublicApiKey),
      maxKeys: MAX_API_KEYS
    });
  });

  app.post('/api/keys', (req, res) => {
    try {
      const keys = readStoredKeys();
      if (keys.length >= MAX_API_KEYS) {
        res.status(409).json({
          error: `Limite máximo de ${MAX_API_KEYS} chaves de API atingido. Revogue uma chave existente para gerar outra.`
        });
        return;
      }

      const body = req.body as { name?: unknown };
      const rawName = typeof body?.name === 'string' ? body.name.trim().slice(0, 40) : '';
      const name = rawName || `Chave ${keys.length + 1}`;

      const tokenSuffix = crypto.randomBytes(18).toString('base64url');
      const rawKey = `${KEY_PREFIX}${tokenSuffix}`;
      const record: StoredApiKey = {
        id: `nsr_${crypto.randomBytes(8).toString('hex')}`,
        name,
        maskedKey: `${KEY_PREFIX}••••••••${rawKey.slice(-4)}`,
        keyHash: hashApiKey(rawKey),
        createdAt: Date.now(),
        lastUsedAt: null
      };

      const nextKeys = [...keys, record];
      writeStoredKeys(nextKeys);

      res.status(201).json({
        key: toPublicApiKey(record),
        secretKey: rawKey,
        bearerHeader: `Authorization: Bearer ${rawKey}`,
        maxKeys: MAX_API_KEYS
      });
    } catch (error) {
      console.error('Erro ao gerar chave de API:', error);
      res.status(500).json({ error: 'Não foi possível gerar a chave de API.' });
    }
  });

  app.delete('/api/keys/:id', (req, res) => {
    try {
      const targetId = typeof req.params?.id === 'string' ? req.params.id.trim() : '';
      if (!targetId) {
        res.status(400).json({ error: 'ID da chave inválido.' });
        return;
      }
      const keys = readStoredKeys();
      const nextKeys = keys.filter((k) => k.id !== targetId);
      if (nextKeys.length === keys.length) {
        res.status(404).json({ error: 'Chave de API não encontrada.' });
        return;
      }
      writeStoredKeys(nextKeys);
      res.json({
        ok: true,
        keys: nextKeys.map(toPublicApiKey),
        maxKeys: MAX_API_KEYS
      });
    } catch (error) {
      console.error('Erro ao revogar chave de API:', error);
      res.status(500).json({ error: 'Não foi possível revogar a chave de API.' });
    }
  });

  const handleNasserInference: express.RequestHandler = (req, res) => {
    try {
      const authHeader = typeof req.headers.authorization === 'string' ? req.headers.authorization.trim() : '';
      let apiKeyVerified = false;
      let authenticatedKeyName: string | undefined;

      if (authHeader.length > 0) {
        const bearerMatch = authHeader.match(/^Bearer\s+(.+)$/i);
        const token = bearerMatch?.[1]?.trim() || '';
        const storedKeys = readStoredKeys();
        const matchedKey = token ? findMatchingStoredKey(storedKeys, token) : null;

        if (!matchedKey) {
          res.status(401).json({
            error: 'Chave de API inválida ou revogada. Verifique o cabeçalho Authorization: Bearer nsr-api-...'
          });
          return;
        }

        apiKeyVerified = true;
        authenticatedKeyName = matchedKey.name;
        const updatedKeys = storedKeys.map((k) =>
          k.id === matchedKey.id ? { ...k, lastUsedAt: Date.now() } : k
        );
        writeStoredKeys(updatedKeys);
      }

      const body = req.body as {
        message?: unknown;
        history?: unknown;
        mode?: unknown;
        memories?: unknown;
      };
      const message = typeof body?.message === 'string' ? body.message : '';
      const mode: NasserMode = body?.mode === 'deep' ? 'deep' : 'standard';

      if (!message.trim()) {
        res.status(400).json({ error: 'Mensagem vazia.' });
        return;
      }

      const rawHistory = Array.isArray(body?.history) ? body.history : [];
      const history: ChatHistoryTurn[] = rawHistory
        .filter(
          (h): h is { sender: 'user' | 'ai'; text: string; isNonsense?: boolean } =>
            Boolean(h) &&
            typeof h === 'object' &&
            ((h as { sender?: unknown }).sender === 'user' || (h as { sender?: unknown }).sender === 'ai') &&
            typeof (h as { text?: unknown }).text === 'string'
        )
        .slice(-64)
        .map((h) => ({
          sender: h.sender,
          text: h.text,
          isNonsense: Boolean(h.isNonsense)
        }));

      const rawMemories = Array.isArray(body?.memories) ? body.memories : [];
      const memories: MemoryEntry[] = rawMemories
        .filter(
          (m): m is { id: string; content: string; category?: unknown; createdAt?: unknown } =>
            Boolean(m) &&
            typeof m === 'object' &&
            typeof (m as { id?: unknown }).id === 'string' &&
            typeof (m as { content?: unknown }).content === 'string' &&
            (m as { content: string }).content.trim().length > 0
        )
        .slice(-100)
        .map((m) => ({
          id: m.id,
          content: m.content.trim().slice(0, 240),
          category: VALID_MEMORY_CATEGORIES.has(m.category as MemoryCategory)
            ? (m.category as MemoryCategory)
            : 'fact',
          createdAt: typeof m.createdAt === 'number' ? m.createdAt : Date.now()
        }));

      const result = runNasserTransformer(message, history, mode, memories);

      res.json({
        ...result,
        apiKeyVerified,
        cookiesRequired: false,
        ...(authenticatedKeyName ? { authenticatedKeyName } : {}),
        architecture: NASSER_ARCHITECTURE,
        serverRuntime: 'Google Cloud Server (Remote Inference)'
      });
    } catch (error) {
      console.error('Erro no servidor Nasser 1.0:', error);
      res.status(500).json({ error: 'Falha ao processar inferência no servidor.' });
    }
  };

  app.post('/api/nasser', handleNasserInference);
  app.post('/api/v1/nasser', handleNasserInference);

  app.all(/^\/api(?:\/.*)?$/, (_req, res) => {
    res.status(404).json({ error: 'Endpoint de API não encontrado.' });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa'
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get(/.*/, (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Nasser 1.0 (100B Params) rodando no servidor em http://0.0.0.0:${PORT}`);
  });
}

startServer();
