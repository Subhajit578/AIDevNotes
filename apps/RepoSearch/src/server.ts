import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import fs from 'fs';
import path from 'path';
import { chunkDocs, convertDocs, embedChunks, getFiles, getOrCreateCollection, RepoConfig, RepoFile, storeChunks } from './fileUtils.js';
import { Document } from '@langchain/core/documents';
import { buildKeywordIndex, generateWhitelist } from './retriver.js';
import { graph } from './graph.js';

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(process.cwd(), 'public')));

async function loadOrGenerateConfig(dir: string): Promise<RepoConfig> {
  const configPath = `./${path.basename(dir)}.config.json`;
  if (fs.existsSync(configPath)) {
    return JSON.parse(fs.readFileSync(configPath, 'utf-8')) as RepoConfig;
  }
  console.log('[INFO] Generating file whitelist...');
  const allPaths = fs.readdirSync(dir, { recursive: true, encoding: 'utf-8' });
  const config = await generateWhitelist(allPaths);
  fs.writeFileSync(configPath, JSON.stringify(config, null, 2));
  console.log(`[INFO] Config saved to ${configPath}`);
  return config;
}

async function ensureIndexed(dir: string) {
  const collectionName = path.basename(dir);
  const indexPath = `./${collectionName}-index.json`;
  const collection = await getOrCreateCollection(collectionName);
  const count = await collection.count();

  if (count > 0 && fs.existsSync(indexPath)) {
    console.log(`[INFO] "${collectionName}" already indexed (${count} chunks), skipping.`);
    return { collectionName, indexPath };
  }

  if (count > 0 && !fs.existsSync(indexPath)) {
    console.log(`[INFO] ChromaDB has ${count} chunks, rebuilding keyword index from DB...`);
    const batchSize = 500;
    const allChunks: Document[] = [];
    for (let offset = 0; offset < count; offset += batchSize) {
      const result = await collection.get({ limit: batchSize, offset });
      result.documents.forEach((text, i) => {
        allChunks.push(new Document({
          pageContent: text ?? '',
          metadata: result.metadatas[i] ?? {}
        }));
      });
    }
    buildKeywordIndex(allChunks, indexPath);
    console.log(`[INFO] Keyword index saved to ${indexPath}`);
    return { collectionName, indexPath };
  }

  // Fresh ingestion
  console.log(`[INFO] Starting fresh ingestion for ${dir}...`);
  const config = await loadOrGenerateConfig(dir);
  const results: RepoFile[] = getFiles(dir, config);
  const docs = convertDocs(results);
  const chunks: Document[] = await chunkDocs(docs, 'js');
  const embeddings: number[][] = await embedChunks(chunks, 32);
  await storeChunks(chunks, embeddings, collectionName);
  buildKeywordIndex(chunks, indexPath);
  console.log(`[INFO] Keyword index saved to ${indexPath}`);
  return { collectionName, indexPath };
}

app.post('/search', async (req, res) => {
  const { dir, query } = req.body as { dir: string; query: string };

  if (!dir || !query) {
    return res.status(400).json({ error: 'dir and query are required' });
  }

  if (!fs.existsSync(dir)) {
    return res.status(400).json({ error: `Directory not found: ${dir}` });
  }

  try {
    const { collectionName, indexPath } = await ensureIndexed(dir);
    const result = await graph.invoke({
      query,
      collectionName,
      indexPath,
      retryCount: 0,
      approved: false
    });
    res.json(result.answer);
  } catch (err: any) {
    console.error(err);
    res.status(500).json({ error: err.message ?? 'Internal error' });
  }
});

const PORT = 3456;
app.listen(PORT, () => {
  console.log(`RepoSearch server running at http://localhost:${PORT}`);
});
