import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import fs from 'fs';
import path from 'path';
import { chunkDocs, convertDocs, embedChunks, fetchAllChunksFromDB, deleteChunksForFiles, getChangedFiles, getCurrentCommit, getFiles, getOrCreateCollection, readMeta, RepoConfig, RepoFile, storeChunks, writeMeta } from './fileUtils.js';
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
  const currentCommit = getCurrentCommit(dir);
  const meta = readMeta(collectionName);

  if (count > 0 && fs.existsSync(indexPath)) {
    if (meta && currentCommit && meta.lastCommit !== currentCommit) {
      const changed = getChangedFiles(dir, meta.lastCommit);
      if (!changed) {
        console.log(`[INFO] Last commit not in history, doing full re-index...`);
        await collection.delete({ where: {} as any });
      } else if (changed.toRemove.length === 0 && changed.toIndex.length === 0) {
        console.log(`[INFO] "${collectionName}" is up to date.`);
        if (currentCommit) writeMeta(collectionName, { lastCommit: currentCommit });
        return { collectionName, indexPath };
      } else {
        console.log(`[INFO] Incremental update: ${changed.toIndex.length} files changed, ${changed.toRemove.length} deleted`);
        const config = await loadOrGenerateConfig(dir);
        const toDelete = [...changed.toRemove, ...changed.toIndex];
        await deleteChunksForFiles(toDelete, collection);
        const filesToIndex = changed.toIndex.filter(p => fs.existsSync(p));
        if (filesToIndex.length > 0) {
          const docs = convertDocs(filesToIndex.map(p => ({ path: p, extension: path.extname(p) })));
          const chunks = await chunkDocs(docs);
          const embeddings = await embedChunks(chunks, 512);
          await storeChunks(chunks, embeddings, collectionName);
        }
        const allChunks = await fetchAllChunksFromDB(collection);
        buildKeywordIndex(allChunks, indexPath);
        if (currentCommit) writeMeta(collectionName, { lastCommit: currentCommit });
        console.log(`[INFO] Incremental update complete`);
        return { collectionName, indexPath };
      }
    } else {
      console.log(`[INFO] "${collectionName}" already indexed (${count} chunks), skipping.`);
      return { collectionName, indexPath };
    }
  }

  if (count > 0 && !fs.existsSync(indexPath)) {
    console.log(`[INFO] ChromaDB has ${count} chunks, rebuilding keyword index from DB...`);
    const allChunks = await fetchAllChunksFromDB(collection);
    buildKeywordIndex(allChunks, indexPath);
    console.log(`[INFO] Keyword index saved to ${indexPath}`);
    return { collectionName, indexPath };
  }

  // Fresh ingestion
  console.log(`[INFO] Starting fresh ingestion for ${dir}...`);
  const config = await loadOrGenerateConfig(dir);
  const results: RepoFile[] = getFiles(dir, config);
  const docs = convertDocs(results);
  const chunks: Document[] = await chunkDocs(docs);
  const embeddings: number[][] = await embedChunks(chunks, 512);
  await storeChunks(chunks, embeddings, collectionName);
  buildKeywordIndex(chunks, indexPath);
  if (currentCommit) writeMeta(collectionName, { lastCommit: currentCommit });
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
