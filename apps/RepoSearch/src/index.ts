import 'dotenv/config';
import fs from 'fs';
import path from 'path';
import { chunkDocs, convertDocs, embedChunks, getFiles, getOrCreateCollection, RepoConfig, RepoFile, storeChunks } from './fileUtils.js';
import { Document } from '@langchain/core/documents';
import { buildKeywordIndex, generateWhitelist } from './retriver.js';

async function loadOrGenerateConfig(dir: string): Promise<RepoConfig> {
  const configPath = `./${path.basename(dir)}.config.json`
  if (fs.existsSync(configPath)) {
    return JSON.parse(fs.readFileSync(configPath, 'utf-8')) as RepoConfig
  }
  console.log('[INFO] Generating file whitelist...')
  const allPaths = fs.readdirSync(dir, { recursive: true, encoding: 'utf-8' })
  const config = await generateWhitelist(allPaths)
  fs.writeFileSync(configPath, JSON.stringify(config, null, 2))
  console.log(`[INFO] Config saved to ${configPath}`)
  return config
}

async function DataIngestion() {
  const DIR = "/Users/subhajit/Projects/ChalkLine"
  const collectionName = path.basename(DIR)
  const collection = await getOrCreateCollection(collectionName)
  const count = await collection.count()
  if (count > 0) {
    console.log(`[INFO] "${collectionName}" already indexed (${count} chunks), skipping.`)
    return
  }
  const config = await loadOrGenerateConfig(DIR)
  const results: RepoFile[] = getFiles(DIR, config)
  const docs = convertDocs(results)
  const chunks: Document[] = await chunkDocs(docs, 'js')
  const embeddings: number[][] = await embedChunks(chunks, 32)
  await storeChunks(chunks, embeddings, collectionName)
  buildKeywordIndex(chunks, `./${collectionName}-index.json`)
}
DataIngestion()
