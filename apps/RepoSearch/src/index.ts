import 'dotenv/config';
import fs from 'fs';
import path from 'path';
import { chunkDocs, convertDocs, embedChunks, getFiles, getOrCreateCollection, RepoConfig, RepoFile, storeChunks } from './fileUtils.js';
import { Document } from '@langchain/core/documents';
import { buildKeywordIndex, generateWhitelist } from './retriver.js';
import {graph} from './graph.js'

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

const DIR = "/Users/subhajit/Projects/ChalkLine"
const QUERY = process.argv.slice(2).join(' ')
if (!QUERY) {
  console.error('Usage: pnpm start <query>')
  process.exit(1)
}

async function DataIngestion() {
  const collectionName = path.basename(DIR)
  const indexPath = `./${collectionName}-index.json`
  const collection = await getOrCreateCollection(collectionName)
  const count = await collection.count()

  if (count > 0 && fs.existsSync(indexPath)) {
    console.log(`[INFO] "${collectionName}" already indexed (${count} chunks), skipping.`)
    return
  }

  if (count > 0 && !fs.existsSync(indexPath)) {
    console.log(`[INFO] ChromaDB has ${count} chunks, rebuilding keyword index from DB...`)
    const batchSize = 500
    const allChunks: Document[] = []
    for (let offset = 0; offset < count; offset += batchSize) {
      const result = await collection.get({ limit: batchSize, offset })
      result.documents.forEach((text, i) => {
        allChunks.push(new Document({
          pageContent: text ?? '',
          metadata: result.metadatas[i] ?? {}
        }))
      })
    }
    buildKeywordIndex(allChunks, indexPath)
    console.log(`[INFO] Keyword index saved to ${indexPath}`)
    return
  }

  // Fresh ingestion
  const config = await loadOrGenerateConfig(DIR)
  const results: RepoFile[] = getFiles(DIR, config)
  const docs = convertDocs(results)
  const chunks: Document[] = await chunkDocs(docs, 'js')
  const embeddings: number[][] = await embedChunks(chunks, 32)
  await storeChunks(chunks, embeddings, collectionName)
  buildKeywordIndex(chunks, indexPath)
  console.log(`[INFO] Keyword index saved to ${indexPath}`)
}
await DataIngestion()


const collectionName = path.basename(DIR)
const indexPath = `./${collectionName}-index.json`

const result = await graph.invoke({
  query: QUERY,
  collectionName,
  indexPath,
  retryCount: 0,
  approved: false
})
console.log(result.answer)
