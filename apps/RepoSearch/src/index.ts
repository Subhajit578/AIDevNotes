import 'dotenv/config';
import { chunkDocs, convertDocs, embedChunks, getFiles, getOrCreateCollection, RepoFile, storeChunks } from './fileUtils.js';
import { Document } from '@langchain/core/documents';
import path from 'path';
import { buildKeywordIndex } from './retriver.js';
async function DataIngestion() {
const DIR = "/Users/subhajit/Projects/ChalkLine"
const collectionName = path.basename(DIR)
const collection = await getOrCreateCollection(collectionName)
const count = await collection.count()
if (count > 0) {
  console.log(`[INFO] "${collectionName}" already indexed (${count} chunks), skipping.`)
  return
}
const results:RepoFile[] = getFiles(DIR)
const docs = convertDocs(results);
const chunks: Document[] = await chunkDocs(docs,'js')
const embeddings: number[][] = await embedChunks(chunks, 32)
await storeChunks(chunks, embeddings, collectionName)
buildKeywordIndex(chunks, `./ChalkLine-index.json`)
}
DataIngestion()
