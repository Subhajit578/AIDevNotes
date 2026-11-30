import fs from 'fs';
import path from 'path';
import { ChromaClient, type Collection } from "chromadb";
import {pipeline, type FeatureExtractionPipeline} from '@huggingface/transformers'
import { RecursiveCharacterTextSplitter,} from "@langchain/textsplitters";
import { Document } from "@langchain/core/documents";
import { QueryAnalysis } from './retriver.js';

export type RepoFile = { path: string; extension: string };
const SKIP_DIRS = new Set(['.git', 'node_modules', 'dist', 'build', '.next']);
const SKIP_EXTS = new Set(['.png', '.jpg', '.svg', '.ico', '.lock', '.woff', '.ttf']);
const MODEL_NAME = "Xenova/all-MiniLM-L6-v2"
const embedder = (await pipeline("feature-extraction", MODEL_NAME)) as FeatureExtractionPipeline;
const CHROMA_URL = process.env["CHROMA_URL"] ?? "http://localhost:8000";
let _client: ChromaClient | null = null;


export function getFiles(dir: string): RepoFile[] {
  return fs.readdirSync(dir, { recursive: true, encoding: 'utf-8' })
    .filter(rel => {
      const parts = rel.split(path.sep);
      return !parts.some(p => SKIP_DIRS.has(p));
    })
    .map(rel => ({ path: path.join(dir, rel), extension: path.extname(rel) }))
    .filter(f => !SKIP_EXTS.has(f.extension) && fs.statSync(f.path).isFile());
}

export function convertDocs(files : RepoFile[]) : Document[] {
  const allDocs: Document[] = []
  for(let file of files) {
    try {
      const doc =new Document({
        pageContent: fs.readFileSync(file.path, 'utf-8'), 
        metadata : {source: file.path, extension: file.extension}
      })
      allDocs.push(doc)
    } catch(err) {
      console.log(err)
    }
   }
   return allDocs;
}
export async function chunkDocs(docs: Document[], language: string) : Promise<Document[]> {
  const spliter =  RecursiveCharacterTextSplitter.fromLanguage(language as any, { chunkSize: 1000, chunkOverlap: 200 })
  const chunks = await spliter.splitDocuments(docs)
  return chunks;
}


export async function embedChunks(chunks: Document[], batchSize: number) : Promise<number[][]>  {
  const texts = chunks.map((chunk) => chunk.pageContent);
  const embeddings: number[][] = [];
  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    console.log(`[INFO] Embedding batch ${i / batchSize + 1}, chunks ${i}-${i + batch.length}...`);
    const output = await embedder(batch, {pooling: "mean", normalize: true})
    embeddings.push(...(output.tolist() as number[][]));
    console.log(`[INFO] Embedded ${embeddings.length}/${texts.length}`);
  }
  return embeddings;
}


function getClient(): ChromaClient {
  if (!_client) _client = new ChromaClient({ path: CHROMA_URL });
  return _client;
}

export async function getOrCreateCollection(name: string): Promise<Collection> {
  return getClient().getOrCreateCollection({ name });
}

export async function storeChunks(chunks: Document[], embeddings: number[][], collectionName : string) {
  try {
    const collection = await getOrCreateCollection(collectionName)

    const batchSize = 500;
    for (let i = 0; i < chunks.length; i += batchSize) {
      await collection.upsert({
        ids: chunks.slice(i, i + batchSize).map((_, j) => `chunk-${i + j}`),
        embeddings: embeddings.slice(i, i + batchSize),
        documents: chunks.slice(i, i + batchSize).map(c => c.pageContent),
        metadatas: chunks.slice(i, i + batchSize).map(c => ({
          source: String(c.metadata.source ?? ""),
          extension: String(c.metadata.extension ?? ""),
        }))
      });
      console.log(`[INFO] Stored ${Math.min(i + batchSize, chunks.length)}/${chunks.length} chunks in "${collectionName}"`);
    }
  } catch(err) {
    console.log("Error Storing Data in DB", err)
  }
}


export async function embedQuery(query: string): Promise<number[]> {
  const output = await embedder([query], {pooling: "mean", normalize: true})
  return (output.tolist() as number[][])[0];
}



export async function vectorSearch(queries: QueryAnalysis, collectionName: string, topK: number = 5): Promise<Document[]> {
  const collection = await getOrCreateCollection(collectionName);
  const allDocs: Document[] = [];

  for (const query of queries.queryVariants) {
    const result = await collection.query({
      queryEmbeddings: [await embedQuery(query)],
      nResults: topK
    });
    const docs = result.documents[0].map((text, i) =>
      new Document({
        pageContent: text ?? "",
        metadata: { ...result.metadatas[0][i], distance: result.distances?.[0][i] },
      })
    );
    allDocs.push(...docs);
  }

  return allDocs;
}
