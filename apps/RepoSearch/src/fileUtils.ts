import fs from 'fs';
import path from 'path';
import { ChromaClient, type Collection } from "chromadb";
import { OpenAIEmbeddings } from "@langchain/openai";
import { RecursiveCharacterTextSplitter,} from "@langchain/textsplitters";
import { Document } from "@langchain/core/documents";
import { QueryAnalysis } from './retriver.js';

export type RepoFile = { path: string; extension: string };
export type RepoConfig = { includeExts: string[]; includeNames: string[] };

const SKIP_DIRS = new Set(['.git', 'node_modules', 'dist', 'build', '.next']);
const FALLBACK_SKIP_EXTS = new Set(['.png', '.jpg', '.jpeg', '.svg', '.ico', '.woff', '.ttf', '.eot', '.gif', '.webp', '.lock', '.bin', '.exe', '.zip', '.tar', '.gz']);
const CHROMA_URL = process.env["CHROMA_URL"] ?? "http://localhost:8000";
const embedder = new OpenAIEmbeddings({
  model: "text-embedding-3-small",
  apiKey: process.env["OPENAI_API_KEY"],
});
let _client: ChromaClient | null = null;


export function getFiles(dir: string, config?: RepoConfig): RepoFile[] {
  const includeExts = config ? new Set(config.includeExts) : null;
  const includeNames = config ? new Set(config.includeNames) : null;
  return fs.readdirSync(dir, { recursive: true, encoding: 'utf-8' })
    .filter(rel => !rel.split(path.sep).some(p => SKIP_DIRS.has(p)))
    .map(rel => ({ path: path.join(dir, rel), extension: path.extname(rel) }))
    .filter(f => {
      if (!fs.statSync(f.path).isFile()) return false;
      if (!includeExts) return !FALLBACK_SKIP_EXTS.has(f.extension);
      return includeExts.has(f.extension) || includeNames!.has(path.basename(f.path));
    });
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
const CODE_EXTS = new Set(['.ts', '.tsx', '.js', '.jsx', '.py', '.go', '.java', '.rb', '.rs', '.cs', '.cpp', '.c', '.swift', '.kt'])

function splitByBoundaries(content: string): string[] {
  // Match start of top-level function/class/const declarations
  const pattern = /^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+\w|^(?:export\s+)?(?:abstract\s+)?class\s+\w|^(?:export\s+)?const\s+\w+\s*=\s*(?:async\s+)?\(/gm
  const positions: number[] = []
  let match
  while ((match = pattern.exec(content)) !== null) {
    positions.push(match.index)
  }
  if (positions.length === 0) return [content]
  const chunks: string[] = []
  if (positions[0] > 100) chunks.push(content.slice(0, positions[0]).trim())
  for (let i = 0; i < positions.length; i++) {
    const chunk = content.slice(positions[i], positions[i + 1] ?? content.length).trim()
    if (chunk.length > 30) chunks.push(chunk)
  }
  return chunks
}

export async function chunkDocs(docs: Document[]): Promise<Document[]> {
  const fallback = new RecursiveCharacterTextSplitter({ chunkSize: 400, chunkOverlap: 50 })
  const allChunks: Document[] = []
  for (const doc of docs) {
    const ext = String(doc.metadata.extension ?? '')
    if (CODE_EXTS.has(ext)) {
      const fnChunks = splitByBoundaries(doc.pageContent)
      for (const fnChunk of fnChunks) {
        const parentContent = fnChunk.slice(0, 2000)
        // split large functions further for retrieval precision
        const subChunks = fnChunk.length > 800
          ? await fallback.splitText(fnChunk)
          : [fnChunk]
        for (const sub of subChunks) {
          allChunks.push(new Document({ pageContent: sub, metadata: { ...doc.metadata, parentContent } }))
        }
      }
    } else {
      const chunks = await fallback.splitDocuments([doc])
      allChunks.push(...chunks)
    }
  }
  return allChunks
}


export async function embedChunks(chunks: Document[], batchSize: number) : Promise<number[][]>  {
  const texts = chunks.map((chunk) => chunk.pageContent);
  const embeddings: number[][] = [];
  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    console.log(`[INFO] Embedding batch ${i / batchSize + 1}, chunks ${i}-${i + batch.length}...`);
    const output = await embedder.embedDocuments(batch);
    embeddings.push(...output);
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
          parentContent: String(c.metadata.parentContent ?? "").slice(0, 1500),
        }))
      });
      console.log(`[INFO] Stored ${Math.min(i + batchSize, chunks.length)}/${chunks.length} chunks in "${collectionName}"`);
    }
  } catch(err) {
    console.log("Error Storing Data in DB", err)
  }
}


export async function embedQuery(query: string): Promise<number[]> {
  return embedder.embedQuery(query);
}



export async function vectorSearch(queries: QueryAnalysis, collectionName: string, topK: number = 5): Promise<Document[]> {
  const collection = await getOrCreateCollection(collectionName);
  const allDocs: Document[] = [];
  // Include HyDE hypothetical code as 4th search query
  const searchQueries = [...queries.queryVariants, queries.hypotheticalCode].filter(Boolean)

  for (const query of searchQueries) {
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
