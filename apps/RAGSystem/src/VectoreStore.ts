import { ChromaClient, type Collection } from "chromadb";
import { Document } from "@langchain/core/documents";
import { embedQuery } from "./embeddingConversion.js";

const CHROMA_URL = process.env["CHROMA_URL"] ?? "http://localhost:8000";

let _client: ChromaClient | null = null;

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
    await collection.upsert({
      ids: chunks.map((_, i) => `chunk-${i}`),
      embeddings,
      documents : chunks.map((c) => c.pageContent),
      metadatas : chunks.map((c) =>  ({
        source: String(c.metadata.source ?? ""),
      page: Number(c.metadata.page ?? 0),
      }))
    })
    console.log(`[INFO] Stored ${chunks.length} chunks in "${collectionName}"`);
  } catch(err) {
    console.log("Error Storing Data in DB", err)
  }
}

export async function retriever(collectionName: string, query: string, top_k? : number) : Promise<Document[]> {
  const collection = await getOrCreateCollection(collectionName);
  const results = await collection.query({
    queryEmbeddings: [await embedQuery(query)],
    nResults: top_k
  })
  return results.documents[0].map(
    (text, i) =>
      new Document({
        pageContent: text ?? "",
        metadata: { ...results.metadatas[0][i], distance: results.distances?.[0][i] },
      }),
  );
}