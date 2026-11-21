import { ChromaClient, type IEmbeddingFunction } from "chromadb";

const CHROMA_URL = process.env["CHROMA_URL"] ?? "http://localhost:8000";

let _client: ChromaClient | null = null;

export function getClient(): ChromaClient {
  if (!_client) {
    _client = new ChromaClient({ path: CHROMA_URL });
  }
  return _client;
}

export async function getOrCreateCollection(
  name: string,
  embeddingFunction?: IEmbeddingFunction,
) {
  return getClient().getOrCreateCollection({ name, embeddingFunction });
}

export type { IEmbeddingFunction };
