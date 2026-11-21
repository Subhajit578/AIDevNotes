import {pipeline, type FeatureExtractionPipeline} from '@huggingface/transformers'
import { Document } from '@langchain/core/documents';
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
const MODEL_NAME = "Xenova/all-MiniLM-L6-v2"
const embedder = (await pipeline("feature-extraction", MODEL_NAME)) as FeatureExtractionPipeline;
export async function chuckDocuments(documents: Document[]): Promise<Document[]> {
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap:200, 
        separators: ["\n\n", "\n", " ", ""]
    })
    const chunks = await splitter.splitDocuments(documents)
    return chunks;
}
export async function embedChunks(chunks: Document[]) : Promise<number[][]> {
    const batchSize =32
    const texts = chunks.map((chunk) => chunk.pageContent);
    const embeddings: number[][] = [];
    for (let i = 0; i < texts.length; i += batchSize) {
        const batch = texts.slice(i, i + batchSize);
        const output = await embedder(batch, {pooling: "mean", normalize: true})
        embeddings.push(...(output.tolist() as number[][]));
        console.log(`[INFO] Embedded ${embeddings.length}/${texts.length}`);
      }
      return embeddings;
}
export async function embedQuery(query: string): Promise<number[]> {
    const output = await embedder([query], {pooling: "mean", normalize: true})
    return (output.tolist() as number[][])[0];
}