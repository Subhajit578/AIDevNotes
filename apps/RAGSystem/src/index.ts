import { finalTransformation } from "./dataLoader.js";
import { Document } from "@langchain/core/documents";
import { chuckDocuments, embedChunks } from "./embeddingConversion.js";
import { getOrCreateCollection, retriever, storeChunks} from "./VectoreStore.js";
import { IncludeEnum } from "chromadb";
import { resolve } from "path";
const files = [
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/Subhajit Guchhait Resume (1).pdf",
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/testText.txt",
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/products.csv",
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/faqs.json",
];

const docs = await finalTransformation(files);
const chunks: Document[] = await chuckDocuments(docs);
const embeddings: number[][] = await embedChunks(chunks);
await storeChunks(chunks, embeddings,"rag_docs" );
const response = await retriever("rag_docs", "Workiva", 10)
console.log("Query Matching Workiva",response)
// const collection = await getOrCreateCollection("rag-docs");

// console.log("Count:", await collection.count());

// const sample = await collection.peek({ limit: 3 });
// console.log(sample.ids);
// console.log(sample.documents);
// console.log(sample.metadatas);

// // Or get records by id, filter or limit
// const some = await collection.get({
//   limit: 5,
//   include: [IncludeEnum.Documents, IncludeEnum.Metadatas],  
// });
// console.log(some);
