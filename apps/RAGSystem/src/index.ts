import { finalTransformation } from "./dataLoader.js";
import { Document } from "@langchain/core/documents";
import { chuckDocuments, embedChunks } from "./embeddingConversion.js";
import { getOrCreateCollection, retriever, storeChunks} from "./VectoreStore.js";
import { IncludeEnum } from "chromadb";
import { resolve } from "path";
import { MessagesAnnotation } from "@langchain/langgraph";
import Anthropic from '@anthropic-ai/sdk';
import 'dotenv/config';
import { ChatAnthropic } from "@langchain/anthropic";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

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

async function storeVectorDB() {
  const docs = await finalTransformation(files);
  const chunks: Document[] = await chuckDocuments(docs);
  const embeddings: number[][] = await embedChunks(chunks);
  await storeChunks(chunks, embeddings,"rag_docs" );
}


async function RAG(){
const question = "Tell me his work in Workiva"
const context = await retriever("rag_docs",question, 10)
const contextText = context
  .map((doc, i) => `[${i + 1}] (source: ${doc.metadata.source})\n${doc.pageContent}`)
  .join("\n\n");
const Prompt = `You are a helpful AI assistant. Use the following context to answer the question accurately and concisely. 
Context: ${contextText} 
Question is ${question}
Answer: Provide a clear and informative answer based on the context above. If the context doesn't contain enough information to answer the question, say so.`
try {
  const message = await  client.messages.parse({
    model : "claude-sonnet-4-5", 
    max_tokens:1024, 
    messages : [
        {
            role: "user", 
            content : Prompt
        }
    ],
})
console.log(message)
} catch (err) {
  console.log(err)
}
}





const model = new ChatAnthropic({model: "claude-sonnet-4-5", maxTokens: 1024})
//DecidingNode 
async function generateQueryOrRespond(state: typeof MessagesAnnotation.State) {
  const response = await model.bindTools([retrieverTool]).invoke(state.messages);
  return { messages: [response] };
}



async function agenticRAG(){
const question = "Tell me his work in Workiva"

// build the Node 

}
// Rag Pipeline - 
const client = new Anthropic({apiKey: process.env.ANTHROPIC_API_KEY})
const files = [
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/Subhajit Guchhait Resume (1).pdf",
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/testText.txt",
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/products.csv",
  "/Users/subhajit/AIDevNotes/apps/RAGSystem/Data/faqs.json",
];
storeVectorDB()




