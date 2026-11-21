import { Annotation, StateGraph, START, END } from "@langchain/langgraph";
import { ChatAnthropic } from "@langchain/anthropic";
import { Document } from "@langchain/core/documents";
import { retriever } from "./VectoreStore.js";
import { z } from "zod";

const client = new ChatAnthropic({ model: "claude-sonnet-5-5", temperature: 0 });

// State: the fields every node can read and update
const AgentState = Annotation.Root({
  question: Annotation<string>,
  documents: Annotation<Document[]>,
  answer: Annotation<string>,
  needsRetrieval: Annotation<boolean>,
});
type State = typeof AgentState.State;

// Node: Claude decides whether the documents are needed
const decider = client.withStructuredOutput(
  z.object({ needsRetrieval: z.boolean() })
);

async function decideRetrieval(state: State) {
  const result = await decider.invoke(
    `Decide if this question needs the user's documents (a resume, FAQs, product list) to answer, ` +
    `or if it can be answered with general knowledge.\n\nQuestion: ${state.question}`
  );
  return { needsRetrieval: result.needsRetrieval };
}

// Node: get context from Chroma
async function retrieveDocuments(state: State) {
  const documents = await retriever("rag_docs", state.question, 3);
  return { documents };
}

// Node: answer, with context if we have it
async function generateAnswer(state: State) {
  const documents = state.documents ?? [];
  let prompt: string;
  if (documents.length > 0) {
    const context = documents.map((d) => d.pageContent).join("\n\n");
    prompt = `Based on the following context, answer the question:\n\nContext:\n${context}\n\nQuestion: ${state.question}\n\nAnswer:`;
  } else {
    prompt = `Answer the following question: ${state.question}`;
  }
  const response = await client.invoke(prompt);
  return { answer: String(response.content) };
}

// Conditional logic: which node comes after "decide"
function shouldRetrieve(state: State) {
  return state.needsRetrieval ? "retrieve" : "generate";
}

// Graph
const app = new StateGraph(AgentState)
  .addNode("decide", decideRetrieval)
  .addNode("retrieve", retrieveDocuments)
  .addNode("generate", generateAnswer)
  .addEdge(START, "decide")
  .addConditionalEdges("decide", shouldRetrieve, { retrieve: "retrieve", generate: "generate" })
  .addEdge("retrieve", "generate")
  .addEdge("generate", END)
  .compile();

export async function agenticRAG(question: string) {
  const result = await app.invoke({ question });
  console.log(`\nQ: ${question}\nRetrieved: ${result.needsRetrieval}\nA: ${result.answer}`);
}