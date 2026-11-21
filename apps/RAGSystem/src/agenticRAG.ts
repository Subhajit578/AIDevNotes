import { MessagesAnnotation, StateGraph, START, END } from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import { ChatAnthropic } from "@langchain/anthropic";
import { HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { retriever } from "./VectoreStore.js";
import { z } from "zod";

const client = new ChatAnthropic({ model: "claude-sonnet-5-5", temperature: 0 });

// Tool: your retriever, wrapped so Claude can call it
const retrieverTool = tool(
  async ({ query }) => {
    const docs = await retriever("rag_docs", query, 5);
    return docs.map((d) => d.pageContent).join("\n\n");
  },
  {
    name: "search_documents",
    description: "Search the resume, FAQs and product data. Use for any question about their content.",
    schema: z.object({ query: z.string().describe("What to search for") }),
  },
);

// Node: Claude decides to search (tool call) or answer directly
const generateQueryOrRespond = async (state: typeof MessagesAnnotation.State) => {
  const response = await client
    .bindTools([retrieverTool])        // lets Claude decide whether to search
    .invoke(state.messages);
  return { messages: [response] };    // node returns its state update
};

// Node: runs the search tool Claude asked for
const retrieve = new ToolNode([retrieverTool]);

// Edge: is the retrieved context relevant? Returns the name of the next node
const grader = client.withStructuredOutput(
  z.object({ binaryScore: z.enum(["yes", "no"]) })
);

async function gradeDocuments(state: typeof MessagesAnnotation.State) {
  const question = String(state.messages[0].content);
  const context = String(state.messages.at(-1)?.content);

  const result = await grader.invoke(
    `Is this context relevant to the question?\nQuestion: ${question}\nContext: ${context}`
  );

  return result.binaryScore === "yes" ? "generate" : "rewrite";
}

// Node: "no" from the grader, so make a better question
async function rewrite(state: typeof MessagesAnnotation.State) {
  const question = String(state.messages[0].content);
  const response = await client.invoke(
    `Rewrite this question so it's better for searching. Reply with only the question.\nQuestion: ${question}`
  );
  return { messages: [new HumanMessage(String(response.content))] };
}

// Node: "yes" from the grader, so answer with the context
async function generate(state: typeof MessagesAnnotation.State) {
  const question = String(state.messages[0].content);
  const context = String(state.messages.at(-1)?.content);
  const response = await client.invoke(
    `Answer using only this context. If it doesn't contain the answer, say so.\nContext: ${context}\nQuestion: ${question}`
  );
  return { messages: [response] };
}

// Graph
const graph = new StateGraph(MessagesAnnotation)
  .addNode("generateQueryOrRespond", generateQueryOrRespond)
  .addNode("retrieve", retrieve)
  .addNode("rewrite", rewrite)
  .addNode("generate", generate)
  .addEdge(START, "generateQueryOrRespond")
  .addConditionalEdges("generateQueryOrRespond", toolsCondition, { tools: "retrieve", [END]: END })
  .addConditionalEdges("retrieve", gradeDocuments, ["generate", "rewrite"])
  .addEdge("rewrite", "generateQueryOrRespond")
  .addEdge("generate", END)
  .compile();

export async function agenticRAG(question: string) {
  const result = await graph.invoke({ messages: [new HumanMessage(question)] });
  console.log(`\nQ: ${question}\nA: ${result.messages.at(-1)?.content}`);
}
