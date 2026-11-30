import { Annotation, END, START, StateGraph } from "@langchain/langgraph"
import { analyzeQuery, evaluate2, search , QueryAnalysis, synthesize} from "./retriver.js"
import { Document } from "@langchain/core/documents";
const GraphState = Annotation.Root({
    query: Annotation<string>,
    collectionName: Annotation<string>,
    indexPath: Annotation<string>,
    analysis: Annotation<QueryAnalysis>,
    results: Annotation<Document[]>,
    retryCount: Annotation<number>,
    approved: Annotation<boolean>,
    answer: Annotation<any>,
  })
async function analyzeNode(state: typeof GraphState.State) {
    const analysis = await analyzeQuery(state.query)
    return {analysis}
}

async function searchNode(state: typeof GraphState.State) {
    const results = await search(state.analysis, state.collectionName, state.indexPath)
    return {results}
}

async function evaluateNode(state: typeof GraphState.State) {
    const { approved, topDocs } = evaluate2(state.results)
    return { approved, results: topDocs, retryCount: state.retryCount + 1 }
  }

  async function synthesizeNode(state: typeof GraphState.State) {
    const answer = await synthesize(state.results, state.query)
    return { answer }
  }
export const graph = new StateGraph(GraphState)
  .addNode("analyze", analyzeNode)
  .addNode("search", searchNode)
  .addNode("evaluate", evaluateNode)
  .addNode("synthesize", synthesizeNode)
  .addEdge(START, "analyze")
  .addEdge("analyze", "search")
  .addEdge("search", "evaluate")
  .addConditionalEdges("evaluate", (state) =>
    state.approved || state.retryCount >= 3 ? "synthesize" : "search")
  .addEdge("synthesize", END)
  .compile()