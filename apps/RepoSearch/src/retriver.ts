import { ChatAnthropic } from "@langchain/anthropic";
import { Document } from "@langchain/core/documents";
import fs from 'fs'
import {z} from 'zod'; 
import MiniSearch from 'minisearch';
export const QueryAnalysis = z.object({
    type: z.enum(["feature_explanation", "bug_localization"]), 
    searchTerms: z.array(z.string()), 
    queryVariants: z.array(z.string()).length(3)
})
export type QueryAnalysis = z.infer<typeof QueryAnalysis> 
const client = new ChatAnthropic({ model: "claude-sonnet-5-5", temperature: 0, clientOptions: {
    defaultHeaders: { "anthropic-beta": "prompt-caching-2024-07-31" }
  } });


export async function analyzeQuery(query: string) : Promise<QueryAnalysis> {
    const response = await client.withStructuredOutput(QueryAnalysis).invoke([
        {
            role:"system",
            content: [
                {
                    type:"text",
                    text:`You are a code search assistant. Given a user question about a codebase, return:
1. The query type: feature_explanation or bug_localization
2. Three search variants optimized for code retrieval
3. Any exact identifiers, function names, or class names mentioned
`, 
                    cache_control: {type:"ephemeral"} 
                } as any
            ]
        }, {
            role: "user", content: query
        }
    ])
    return response
}


//To understand
export function buildKeywordIndex(chunks: Document[], indexPath: string) {
  const index = new MiniSearch({
    fields: ['content'],           // fields to search
    storeFields: ['content', 'source', 'extension']  // fields to return
  })
  index.addAll(chunks.map((c, i) => ({
    id: i,
    content: c.pageContent,
    source: String(c.metadata.source ?? ""),
    extension: String(c.metadata.extension ?? "")
  })))
  fs.writeFileSync(indexPath, JSON.stringify(index.toJSON()))
}


//To Understand
export function keywordSearch(queries: QueryAnalysis, indexPath: string, topK: number = 5): Document[] {
    const index = MiniSearch.loadJSON(fs.readFileSync(indexPath, 'utf-8'), {
      fields: ['content'],
      storeFields: ['content', 'source', 'extension']
    })
    const allDocs: Document[] = []
    for (const query of queries.queryVariants) {
    const results = index.search(query).slice(0, topK)
      allDocs.push(...results.map(r => new Document({
        pageContent: r.content,
        metadata: { source: r.source, extension: r.extension, score: r.score }
      })))
    }
    return allDocs
  }