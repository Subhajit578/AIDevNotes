import { ChatAnthropic } from "@langchain/anthropic";
import { Document } from "@langchain/core/documents";
import fs from 'fs'
import {z} from 'zod';
import MiniSearch from 'minisearch';
import { vectorSearch} from './fileUtils.js'
import type { RepoConfig, } from './fileUtils.js';
export const QueryAnalysis = z.object({
    type: z.enum(["feature_explanation", "bug_localization"]),
    searchTerms: z.array(z.string()),
    queryVariants: z.array(z.string()).length(3),
    hypotheticalCode: z.string()
})
const EvalResult = z.object({
    scores:z.array(z.number()),
    approved:z.boolean()
})
const RerankResult = z.object({
    rankings: z.array(z.object({ index: z.number(), score: z.number() }))
})
const SynthesisResult = z.object({
    files: z.array(z.object({
      path: z.string(),
      reason: z.string()
    })),
    answer: z.string()
  })
  
type SynthesisResult = z.infer<typeof SynthesisResult> 
export type QueryAnalysis = z.infer<typeof QueryAnalysis> 
const client = new ChatAnthropic({ model: "claude-sonnet-4-6", clientOptions: {
    defaultHeaders: { "anthropic-beta": "prompt-caching-2024-07-31" }
  } });


const WhitelistSchema = z.object({
  includeExts: z.array(z.string()),
  includeNames: z.array(z.string()),
})

export async function generateWhitelist(filePaths: string[]): Promise<RepoConfig> {
  // Send unique extensions + a sample of paths to stay under request size limits
  const uniqueExts = [...new Set(filePaths.map(p => {
    const dot = p.lastIndexOf('.')
    return dot > 0 ? p.slice(dot) : ''
  }).filter(Boolean))]
  const sample = filePaths.filter((_, i) => i % Math.ceil(filePaths.length / 300) === 0).slice(0, 300)
  const listing = `Extensions found:\n${uniqueExts.join('\n')}\n\nSample paths:\n${sample.join('\n')}`
  const response = await client.withStructuredOutput(WhitelistSchema).invoke([
    {
      role: 'system',
      content: [{
        type: 'text',
        text: 'Given a sample of file paths from a repository, return the file extensions and extensionless filenames worth indexing for code search. Include files with logic, config, or docs. Exclude build artifacts, generated files, and binary assets.',
        cache_control: { type: 'ephemeral' }
      }] as any
    },
    { role: 'user', content: listing }
  ])
  return response
}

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
4. A short hypothetical TypeScript/JavaScript code snippet (5-15 lines) that would directly answer the query. Write actual code with realistic function names and logic — this is embedded for vector search, not shown to users.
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


//Part of BM25 implementation 
export function buildKeywordIndex(chunks: Document[], indexPath: string) {
  const index = new MiniSearch({
    fields: ['content'],
    storeFields: ['content', 'source', 'extension', 'parentContent']
  })
  index.addAll(chunks.map((c, i) => ({
    id: i,
    content: c.pageContent,
    source: String(c.metadata.source ?? ""),
    extension: String(c.metadata.extension ?? ""),
    parentContent: String(c.metadata.parentContent ?? "").slice(0, 1500)
  })))
  fs.writeFileSync(indexPath, JSON.stringify(index.toJSON()))
}


// Part of BM25 implementation 
export function keywordSearch(queries: QueryAnalysis, indexPath: string, topK: number = 5): Document[] {
    if (!fs.existsSync(indexPath)) {
      console.warn(`[WARN] Keyword index not found at ${indexPath}, skipping keyword search`)
      return []
    }
    const index = MiniSearch.loadJSON(fs.readFileSync(indexPath, 'utf-8'), {
      fields: ['content'],
      storeFields: ['content', 'source', 'extension', 'parentContent']
    })
    const allDocs: Document[] = []
    for (const query of queries.queryVariants) {
    const results = index.search(query).slice(0, topK)
      allDocs.push(...results.map(r => new Document({
        pageContent: r.content,
        metadata: { source: r.source, extension: r.extension, score: r.score, parentContent: r.parentContent ?? "" }
      })))
    }
    return allDocs
  }

//RRF Implementation - 
export function rrf(vectorDocs: Document[], keywordDocs: Document[], k=60) : Document[] {
    const scores = new Map<string, number>()
    const docMap = new Map<string, Document>()
    vectorDocs.forEach((doc, i) => {
        scores.set(doc.pageContent, (scores.get(doc.pageContent) ?? 0) + 1/(i+k))
        docMap.set(doc.pageContent,doc)
    })
    keywordDocs.forEach((doc, i) => {
        scores.set(doc.pageContent, (scores.get(doc.pageContent) ?? 0) + 1/(i+k))
        docMap.set(doc.pageContent,doc)
    })
    return [...scores.entries()].sort((a,b) => b[1] - a[1]).map(([key]) => docMap.get(key)!)
}

export async function evaluate1(query: string, docs: Document[], retryCount: number, threshold =7 , maxRetries =3) : Promise<{approved: boolean; topDocs: Document[]}> {
    if (retryCount >= maxRetries) return { approved: true, topDocs: docs.slice(0, 5) }
  const context = docs.slice(0, 5).map((d, i) => `[${i}] ${d.pageContent.slice(0, 200)}`).join('\n')
  const response = await client.withStructuredOutput(EvalResult).invoke([
    {
      role: "system",
      content: [{ type: "text", text: "Score each chunk 0-10 for relevance to the query. Set approved to true if average score >= threshold.", cache_control: { type: "ephemeral" } }] as any
    },
    { role: "user", content: `Query: ${query}\n\nChunks:\n${context}\n\nThreshold: ${threshold}` }
  ])

  const avg = response.scores.reduce((a, b) => a + b, 0) / response.scores.length
  return { approved: avg >= threshold, topDocs: docs.slice(0, 5) }
}


export function evaluate2(docs: Document[], threshold = 0.015): { approved: boolean; topDocs: Document[] } {
    const topDocs = docs.slice(0, 5)
    const topScore = parseFloat(String(topDocs[0]?.metadata?.score ?? 0))
    return { approved: topScore >= threshold, topDocs }
  }

export async function rerank(query: string, docs: Document[], topN = 10): Promise<Document[]> {
  if (docs.length === 0) return docs
  const candidates = docs.slice(0, 20)
  const context = candidates.map((d, i) =>
    `[${i}] ${d.pageContent.slice(0, 300)}`
  ).join('\n\n')
  const response = await client.withStructuredOutput(RerankResult).invoke([
    {
      role: 'system',
      content: [{ type: 'text', text: 'Score each code chunk 0-10 for relevance to the query. 10 = directly answers the query, 0 = completely irrelevant.', cache_control: { type: 'ephemeral' } }] as any
    },
    { role: 'user', content: `Query: ${query}\n\nChunks:\n${context}` }
  ])
  return response.rankings
    .filter(r => r.index >= 0 && r.index < candidates.length)
    .sort((a, b) => b.score - a.score)
    .slice(0, topN)
    .map(r => candidates[r.index])
}

  export async function synthesize(docs: Document[], query:string) :  Promise<SynthesisResult>{
    const context = docs.reduce((acc, doc) => {
        const file = doc.metadata.source
        const content = String(doc.metadata.parentContent || doc.pageContent)
        acc[file] = (acc[file] ?? "") + "\n" + content
        return acc
    }, {} as Record<string, string>)
    const contextString = Object.entries(context)
  .map(([file, content]) => `File: ${file}\n${content}`)
  .join("\n\n---\n\n") 
  const response = await client.withStructuredOutput(SynthesisResult).invoke(
    `Answer using only this context. If it doesn't contain the answer, say so.\nContext: ${contextString}\nQuestion: ${query}`
  );
  return response
  }

  export async function search(analysis: QueryAnalysis, collectionName: string, indexPath: string): Promise<Document[]> {
    const [vectorDocs, keywordDocs] = await Promise.all([
      vectorSearch(analysis, collectionName),
      keywordSearch(analysis, indexPath)
    ])
    const merged = rrf(vectorDocs, keywordDocs)
    return rerank(analysis.queryVariants[0], merged)
  }
 