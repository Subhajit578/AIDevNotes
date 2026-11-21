import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
import { extname } from "node:path";
import { CSVLoader } from "@langchain/community/document_loaders/fs/csv";
import { DocxLoader } from "@langchain/community/document_loaders/fs/docx";
import { readFile } from "node:fs/promises";
import { Document } from "@langchain/core/documents";
import { parse } from "csv-parse/sync";
import { randomUUID } from "node:crypto";
import ExcelJS from "exceljs";
import { extractText, getDocumentProxy } from 'unpdf'
import mammoth from 'mammoth'
//Load all supported files from the data directory and convert to LangChain document structure.
//Supported: PDF, TXT, CSV, Excel, Word, JSON
export async function loadData(data_dir : string ) {
    const ext = extname(data_dir).toLowerCase();
    if(ext === ".pdf") {
        const pdf = await getDocumentProxy(new Uint8Array(await readFile(data_dir)))
        const { text } = await extractText(pdf, { mergePages: false });
        return text.map(
            (pageContent, i) => 
            new Document({pageContent, metadata:{ source: data_dir, page : i+1}})
        )
    }
    else if(ext === ".txt") {
        const pageContent = await readFile(data_dir, "utf-8")
        return [new Document({pageContent, metadata: {source:data_dir} })]
    }
    else if(ext === ".csv") {
        const rows: Record<string, string>[] = parse(await readFile(data_dir, "utf8"), {
            columns: true,
            skip_empty_lines: true,
          });
          return rows.map(
            (row, i) =>
              new Document({
                pageContent: Object.entries(row).map(([k, v]) => `${k}: ${v}`).join("\n"),
                metadata: { source: data_dir, row: i + 1 },
              }),
          );
    }
    else if(ext === ".docx") {
        const { value } = await mammoth.extractRawText({ path: data_dir });
      return [new Document({ pageContent: value, metadata: { source: data_dir} })];
    }
    else if(ext === ".json") {
        const data = JSON.parse(await readFile(data_dir, "utf8"));
  const items = Array.isArray(data) ? data : [data];
  const docs = items.map(
    (item, i) =>
      new Document({
        pageContent: typeof item === "string" ? item : JSON.stringify(item, null, 2),
        metadata: { source: data_dir, index: i },
      })
  );
   console.log({docs})
   return docs;
    }
    else if( ext === ".xlsx") {
        const workbook = new ExcelJS.Workbook();
        await workbook.xlsx.readFile(data_dir);
        const docs: Document[] = [];
        workbook.eachSheet((sheet) => {
          const lines: string[] = [];
          sheet.eachRow((row) => {
            const cells = (row.values as ExcelJS.CellValue[]).slice(1); // index 0 is always empty
            lines.push(cells.map((c) => (c == null ? "" : String(c))).join("\t"));
          });
          docs.push(
            new Document({
              pageContent: lines.join("\n"),
              metadata: { source: data_dir, sheet: sheet.name },
            }),
          );
        });
        return docs;
      }
    else {
    console.warn(`Unsupported file: ${data_dir}`);
    return [];
    }
}
export async function finalTransformation(files: string[]): Promise<Document[]> {
    const alldocs: Document[] = [];
    for(let file of files) {
        try {
            const docs = await loadData(file);
            alldocs.push(...docs);
          } catch (err) {
            console.error(`Failed to load ${file}:`, err);
          }
}
return alldocs
}
