Notes From RAG -- Includes step by step implementation. 


A rag system helps you increase the ability of LLMS by giving it context that was not used while training the model. 
The context is achieved a combination of Data Ingestion Pipeline and matching the similarity of the prompt and generating a context and feeding it to LLMS. 



Data Ingestion Pipeline --
Data(pdf, docs, html, etc any kind of data) -----> Parsed (using advanced libraries which give it a structure and form) ------> Converted to Embeddings(using embedding models) ---> Stored in DB 


Step my step Implementation - 
1. Convert to LangChain Document Data Structure -
 Load Document Loaders according to the requirements
 Create a load Document pipeline and convert it to Langchain Document Data Structure
2. Chunking

3. Embeddings - 
Use Sentence-transformers 
VectorDB = Fiass-cpu or ChromaDB

Building EmdeggingConverter - 
1.Create a load model (Model Client)
2. Create Generate Embeddings 


Building Vectore Store to store the embeddings - 
ChromaDB or Fiass-cpu 




AgenticRAG    --  --- -- -- -- -


Autonomous Agent + RAG 
This Autonomous agent is responsible for Intelligent, Dynamic Decisions about retrieval & generation. 
An Autonomous agent knows when to retrieve info, what to retrive, where to retrive and how many times to retrive


How a AgenticRAG works - ---- 


User prompts  ---> Autonoums Agent decides if it can answer ----If it can----> then it answers the question
                                    |
                                    |
                                    |
                                     -------If it cant------> Then it goes for retrieval and finds a context send it to LLM and gets a answer back just like a traditional RAG. 




