# 🔎 LangChain Retrievers — Practice Notes

This folder contains my hands-on practice with **Retrievers in LangChain** as part of my RAG learning journey.

The goal was to understand how different retrieval strategies work, when to use them, and how retrieval quality directly affects the final output of a RAG system.

---

## 📚 Retrievers Covered

I practiced the following retrievers and retrieval strategies:

- Wikipedia Retriever
- Vector Store Retriever
- MMR Retrieval
- MultiQueryRetriever
- Contextual Compression Retriever

---

# 1. 🌐 Wikipedia Retriever

Wikipedia Retriever allows LangChain to fetch relevant information directly from Wikipedia based on a user query.

Conceptually:

```text
User Query
   ↓
Wikipedia Retriever
   ↓
Relevant Wikipedia Documents
   ↓
LLM / Further Processing
```

### Key Learning

Use Wikipedia retrieval when:

- You need general public knowledge
- Wikipedia is a suitable source for the task
- You want to retrieve external information without building your own vector database

---

# 2. 📦 Vector Store Retriever

A Vector Store Retriever retrieves documents from an existing vector database using semantic similarity.

```python
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)

docs = retriever.invoke("What is RAG?")
```

Conceptually:

```text
User Query
   ↓
Query Embedding
   ↓
Vector Store
   ↓
Similarity Search
   ↓
Top Relevant Documents
```

### Important Parameter: `k`

```python
search_kwargs={"k": 5}
```

means:

> Return the top 5 relevant documents/chunks.

### Key Learning

The Vector Store Retriever is the basic and most important retriever for a normal RAG pipeline.

---

# 3. 🎯 MMR — Maximal Marginal Relevance

MMR is useful when retrieved chunks are highly similar to each other.

Instead of returning only the most similar chunks, MMR tries to balance:

```text
Relevance
+
Diversity
```

Example:

```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5}
)
```

### Why MMR Matters

Normal similarity search may return repetitive chunks. MMR tries to keep results relevant while also making them more diverse.

### Key Learning

Use MMR when:

- Retrieved chunks are repetitive
- You need broader coverage
- Diversity is important

---

# 4. 🔁 MultiQueryRetriever

`MultiQueryRetriever` improves retrieval by generating multiple versions of the original query.

Conceptually:

```text
Original Query
      ↓
     LLM
      ↓
Generate Multiple Queries
   ↙      ↓      ↘
Query 1 Query 2 Query 3
   ↓      ↓      ↓
Retriever Searches
      ↓
Merge Unique Documents
```

Example:

```python
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

mqr_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(
        search_kwargs={"k": 5}
    ),
    llm=chat_model
)

docs = mqr_retriever.invoke(
    "How to increase energy level and maintain balance"
)
```

### Why MQR Matters

A single query may not always match the wording used in the stored documents.

MQR helps by generating alternate formulations of the same question.

### Important Practical Learning

MQR makes an **LLM call** before retrieval.

That means it can:

- Increase cost
- Increase latency
- Depend on provider/API availability
- Fail if the model provider requires payment

### Key Learning

Use MQR when:

- Query wording may be weak
- You want better recall
- Different phrasings may retrieve different relevant chunks

---

# 5. 🗜️ Contextual Compression Retriever

Contextual Compression improves the quality of retrieved context by filtering or compressing retrieved documents before they are sent to the LLM.

Conceptually:

```text
User Query
   ↓
Base Retriever
   ↓
Retrieved Documents
   ↓
Compression / Filtering
   ↓
Only Relevant Context
   ↓
LLM
```

The main idea is:

> Retrieve first, then remove unnecessary information.

### Key Learning

Use Contextual Compression when:

- Retrieved chunks are too large
- A lot of irrelevant text is being passed to the LLM
- You want cleaner context
- Token usage matters

---

# 🧠 Retriever Comparison

| Retriever | Main Purpose | Extra LLM Call |
|---|---|---|
| Wikipedia Retriever | Retrieve public Wikipedia knowledge | No |
| Vector Store Retriever | Semantic retrieval from vector DB | No |
| MMR | Relevant + diverse retrieval | No |
| MultiQueryRetriever | Generate multiple query variations | Yes |
| Contextual Compression | Filter/compress retrieved context | Often Yes |

---

# 🔍 Vector Store vs Retriever

A very important distinction:

```text
Vector Store
= stores and searches vectors

Retriever
= decides which documents should be returned for a query
```

A vector store can expose a retriever interface:

```python
retriever = vector_store.as_retriever()
```

Then:

```python
docs = retriever.invoke("your query")
```

---

# 🧩 Role of Retrievers in RAG

Full RAG flow:

```text
Documents
   ↓
Document Loader
   ↓
Text Splitter
   ↓
Chunks
   ↓
Embeddings
   ↓
Vector Store
   ↓
Retriever
   ↓
Relevant Context
   ↓
Prompt
   ↓
LLM
   ↓
Final Answer
```

Retrieval is one of the most important parts of a RAG system because the LLM can only ground its answer in the context it receives.

---

# 🐛 Important Practical Lessons

## 1. Better Retrieval = Better RAG

```text
Bad Retrieval
   ↓
Bad Context
   ↓
Bad Answer
```

## 2. `k` Matters

Too small:

```text
May miss useful information
```

Too large:

```text
May introduce noise
```

## 3. MQR Costs More

```text
Vector Retriever
≈ cheap retrieval

MQR
= LLM generation
+ multiple retrieval searches
```

This creates a trade-off between:

```text
Better Recall
vs
Cost + Latency
```

## 4. More Context Is Not Always Better

Contextual Compression reinforced the idea that:

> Relevant context is more valuable than maximum context.

---

# 📚 What I Learned

Through these exercises, I practiced:

- Wikipedia retrieval
- Vector store retrieval
- Semantic similarity retrieval
- `k`
- MMR
- Retrieval diversity
- MultiQueryRetriever
- Query rewriting
- Contextual compression
- Retrieval cost vs quality
- Retrieval latency
- Provider/API limitations
- Understanding retrieval as a core part of RAG

---

# 📌 RAG Progress

```text
RAG
├── Document Loaders              ✅
├── Text Splitters                ✅
├── Embeddings                    ✅
├── Vector Stores                 ✅
├── Wikipedia Retriever           ✅
├── Vector Store Retriever        ✅
├── MMR                           ✅
├── MultiQueryRetriever           ✅
├── Contextual Compression        ✅
└── End-to-End RAG Project        ⏳ Next
```

---

# 🎯 Next Step

The core RAG components are now covered.

The next goal is to build a proper end-to-end project.

Target architecture:

```text
Real Data Source
      ↓
Document Loader
      ↓
Text Splitter
      ↓
Embeddings
      ↓
Vector Store
      ↓
Retriever
      ↓
Relevant Context
      ↓
Prompt
      ↓
LLM
      ↓
Grounded Answer
```

The project should ideally include:

- Multiple documents
- Metadata
- Source references
- Good retrieval
- Chat history
- Error handling
- Streamlit or FastAPI
- Basic retrieval evaluation

---

# 👨‍💻 Author

**Atishay Jain**

B.Sc. (Hons.) Computer Science & Data Analytics  
IIT Patna

⭐ Built while learning LangChain, RAG and Generative AI.
