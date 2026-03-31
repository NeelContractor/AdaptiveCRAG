# Adaptive CRAG Document QA (LangGraph + Ollama)

An **Adaptive Corrective RAG (CRAG)** system that intelligently decides whether to answer from **local documents**, **web search**, or **both** using **LLM-based grading**.

Built with:

* **LangGraph** (pipeline orchestration)
* **Ollama (Qwen + embeddings)**
* **FAISS (vector search)**
* **Tavily (web fallback)**
* **Streamlit UI**

---

## Features

### Adaptive Retrieval (CRAG)

Instead of blindly using retrieved documents, the system:

* Grades each retrieved chunk (0–1 relevance score)
* Decides dynamically:

  * **CORRECT** → use local docs
  * **INCORRECT** → fallback to web search
  * **AMBIGUOUS** → combine both

---

### Smart Context Refinement

* Splits context into sentences
* Filters only relevant ones using LLM
* Prevents noise in final answer

---

### Web Search Fallback

* Automatically rewrites query
* Fetches results via Tavily
* Converts them into structured documents

---

## Architecture

```
User Question
      ↓
[Retrieve Docs (FAISS)]
      ↓
[LLM Relevance Grading]
      ↓
 ┌───────────────┬───────────────┬───────────────┐
 │   CORRECT     │  INCORRECT    │  AMBIGUOUS    │
 │ (local docs)  │ (web search)  │ (both)        │
 └───────┬───────┴───────┬───────┴───────┬───────┘
         ↓               ↓               ↓
     [Refine Context (sentence filtering)]
                       ↓
                [Generate Answer]
                       ↓
                  Final Output
```

---

## Project Structure

```
.
├── frontend.py        # Streamlit UI
├── backend.py         # CRAG pipeline (LangGraph)
├── documents/         # Sample PDFs
├── .env               # API keys (Tavily)
└── README.md
```

---

## Installation

### 1. Clone repo

```bash
git clone <your-repo-url>
cd adaptive-crag-rag
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Start Ollama

Make sure Ollama is running:

```bash
ollama serve
```

Pull required models:

```bash
ollama pull qwen3:0.6b
ollama pull nomic-embed-text
```

---

### 4. Setup environment variables

Create `.env` file:

```env
TAVILY_API_KEY=your_api_key_here
```

---

## ▶️ Running the App

```bash
streamlit run frontend.py
```

---

## 🧪 Usage

1. Upload PDFs from sidebar
2. Click **"Build Index"**
3. Ask any question
4. System will:

   * Decide source (local/web/both)
   * Generate answer
   * Show reasoning + sources

---

## 🧠 Core Concepts

### 🔹 CRAG vs RAG

| Feature                     | RAG | CRAG (This Project) |
| --------------------------- | --- | ------------------- |
| Uses retrieved docs blindly | ❌   | ✅ No                |
| Checks doc relevance        | ❌   | ✅ Yes               |
| Web fallback                | ❌   | ✅ Yes               |
| Context refinement          | ❌   | ✅ Yes               |

---

### 🔹 Threshold Logic

```python
UPPER_TH = 0.7
LOWER_TH = 0.3
```

* `> 0.7` → Reliable → CORRECT
* `< 0.3` → Irrelevant → INCORRECT
* Between → AMBIGUOUS

---

## Example Flow

**Question:**

```
What is batch normalization?
```

**Pipeline:**

```
Retrieve → Score → CORRECT → Refine → Answer
```

---

**Question:**

```
Latest AI regulation news
```

**Pipeline:**

```
Retrieve → Score → INCORRECT → Web Search → Answer
```

---