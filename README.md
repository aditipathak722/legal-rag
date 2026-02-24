# AI-Driven Legal Research Engine for Commercial Courts 

This project is a Hybrid Extractive-Abstractive Retrieval-Augmented Generation (RAG) pipeline designed for Indian legal documents. It addresses the issue of LLM hallucinations in the legal domain by utilizing exact text-pulling (ChromaDB) and synthesizing verifiable answers (Llama-3).

###  Features
* **Zero-Hallucination Guardrails:** The LLM is strictly mathematically restricted to answering from the uploaded PDF.
* **Rhetorical Role Labeling:** Uses NLP heuristics to classify paragraphs as `[STATUTE]`, `[ARGUMENT]`, or `[FINAL RULING]` before generation (Inspired by Dr. Saptarshi Ghosh).
* **Verifiable Citations:** Users can view the exact extracted source paragraphs the AI used.

### Tech Stack
* **Frontend:** Streamlit
* **RAG Framework:** LangChain & PyPDF
* **Vector Database:** ChromaDB
* **Embeddings:** Hugging Face `all-MiniLM-L6-v2`
* **LLM:** Meta `Llama-3-8B-Instruct` (via Hugging Face API)

###  How to Run Locally
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file and add your token: `HUGGINGFACE_TOKEN=your_token_here`
4. Run the app: `streamlit run app.py`