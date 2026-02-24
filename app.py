import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from huggingface_hub import InferenceClient
import os
import tempfile
from dotenv import load_dotenv

# Load the hidden API key from the .env file
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

# 1. Page Configuration
st.set_page_config(page_title="Hybrid Legal RAG", page_icon="⚖️", layout="wide")
st.title("Extractive-Abstractive Legal Engine ⚖️")
st.write("Featuring NLP Heuristic Rhetorical Role Labeling (Inspired by Dr. Saptarshi Ghosh)")

# 2. Connect to Cloud LLM 
client = InferenceClient(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    token=HF_TOKEN
)

# ... (the rest of your app.py code stays exactly the same)

# 3. Load Local Embedding Model
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = load_embedding_model()

# --- NEW: RHETORICAL ROLE LABELING ENGINE ---
def assign_rhetorical_role(text):
    """
    Scans the chunk for legal linguistic markers to classify its role in the document.
    """
    text_lower = text.lower()
    
    # Check for Rulings/Decisions first (Most important)
    if any(word in text_lower for word in ["hereby order", "held that", "appeal is dismissed", "appeal is allowed", "decree", "final judgment"]):
        return "Final Ruling / Decision"
    # Check for lawyer arguments
    elif any(word in text_lower for word in ["argued", "contended", "learned counsel", "submitted that", "appellant claims"]):
        return "Argument"
    # Check for laws/statutes
    elif any(word in text_lower for word in ["section", "article", "clause", "sub-section", "provision of the act"]):
        return "Statute / Core Law"
    # Default to general facts
    else:
        return "Fact / Background Context"

# 4. Sidebar for Document Ingestion
with st.sidebar:
    st.header("1. Legal Document Ingestion")
    uploaded_file = st.file_uploader("Upload Supreme Court Judgment/Act (PDF)", type="pdf")
    st.success("🧠 NLP Rhetorical Role Labeling is ACTIVE.")

# 5. The Hybrid RAG Pipeline
if uploaded_file is not None:
    with st.spinner("Chunking, Labeling, and Vectorizing Document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_file_path = temp_file.name
        
        loader = PyPDFLoader(temp_file_path)
        documents = loader.load()
        
        # Increased chunk size to prevent cutting off clauses (as we learned earlier!)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
        chunks = text_splitter.split_documents(documents)
        
        # --- NEW: INJECT METADATA INTO VECTOR DATABASE ---
        for chunk in chunks:
            role = assign_rhetorical_role(chunk.page_content)
            # Save the label permanently in the chunk's metadata
            chunk.metadata["rhetorical_role"] = role
            
        vector_db = Chroma.from_documents(chunks, embeddings)
        
        st.sidebar.success(f" Stored {len(chunks)} labeled chunks in ChromaDB.")
        os.remove(temp_file_path) 

    # 6. Query Interface
    st.subheader("2. Ask a Question or Request a Summary")
    user_query = st.text_input("Example: 'Summarize the final ruling of the judge in 3 bullet points.'")

    if st.button("Generate Verified Answer"):
        if user_query:
            with st.spinner("Running Extractive-Abstractive Pipeline..."):
                
                # Retrieve top 5 chunks
                docs = vector_db.similarity_search(user_query, k=5)
                
                # --- NEW: FORMAT CONTEXT WITH RHETORICAL ROLES ---
                # This tells the LLM *what* it is reading
                formatted_chunks = []
                for doc in docs:
                    role = doc.metadata.get("rhetorical_role", "Unknown")
                    formatted_chunks.append(f"[{role.upper()}]\n{doc.page_content}")
                    
                extracted_context = "\n\n---\n\n".join(formatted_chunks)
                
                # Prompt Engineering
                prompt = f"""You are an advanced legal AI assistant for Indian Commercial Courts. 
                You must perform an abstractive summarization based STRICTLY on the extracted paragraphs below.
                Pay close attention to the [RHETORICAL ROLE] tags. Do not confuse a lawyer's [ARGUMENT] with the actual [STATUTE] or [FINAL RULING].
                
                EXTRACTED PARAGRAPHS:
                {extracted_context}
                
                JUDGE'S QUERY: {user_query}
                
                Synthesize a clear, professional legal answer based ONLY on the text above:"""
                
                try:
                    # Chat Completion API 
                    messages = [{"role": "user", "content": prompt}]
                    response = client.chat_completion(messages, max_tokens=400, stream=False)
                    final_answer = response.choices[0].message.content.strip()
                    
                    st.success("Abstractive Synthesis Complete")
                    st.markdown("### 🏛️ Final Generated Answer:")
                    st.write(final_answer)
                    
                    # Verifiability UI
                    with st.expander("🔍 View Extracted Source Text & Rhetorical Roles"):
                        st.info("Notice how the NLP engine automatically labeled the structural role of each paragraph before sending it to the LLM.")
                        st.write(extracted_context)
                        
                except Exception as e:
                    st.error(f"Error connecting to AI: {str(e)}")
else:
    st.info(" Please upload a PDF in the sidebar to build the Vector Database.")