import streamlit as st
import os
import time
from pdf_rag_chatbot import PDFRagChatbot

# Page configuration
st.set_page_config(
    page_title="Enterprise Document & PDF RAG Chatbot",
    page_icon="🧠",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #0F172A; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.05rem; color: #475569; margin-bottom: 1.2rem; }
    .metric-box { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; }
    .citation-badge { background-color: #EEF2FF; color: #4338CA; padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# Title & Subheader
st.markdown('<div class="main-title">🧠 Enterprise Document & PDF RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">High-Accuracy Q&A with Table Comprehension, Hybrid Search, Conversational Memory & Real-Time Streaming</div>', unsafe_allow_html=True)
st.markdown("---")

# Initialize Chatbot Engine
@st.cache_resource
def load_chatbot():
    return PDFRagChatbot()

chatbot = load_chatbot()

# Sidebar: Document Management & System Tuning
with st.sidebar:
    st.header("📁 Document Ingestion")
    st.markdown("Upload files of **any format** (`.pdf`, `.txt`, `.md`, `.csv`):")
    
    uploaded_files = st.file_uploader(
        "Select Documents",
        type=['pdf', 'txt', 'md', 'csv'],
        accept_multiple_files=True,
        help="Upload financial reports, annual filings, research papers, or documentation."
    )
    
    clear_before_upload = st.checkbox(
        "Reset index before indexing new files",
        value=True,
        help="If checked, clears older vectors from Pinecone before adding the new documents."
    )
    
    if st.button("🚀 Process & Index Documents", type="primary", use_container_width=True):
        if uploaded_files:
            with st.spinner("Parsing layouts, extracting 2D tables, and computing vector embeddings..."):
                saved_paths = []
                for uf in uploaded_files:
                    file_path = f"temp_{uf.name}"
                    with open(file_path, 'wb') as f:
                        f.write(uf.getbuffer())
                    saved_paths.append(file_path)
                
                try:
                    stats = chatbot.process_pdfs(saved_paths, clear_previous=clear_before_upload)
                    st.success(f"✅ Successfully indexed {len(saved_paths)} document(s)!")
                    st.session_state.doc_stats = stats
                    st.session_state.pdfs_processed = True
                except Exception as e:
                    st.error(f"❌ Ingestion error: {e}")
                
                # Cleanup temporary files
                for p in saved_paths:
                    if os.path.exists(p):
                        os.remove(p)
        else:
            st.error("⚠️ Please choose at least one document to upload.")

    st.markdown("---")
    st.subheader("⚙️ Search & Retrieval Tuning")
    top_k_val = st.slider(
        "Retrieval Depth (Top-k Chunks)",
        min_value=3,
        max_value=12,
        value=6,
        help="Number of candidate chunks retrieved from Pinecone and re-ranked using hybrid scoring."
    )
    
    # Real-time Pinecone Index Stats
    st.markdown("---")
    st.subheader("📊 Live Index Statistics")
    index_stats = chatbot.get_index_stats()
    st.markdown(f"""
    <div class="metric-box">
        <b>Indexed Vectors:</b> {index_stats.get('total_vectors', 0)}<br>
        <b>Vector Dimension:</b> {index_stats.get('dimension', 384)}<br>
        <b>Embedding Model:</b> all-MiniLM-L6-v2<br>
        <b>Hybrid Re-ranking:</b> Active (Semantic + Lexical)
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🗑️ Purge Vector Store", use_container_width=True):
        chatbot.clear_index()
        st.session_state.doc_stats = None
        st.warning("Vector database index cleared.")
        time.sleep(1)
        st.rerun()

# Main Chat Interface
st.header("💬 Conversational Document Assistant")

# Initialize chat messages
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display past messages
for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if message['role'] == 'assistant' and message.get('context'):
            with st.expander("📄 View Retrieved Source Chunks & Page Numbers"):
                st.markdown(message['context'])

# Query Input Box
if prompt := st.chat_input("Ask any question or follow-up about your documents..."):
    # Append user prompt
    st.session_state.messages.append({'role': 'user', 'content': prompt})
    with st.chat_message('user'):
        st.markdown(prompt)
    
    # Generate Assistant Response with Real-Time Streaming
    with st.chat_message('assistant'):
        token_stream, retrieved_context = chatbot.query_stream(
            prompt,
            chat_history=st.session_state.messages,
            top_k=top_k_val
        )
        
        # Stream response directly to UI
        full_response = st.write_stream(token_stream)
        
        # Display Source Citations
        if retrieved_context:
            with st.expander("📄 View Retrieved Source Chunks & Page Numbers"):
                st.markdown(retrieved_context)
                
        # Save assistant turn to session state
        st.session_state.messages.append({
            'role': 'assistant',
            'content': full_response,
            'context': retrieved_context
        })

# Chat Controls Footer
st.markdown("---")
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("🧹 Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
with c2:
    st.caption("⚡ **Vector Engine:** Pinecone Serverless (Cosine + BM25)")
with c3:
    st.caption("🤖 **Generative AI:** Google Gemini (Auto-Failover)")