import streamlit as st
import os
from pdf_rag_chatbot import PDFRagChatbot

# Page configuration
st.set_page_config(
    page_title="Universal Document & PDF RAG Chatbot",
    page_icon="📑",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1E293B; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.1rem; color: #64748B; margin-bottom: 1.5rem; }
    .metric-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px; }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">📑 Universal Document & PDF RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Accurate Q&A over Any PDF, Financial Statements, Technical Documentation, Reports & Text Files</div>', unsafe_allow_html=True)
st.markdown("---")

# Initialize Chatbot instance
@st.cache_resource
def load_chatbot():
    return PDFRagChatbot()

chatbot = load_chatbot()

# Sidebar: Document Management & Settings
with st.sidebar:
    st.header("📁 Document Ingestion")
    st.markdown("Upload one or multiple documents of **any format** (PDF, TXT, Markdown, CSV):")
    
    uploaded_files = st.file_uploader(
        "Choose files",
        type=['pdf', 'txt', 'md', 'csv'],
        accept_multiple_files=True,
        help="Upload any PDF report, financial statement, research paper, or documentation file."
    )
    
    # Advanced Retrieval Settings
    st.markdown("---")
    st.subheader("⚙️ Search & Retrieval Tuning")
    top_k_val = st.slider(
        "Context Retrieval Depth (Top-k)",
        min_value=3,
        max_value=12,
        value=6,
        help="Controls how many relevant chunks to retrieve from Pinecone. Higher values (6-10) ensure complex tables and multi-page topics are fully retrieved."
    )
    
    if st.button("🔄 Process & Index Documents", type="primary", use_container_width=True):
        if uploaded_files:
            with st.spinner("Extracting text, tables, and generating vector embeddings..."):
                saved_paths = []
                for uf in uploaded_files:
                    file_path = f"temp_{uf.name}"
                    with open(file_path, 'wb') as f:
                        f.write(uf.getbuffer())
                    saved_paths.append(file_path)
                
                try:
                    stats = chatbot.process_pdfs(saved_paths)
                    st.success(f"✅ Successfully indexed {len(saved_paths)} document(s)!")
                    st.session_state.doc_stats = stats
                    st.session_state.pdfs_processed = True
                except Exception as e:
                    st.error(f"❌ Error processing documents: {e}")
                
                # Cleanup temporary files
                for p in saved_paths:
                    if os.path.exists(p):
                        os.remove(p)
        else:
            st.error("⚠️ Please select at least one document to upload.")
            
    # Display Index Stats if available
    if 'doc_stats' in st.session_state:
        st.markdown("---")
        st.subheader("📊 Document Statistics")
        stats = st.session_state.doc_stats
        st.write(f"📄 **Total Pages:** {stats.get('total_pages', 0)}")
        st.write(f"📊 **Tables Extracted:** {stats.get('total_tables', 0)}")
        st.write(f"🧩 **Semantic Chunks:** {stats.get('total_chunks', 0)}")
        
        with st.expander("View Indexed Files"):
            for f in stats.get("files", []):
                st.markdown(f"- **{f['name']}** ({f['pages']} pgs, {f['tables']} tables, {f['chunks']} chunks)")

# Main Chat Interface
st.header("💬 Chat & Document Analysis")

if 'messages' not in st.session_state:
    st.session_state.messages = []

# Show guidance if no files processed yet
if not st.session_state.get('pdfs_processed', False):
    st.info("💡 You can upload your PDF/documentation files via the sidebar or ask questions about existing indexed documents.")

# Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if message['role'] == 'assistant' and message.get('context'):
            with st.expander("📄 View Retrieved Source Chunks & Page Numbers"):
                st.markdown(message['context'])

# Query Input
if prompt := st.chat_input("Ask any question about the uploaded document(s)..."):
    # Append user prompt
    st.session_state.messages.append({'role': 'user', 'content': prompt})
    with st.chat_message('user'):
        st.markdown(prompt)
    
    # Assistant Response
    with st.chat_message('assistant'):
        with st.spinner("🔍 Retrieving context from Pinecone and synthesizing response..."):
            try:
                answer, context = chatbot.query(prompt, top_k=top_k_val)
                st.markdown(answer)
                
                if context:
                    with st.expander("📄 View Retrieved Source Chunks & Page Numbers"):
                        st.markdown(context)
                
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': answer,
                    'context': context
                })
            except Exception as e:
                err_msg = f"❌ Error: {e}"
                st.error(err_msg)
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': err_msg
                })

# Footer
st.markdown("---")
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
with c2:
    st.caption("⚡ **Vector Engine:** Pinecone Serverless")
with c3:
    st.caption("🤖 **Generative AI:** Google Gemini 2.5 Flash")