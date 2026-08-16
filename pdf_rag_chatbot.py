import os
import re
import time
import math
from typing import List, Tuple, Dict, Any, Optional, Iterator
from dotenv import load_dotenv
import pdfplumber
import PyPDF2
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import google.generativeai as genai

load_dotenv()


class UniversalTextSplitter:
    """
    Hierarchical text splitter that preserves structured tables and natural boundary semantics.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        # Check for atomic [TABLE] blocks
        if "[TABLE]" in text and "[/TABLE]" in text:
            chunks = []
            parts = re.split(r'(\[TABLE\].*?\[/TABLE\])', text, flags=re.DOTALL)
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if part.startswith("[TABLE]") and part.endswith("[/TABLE]"):
                    # Preserve table intact if reasonable size, else split hierarchically
                    if len(part) <= self.chunk_size * 2:
                        chunks.append(part)
                    else:
                        chunks.extend(self._split_hierarchical(part, self.separators))
                else:
                    chunks.extend(self._split_hierarchical(part, self.separators))
            return chunks

        return self._split_hierarchical(text, self.separators)

    def _split_hierarchical(self, text: str, separators: List[str]) -> List[str]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        sep = separators[-1]
        for s in separators:
            if s == "":
                sep = ""
                break
            if s in text:
                sep = s
                break

        splits = text.split(sep) if sep != "" else list(text)
        chunks = []
        current_chunk = ""

        for piece in splits:
            item = piece + sep if sep != "" else piece
            if len(current_chunk) + len(item) <= self.chunk_size:
                current_chunk += item
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                if len(item) > self.chunk_size and len(separators) > 1:
                    sub_chunks = self._split_hierarchical(item, separators[1:])
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    overlap_len = min(self.chunk_overlap, len(current_chunk))
                    overlap_start = max(0, len(current_chunk) - overlap_len)
                    current_chunk = current_chunk[overlap_start:] + item

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks


class UniversalDocumentExtractor:
    """
    Extracts text, tables, and metadata across PDFs, Markdown, Text, and tabular files.
    """
    @staticmethod
    def extract_document(file_path: str) -> List[Dict[str, Any]]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.pdf':
            return UniversalDocumentExtractor._extract_pdf(file_path)
        elif ext in ['.txt', '.md', '.csv', '.json', '.log']:
            return UniversalDocumentExtractor._extract_plain_text(file_path)
        else:
            return UniversalDocumentExtractor._extract_plain_text(file_path)

    @staticmethod
    def _extract_plain_text(file_path: str) -> List[Dict[str, Any]]:
        pages = []
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()
            if content.strip():
                pages.append({'page_num': 1, 'text': content.strip(), 'tables_count': 0})
        except Exception as e:
            print(f"Error loading text file {file_path}: {e}")
        return pages

    @staticmethod
    def _extract_pdf(pdf_path: str) -> List[Dict[str, Any]]:
        pages_content = []
        
        # Primary Engine: pdfplumber
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    page_num = page_idx + 1
                    page_sections = []
                    tables_count = 0
                    
                    # 1. Structured Tables
                    try:
                        tables = page.extract_tables()
                        if tables:
                            for table in tables:
                                clean_rows = []
                                for row in table:
                                    if row and any(cell is not None and str(cell).strip() for cell in row):
                                        clean_rows.append([str(c).strip().replace('\n', ' ') if c is not None else '' for c in row])
                                
                                if len(clean_rows) >= 2:
                                    tables_count += 1
                                    headers = clean_rows[0]
                                    header_line = "| " + " | ".join(headers) + " |"
                                    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
                                    data_lines = ["| " + " | ".join(r) + " |" for r in clean_rows[1:]]
                                    md_table = "\n".join([header_line, sep_line] + data_lines)
                                    page_sections.append(f"\n[TABLE]\n{md_table}\n[/TABLE]\n")
                    except Exception:
                        pass
                    
                    # 2. Page Text
                    try:
                        raw_text = page.extract_text(layout=False) or page.extract_text()
                        if raw_text:
                            cleaned = re.sub(r'[ \t]+', ' ', raw_text)
                            cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
                            page_sections.append(cleaned)
                    except Exception:
                        pass
                    
                    full_text = "\n\n".join(page_sections).strip()
                    if full_text:
                        pages_content.append({
                            'page_num': page_num,
                            'text': full_text,
                            'tables_count': tables_count
                        })
        except Exception as e:
            print(f"pdfplumber error on {pdf_path}: {e}. Trying PyPDF2 fallback...")
            
        # Fallback Engine: PyPDF2
        if not pages_content:
            try:
                with open(pdf_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    for idx, page in enumerate(reader.pages):
                        txt = page.extract_text()
                        if txt and txt.strip():
                            pages_content.append({
                                'page_num': idx + 1,
                                'text': txt.strip(),
                                'tables_count': 0
                            })
            except Exception as e2:
                print(f"PyPDF2 fallback also failed on {pdf_path}: {e2}")
                
        return pages_content


class PDFRagChatbot:
    def __init__(self, index_name: str = 'pdf-rag-chatbot'):
        # Initialize Pinecone
        pinecone_api_key = os.getenv('PINECONE_API_KEY')
        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is not set in environment variables.")
            
        self.pc = Pinecone(api_key=pinecone_api_key)
        self.index_name = index_name
        
        # Verify / Create Pinecone Index
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        if self.index_name not in existing_indexes:
            self.pc.create_index(
                name=self.index_name,
                dimension=384,
                metric='cosine',
                spec=ServerlessSpec(cloud='aws', region='us-east-1')
            )
        
        self.index = self.pc.Index(self.index_name)
        
        # Embedding model & splitters
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.text_splitter = UniversalTextSplitter(chunk_size=1000, chunk_overlap=150)
        self.extractor = UniversalDocumentExtractor()
        
        # Google Gemini LLM with auto-failover
        google_api_key = os.getenv('GOOGLE_API_KEY')
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set in environment variables.")
        genai.configure(api_key=google_api_key)
        
        self.model_candidates = ['gemini-2.5-flash-lite', 'gemini-2.5-flash', 'gemini-1.5-flash']
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Fetch real-time stats from Pinecone"""
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vectors": stats.get('total_vector_count', 0),
                "dimension": stats.get('dimension', 384)
            }
        except Exception as e:
            return {"total_vectors": 0, "dimension": 384, "error": str(e)}

    def clear_index(self):
        """Clear all vectors from the index"""
        try:
            self.index.delete(delete_all=True)
            print("Cleared previous vectors from Pinecone index.")
        except Exception as e:
            print(f"Note on clear_index: {e}")

    def process_pdfs(self, file_paths: List[str], clear_previous: bool = False) -> Dict[str, Any]:
        """
        Process and index one or more documents.
        If clear_previous is True, resets the index first.
        """
        if clear_previous:
            self.clear_index()
            time.sleep(1)
            
        all_chunks = []
        metadata_list = []
        stats = {
            "total_files": len(file_paths),
            "total_pages": 0,
            "total_tables": 0,
            "total_chunks": 0,
            "files": []
        }
        
        for file_path in file_paths:
            doc_name = os.path.basename(file_path)
            print(f"Extracting content from {doc_name}...")
            pages = self.extractor.extract_document(file_path)
            
            doc_chunks = 0
            doc_tables = sum(p.get('tables_count', 0) for p in pages)
            
            for page_data in pages:
                page_num = page_data['page_num']
                page_text = page_data['text']
                
                # Split text into chunks
                page_chunks = self.text_splitter.split_text(page_text)
                for chunk_idx, chunk in enumerate(page_chunks):
                    # Attach structural header to text payload
                    enriched_text = f"[Document: {doc_name} | Page {page_num}]\n{chunk}"
                    all_chunks.append(enriched_text)
                    doc_chunks += 1
                    metadata_list.append({
                        'text': chunk,
                        'source': doc_name,
                        'page': page_num,
                        'chunk_id': f"{doc_name}_p{page_num}_c{chunk_idx}"
                    })
            
            stats["total_pages"] += len(pages)
            stats["total_tables"] += doc_tables
            stats["files"].append({
                "name": doc_name,
                "pages": len(pages),
                "tables": doc_tables,
                "chunks": doc_chunks
            })
            
        stats["total_chunks"] = len(all_chunks)
        
        if not all_chunks:
            print("No text chunks extracted from provided files.")
            return stats
            
        # Generate dense embeddings
        print(f"Generating embeddings for {len(all_chunks)} chunks...")
        embeddings = self.embedding_model.encode(all_chunks, batch_size=32, show_progress_bar=False)
        
        # Prepare vectors
        vectors = []
        for i, (embedding, metadata) in enumerate(zip(embeddings, metadata_list)):
            vectors.append({
                'id': f'vec_{int(time.time())}_{i}_{metadata["chunk_id"]}',
                'values': embedding.tolist(),
                'metadata': metadata
            })
            
        # Upload in batches of 100
        print(f"Uploading {len(vectors)} vectors to Pinecone...")
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)
            
        print(f"Successfully indexed {len(vectors)} chunks across {len(file_paths)} file(s)!")
        return stats

    def contextualize_query(self, question: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        """
        If multi-turn chat history exists, condense follow-up into a standalone search query.
        """
        if not chat_history or len(chat_history) <= 1:
            return question

        # Build concise conversation transcript
        history_snippet = []
        for msg in chat_history[-4:-1]: # Last 3 previous turns
            role = "User" if msg.get('role') == 'user' else "Assistant"
            content = msg.get('content', '')[:200]
            history_snippet.append(f"{role}: {content}")
        
        history_text = "\n".join(history_snippet)
        
        prompt = f"""Given the chat history and latest question, rewrite the question into a clear, standalone search query that contains all necessary entities and context.
Do NOT answer the question. Only output the rewritten search query.

Chat History:
{history_text}

Latest Question: {question}

Standalone Query:"""

        for model_name in self.model_candidates:
            try:
                llm = genai.GenerativeModel(model_name)
                res = llm.generate_content(prompt)
                if res and res.text:
                    rewritten = res.text.strip().replace('"', '')
                    return rewritten
            except Exception:
                continue
                
        return question

    def _hybrid_rerank(self, matches: List[Dict[str, Any]], query_text: str) -> List[Dict[str, Any]]:
        """
        Ranks retrieved matches by blending dense cosine similarity with exact keyword overlap.
        """
        query_words = set(re.findall(r'\w+', query_text.lower()))
        stopwords = {"the", "a", "an", "is", "of", "and", "in", "to", "for", "with", "on", "at", "by", "what", "how", "who", "which"}
        key_terms = query_words - stopwords

        scored_matches = []
        for m in matches:
            dense_score = m.get('score', 0.0)
            text = m.get('metadata', {}).get('text', '').lower()
            
            # Lexical term frequency
            lexical_hits = sum(1 for term in key_terms if term in text)
            lexical_ratio = (lexical_hits / len(key_terms)) if key_terms else 0.0
            
            # Blended Hybrid Score: 70% Dense Semantic + 30% Lexical Keyword
            hybrid_score = (0.70 * dense_score) + (0.30 * lexical_ratio)
            scored_matches.append((hybrid_score, m))

        # Sort descending by hybrid score
        scored_matches.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored_matches]

    def _build_context_and_prompt(self, question: str, chat_history: Optional[List[Dict[str, str]]] = None, top_k: int = 6) -> Tuple[str, str]:
        # 1. Contextualize follow-up query if history exists
        search_query = self.contextualize_query(question, chat_history)
        
        # 2. Dense Vector Retrieval (fetch candidate pool top_k * 2)
        query_embedding = self.embedding_model.encode(search_query).tolist()
        results = self.index.query(
            vector=query_embedding,
            top_k=min(top_k * 2, 20),
            include_metadata=True
        )
        
        raw_matches = results.get('matches', [])
        if not raw_matches:
            return "", ""
            
        # 3. Hybrid Re-ranking & Deduplication
        ranked_matches = self._hybrid_rerank(raw_matches, search_query)[:top_k]
        
        # 4. Format Structured Context Blocks
        context_blocks = []
        for match in ranked_matches:
            meta = match.get('metadata', {})
            source = meta.get('source', 'Document')
            page = meta.get('page', 1)
            text = meta.get('text', '')
            score = round(match.get('score', 0.0), 3)
            context_blocks.append(f"[Source: {source} | Page {page} | Confidence: {score}]\n{text}")
            
        formatted_context = "\n\n---\n\n".join(context_blocks)
        
        # 5. Build Enterprise Grounded Prompt
        prompt = f"""You are an elite, highly precise enterprise document analysis and question-answering AI assistant.
Answer the user's question accurately, thoroughly, and factually based ONLY on the provided document context below.

Operational Instructions:
1. Strict Grounding: Use ONLY facts directly stated in the context. If the answer cannot be determined from the context, state: "The provided context does not contain this information." Do NOT hallucinate.
2. Financial & Data Precision: Preserve exact figures, metrics, currencies, percentages, and headers. If tabular data is present, format your answer cleanly using Markdown tables or concise bullet points.
3. Citations: Reference the source document and page number (e.g. `[Document: name.pdf, Page X]`) for key facts.
4. Conversational Continuity: If the question refers to prior conversation, synthesize seamlessly while adhering strictly to document facts.

Document Context:
{formatted_context}

Question: {question}

Answer:"""

        return formatted_context, prompt

    def query(self, question: str, chat_history: Optional[List[Dict[str, str]]] = None, top_k: int = 6) -> Tuple[str, str]:
        """
        Standard non-streaming question answering.
        """
        formatted_context, prompt = self._build_context_and_prompt(question, chat_history, top_k)
        if not formatted_context:
            return "The provided documents do not contain relevant information for this query.", ""
            
        for model_name in self.model_candidates:
            try:
                llm = genai.GenerativeModel(model_name)
                response = llm.generate_content(prompt)
                if response and response.text:
                    return response.text.strip(), formatted_context
            except Exception as e:
                time.sleep(1)
                continue
                
        return "The AI service is temporarily busy. Please retry your request in a moment.", formatted_context

    def query_stream(self, question: str, chat_history: Optional[List[Dict[str, str]]] = None, top_k: int = 6) -> Tuple[Iterator[str], str]:
        """
        Real-time token streaming generator for responsive UI.
        Yields text chunks as they arrive from the LLM.
        """
        formatted_context, prompt = self._build_context_and_prompt(question, chat_history, top_k)
        if not formatted_context:
            def empty_stream():
                yield "The provided documents do not contain relevant information for this query."
            return empty_stream(), ""

        def token_generator():
            success = False
            for model_name in self.model_candidates:
                for attempt in range(4):
                    try:
                        llm = genai.GenerativeModel(model_name)
                        stream = llm.generate_content(prompt, stream=True)
                        for chunk in stream:
                            if chunk.text:
                                yield chunk.text
                        success = True
                        break
                    except Exception as e:
                        err_msg = str(e)
                        if "429" in err_msg or "quota" in err_msg.lower() or "resourceexhausted" in err_msg.lower():
                            time.sleep((attempt + 1) * 2)
                        else:
                            break
                if success:
                    break
                    
            if not success:
                yield "The AI service is temporarily busy. Please retry your request in a moment."

        return token_generator(), formatted_context


if __name__ == "__main__":
    bot = PDFRagChatbot()
    print("Ideal Enterprise RAG Chatbot initialized successfully!")