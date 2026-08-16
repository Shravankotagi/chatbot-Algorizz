import os
import re
import time
from typing import List, Tuple, Dict, Any, Optional
from dotenv import load_dotenv
import pdfplumber
import PyPDF2
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import google.generativeai as genai

load_dotenv()


class UniversalTextSplitter:
    """
    Universal hierarchical splitter supporting dense tables, code, paragraphs, and free text.
    Preserves tables intact as atomic markdown blocks and splits narrative text gracefully.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        # Check if text contains atomic [TABLE] blocks
        if "[TABLE]" in text and "[/TABLE]" in text:
            chunks = []
            parts = re.split(r'(\[TABLE\].*?\[/TABLE\])', text, flags=re.DOTALL)
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if part.startswith("[TABLE]") and part.endswith("[/TABLE]"):
                    # Table block: keep intact or split if excessively huge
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
    Universal extractor that handles PDFs, text files, markdown files, and complex multi-column documents.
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
            print(f"Error loading text document {file_path}: {e}")
        return pages

    @staticmethod
    def _extract_pdf(pdf_path: str) -> List[Dict[str, Any]]:
        pages_content = []
        
        # Primary Engine: pdfplumber for table and layout awareness
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    page_num = page_idx + 1
                    page_sections = []
                    tables_count = 0
                    
                    # 1. Extract tabular structures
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
                    
                    # 2. Extract standard page text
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
            print(f"pdfplumber encountered error on {pdf_path}: {e}. Trying PyPDF2...")
            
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
        
        # Models & Splitters
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.text_splitter = UniversalTextSplitter(chunk_size=1000, chunk_overlap=150)
        self.extractor = UniversalDocumentExtractor()
        
        # Google Gemini LLM with fallback models
        google_api_key = os.getenv('GOOGLE_API_KEY')
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set in environment variables.")
        genai.configure(api_key=google_api_key)
        
        # We define a resilient model chain: flash-lite -> flash -> pro
        self.model_candidates = ['gemini-2.5-flash-lite', 'gemini-2.5-flash', 'gemini-1.5-flash']
        self.primary_model_name = 'gemini-2.5-flash-lite'
    
    def clear_index(self):
        """Clear all vectors from the index safely"""
        try:
            self.index.delete(delete_all=True)
            print("Cleared previous vectors from Pinecone index.")
        except Exception as e:
            print(f"Note on clear_index: {e}")
    
    def process_pdfs(self, file_paths: List[str], clear_previous: bool = True) -> Dict[str, Any]:
        """
        Process any uploaded PDF, text, or documentation files and index into Pinecone.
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
                
                # Split text into high-coherence semantic chunks
                page_chunks = self.text_splitter.split_text(page_text)
                for chunk_idx, chunk in enumerate(page_chunks):
                    all_chunks.append(chunk)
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
            print("No text chunks could be extracted from the provided files.")
            return stats
            
        # Generate dense embeddings
        print(f"Generating embeddings for {len(all_chunks)} chunks...")
        embeddings = self.embedding_model.encode(all_chunks, batch_size=32, show_progress_bar=False)
        
        # Prepare vectors for Pinecone
        vectors = []
        for i, (embedding, metadata) in enumerate(zip(embeddings, metadata_list)):
            vectors.append({
                'id': f'vec_{i}_{metadata["chunk_id"]}',
                'values': embedding.tolist(),
                'metadata': metadata
            })
            
        # Upload in batches of 100
        print(f"Uploading {len(vectors)} vectors to Pinecone...")
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)
            
        print(f"Successfully processed and indexed {len(vectors)} chunks across {len(file_paths)} files!")
        return stats
    
    def query(self, question: str, top_k: int = 6) -> Tuple[str, str]:
        """
        Query across all indexed documents with semantic retrieval and multi-model failover.
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode(question).tolist()
        
        # Query Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        matches = results.get('matches', [])
        if not matches:
            return "The provided documents do not contain relevant information for this query.", ""
            
        # Structure context blocks with source, page, and similarity scores
        context_blocks = []
        for match in matches:
            meta = match.get('metadata', {})
            source = meta.get('source', 'Document')
            page = meta.get('page', 1)
            text = meta.get('text', '')
            score = round(match.get('score', 0.0), 3)
            context_blocks.append(f"[Source: {source} | Page {page} | Relevance: {score}]\n{text}")
            
        formatted_context = "\n\n---\n\n".join(context_blocks)
        
        prompt = f"""You are an expert document analysis and question-answering AI assistant.
Answer the user's question accurately, clearly, and thoroughly based ONLY on the provided document context below.

Instructions:
1. Strict Grounding: Answer using only facts directly mentioned in the context. If the information is not present or cannot be determined from the context, state clearly: "The provided context does not contain this information." Do NOT hallucinate.
2. Financial & Data Precision: Preserve exact figures, metrics, currencies, percentages, and table headers. If tabular data is referenced, format your answer clearly with Markdown tables or bullet points.
3. Multi-Document Awareness: If the question involves information from multiple pages or documents, synthesize the facts cleanly and cite the respective sources and page numbers.

Document Context:
{formatted_context}

Question: {question}

Answer:"""
        
        # Multi-model resilient generation
        for model_name in self.model_candidates:
            try:
                llm = genai.GenerativeModel(model_name)
                response = llm.generate_content(prompt)
                if response and response.text:
                    return response.text.strip(), formatted_context
            except Exception as e:
                err_str = str(e)
                print(f"Model {model_name} failed: {err_str[:80]}. Falling back...")
                time.sleep(1)
                
        return "The AI generation service is temporarily busy. Please try again shortly.", formatted_context


if __name__ == "__main__":
    bot = PDFRagChatbot()
    print("Universal PDF & Document RAG Chatbot ready!")