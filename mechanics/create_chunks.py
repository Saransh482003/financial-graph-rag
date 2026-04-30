import os
import re
import json
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
import tiktoken

# Tokenizer setup
_TOKENIZER = tiktoken.get_encoding("cl100k_base")

def _token_length(txt: str) -> int:
    return len(_TOKENIZER.encode(txt or ""))

load_dotenv()

# Strategy: Use Headers to keep sections together, then Recursive for size limit
HEADERS_TO_SPLIT_ON = [
    ("##", "Section"),
    ("###", "SubSection"),
    ("_**", "Note_Header"), # Common in pymupdf4llm for financial notes
]

OUTPUT_DIR = os.getenv("ESSENTIAL_DIR", "./essentials")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

def preprocess_audit_text(text: str) -> str:
    """Refined cleaning for financial data."""
    if not text:
        return ""

    t = text
    # 1. Remove picture placeholders and metadata noise
    t = re.sub(r"==> picture \[.*?\] intentionally omitted <==", "", t)
    
    # 2. Normalize whitespace but keep table structure (pipes and newlines)
    t = re.sub(r"[ \t\f\v]+", " ", t)
    
    # 3. Fix spaced decimals (4 . 82 -> 4.82) - critical for financial accuracy
    t = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", t)

    # 4. Remove ONLY citation brackets like [1], but NOT table numbers
    # We look for brackets followed by a newline or space at the end of a sentence
    t = re.sub(r"\[\d{1,2}\](?=\s|$)", "", t)

    return t.strip()

def create_hierarchical_chunks(md_content, source_name):
    """Splits text by Markdown headers first, then applies recursive splitting."""
    
    # Preprocess
    cleaned_md = preprocess_audit_text(md_content)
    
    # Step 1: Split by Markdown Headers
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS_TO_SPLIT_ON)
    header_splits = md_splitter.split_text(cleaned_md)
    
    # Step 2: Recursive Split for large sections
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=_token_length,
        separators=["\n\n", "\n", "|", ". ", " "] # Added | to respect table rows
    )
    
    final_chunks = []
    indexer = 0
    
    for section in header_splits:
        sub_chunks = text_splitter.split_text(section.page_content)
        
        for sub_text in sub_chunks:
            # Combine header metadata for context
            context = " > ".join([v for k, v in section.metadata.items()])
            
            final_chunks.append({
                "id": f"chunk_{indexer}",
                "text": sub_text, # KEEP CASING for better Entity Extraction
                "metadata": {
                    "source": source_name,
                    "section_context": context,
                    "chunk_index": indexer
                }
            })
            indexer += 1
            
    return final_chunks

# Application Loop
# Assuming your input group_chunks.json is a list of { "text": "...", "source": "..." }
with open(os.path.join(OUTPUT_DIR, "group_chunks.json"), "r", encoding="utf-16") as f:
    doc_corpus = json.loads(f.read())
    
    chunk_store = {}
    for i, file_content in enumerate(doc_corpus):
        file_key = f"file_{i}"
        chunks = create_hierarchical_chunks(file_content["text"], file_content["source"])
        
        chunk_store[file_key] = {
            "chunks": chunks,
            "source": file_content["source"]
        }

# Save to Hierarchy Store
with open(os.path.join(OUTPUT_DIR, "hierarchy_store.json"), "w", encoding="utf-16") as out_f:
    json.dump(chunk_store, out_f, ensure_ascii=False, indent=4)