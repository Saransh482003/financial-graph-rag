import os
import json
import time
import sys
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

# Import the retrieval function you just created
from retreival_mechs import retrieve_graph_context

load_dotenv()

# --- LLM Initialization ---
# Using the same configuration as your triplet extractor
llm = ChatOpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY"),
    model="gpt-oss:20b-cloud",
    temperature=0.1,  # Low temperature for factual accuracy
)

def format_context(retrievals):
    """Format financial graph results into a structured context string."""
    if not retrievals or isinstance(retrievals, str):
        return "No relevant context found in the financial knowledge graph."
    
    context_str = ""
    for r in retrievals:
        context_str += f"\n💰 ENTITY: {r.get('entity', 'Unknown')}\n"

        # Handle dynamic queries
        for key, data in r.items():
            if key == 'entity' or not data:
                continue
                
            context_str += f"  🔹 {key.upper().replace('_', ' ')}:\n"
            
            for item in data:
                if key == 'entity_facts' or key == 'cross_entity_link':
                    context_str += f"    • {item.get('source')} —[{item.get('relation', item.get('connection'))}]—> {item.get('target', item.get('entity2'))} (Source: {item.get('provenance', item.get('source'))})\n"
                elif key == 'supporting_chunks':
                    text_preview = item.get('text', '').strip().replace('\n', ' ')
                    context_str += f"    • [Chunk {item.get('chunk_id')}]: \"{text_preview}\"\n"
                elif key == 'multi_hop_path':
                    entities = " -> ".join(item.get('entities', []))
                    relations = " -> ".join(item.get('relations', []))
                    context_str += f"    • Path: {entities} (Relations: {relations})\n"
                elif key == 'financial_time_series':
                    context_str += f"    • {item.get('year')}: {item.get('metric')} = {item.get('amount')} (Source: {item.get('source')})\n"
                elif key == 'document_structure':
                    context_str += f"    • Document: {item.get('document')} (Frequency: {item.get('frequency')})\n"
                elif key == 'semantic_expansion':
                    context_str += f"    • Related: {item.get('related_concept')} (Co-occurrence: {item.get('co_occurrence_strength')})\n"
                elif key == 'global_summary':
                    context_str += f"    • {item.get('metric')} —[{item.get('type')}]—> {item.get('value')}\n"
                else:
                    # Fallback for unexpected keys
                    context_str += f"    • {item}\n"

    return context_str

def get_answer_from_oss_model(question, retrievals):
    """Queries the gpt-oss:20b model with Graph-RAG context."""
    context = format_context(retrievals)

    system_prompt = (
        "You are a Senior Financial Auditor and Data Analyst. "
        "Your task is to answer questions based on a Knowledge Graph built from audit reports.\n\n"
        "STRICT GUIDELINES:\n"
        "1. Use ONLY the provided 'Verified Facts' and 'Audit Text Excerpts' below.\n"
        "2. If the data is missing or doesn't cover the year requested, state that clearly.\n"
        "3. When referencing a number, mention the source document (e.g., 'Per the 2024 Audit Report...').\n"
        "4. Structure your response with clear headings: 'Summary', 'Financial Details', and 'Data Provenance'.\n"
    )

    prompt = f"""{system_prompt}
### QUESTION:
{question}

### RETRIEVED CONTEXT:
{context}

### FINAL AUDIT RESPONSE:"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content.strip()
    except Exception as e:
        return f"❌ Error calling gpt-oss model: {str(e)}"

def start_interactive_cli():
    """Main CLI Loop."""
    print("\n" + "="*60)
    print("📈 FINANCIAL GRAPH-RAG ADVISOR (GPT-OSS:20B)")
    print("="*60)
    print("Ask about metrics, entities, or year-over-year comparisons.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("❓ Query: ").strip()
        if query.lower() in ['exit', 'quit', 'q']:
            break
        if not query:
            continue

        print("🔍 Searching Knowledge Graph...")
        start_time = time.time()
        
        # 1. Retrieve from Neo4j
        retrievals_result = retrieve_graph_context(query)
        
        if isinstance(retrievals_result, tuple) and len(retrievals_result) == 2:
            retrievals, selected_queries = retrievals_result
        else:
            retrievals = retrievals_result

        # 2. Generate with LLM
        print("🤖 Analyzing with GPT-OSS:20B...")
        answer = get_answer_from_oss_model(query, retrievals)
        
        total_time = time.time() - start_time

        print("\n" + "—"*60)
        print(answer)
        print("—"*60)
        print(f"⏱️  Processed in {total_time:.2f}s | Entities found: {len(retrievals) if isinstance(retrievals, list) else 0}")
        
        # Quick Debug option
        debug = input("\nView raw context? (y/n): ").lower()
        if debug == 'y':
            print(format_context(retrievals))
        print("\n")

if __name__ == "__main__":
    start_interactive_cli()