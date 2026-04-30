import os
import json
import re
import time as _time
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


llm = ChatOpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY"),
    model="gpt-oss:20b-cloud", # Ensure this matches your local Ollama model name
    temperature=0,
)

def parse_clean_json(raw_text):
    # 1. Regex to find the first '[' and last ']' 
    # This ignores any text, <think> blocks, or ```json wrappers around the list.
    match = re.search(r'(\[.*\])', raw_text, re.DOTALL)
    
    if match:
        clean_json_str = match.group(1)
        try:
            return json.loads(clean_json_str)
        except json.JSONDecodeError as e:
            # Fallback for trailing commas: removes commas just before a closing bracket
            fixed_str = re.sub(r',\s*([\]}])', r'\1', clean_json_str)
            try:
                return json.loads(fixed_str)
            except Exception:
                print(f"Permanent JSON error: {e}")
                return None
    
    print("No JSON list found in output.")
    return None

def extract_triplets(text):
    # We pass the Year explicitly so the model doesn't hallucinate it
    messages = [
        # SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""
### SYSTEM ROLE
You are a Financial Data Engineer. Your task is to convert unstructured Audit Report text into a structured JSON format for a Knowledge Graph.

### CONSTRAINTS
1. ONLY use the following Predicates: [HAS_METRIC, HAS_VALUE, FOR_YEAR, IMPACTS, GUARANTEES, PROVIDES_SUPPORT, LOCATED_IN, SUBSIDIARY_OF].
2. NORMALIZE Subject names. Use the full legal entity name (e.g., 'Central Port, L.L.C.') instead of 'The Company'.
3. ACCURACY: If a number is not explicitly in the text, do not invent it.
4. FORMAT: Return ONLY a valid JSON list. No conversational filler.

### EXAMPLES
Input: "The Company reported revenue of $49.2 million for the year ended December 31, 2024."
Output: [
  {{"subject": "Central Port, L.L.C.", "predicate": "HAS_METRIC", "object": "Revenue"}},
  {{"subject": "Revenue", "predicate": "HAS_VALUE", "object": "49200000"}},
  {{"subject": "49200000", "predicate": "FOR_YEAR", "object": "2024"}}
]

Input: "Note 3: The Company has a note payable of $153,000,000 as of 2024."
Output: [
  {{"subject": "Central Port, L.L.C.", "predicate": "HAS_METRIC", "object": "Note Payable"}},
  {{"subject": "Note Payable", "predicate": "HAS_VALUE", "object": "153000000"}},
  {{"subject": "153000000", "predicate": "FOR_YEAR", "object": "2024"}}
]

### TARGET TEXT FOR EXTRACTION
{text}

### FINAL JSON OUTPUT:
""")
    ]

    response = llm.invoke(messages)
    return json.loads(response.content)


INPUT_FILE = './essentials/hierarchy_store.json'
OUTPUT_FILE = './essentials/final_triplets_knowledge_graph.jsonl'

def process_incrementally():
    # 1. Load Hierarchy Data
    with open(INPUT_FILE, 'r', encoding='utf-16') as f:
        hierarchy_data = json.load(f)

    # 2. Resuming Logic: Identify already processed chunks
    processed_chunk_ids = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-16') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    # We track which chunks are done to avoid duplicates on resume
                    processed_chunk_ids.add(entry.get('source_chunk_id'))
                except: continue
        print(f"[*] Resuming session. {len(processed_chunk_ids)} chunks already completed.")

    # 3. Process and Write Incrementally
    print(f"[*] Starting extraction pipeline...")
    
    # Open in APPEND mode ('a')
    with open(OUTPUT_FILE, 'a', encoding='utf-16') as out_f:
        for file_key, file_val in hierarchy_data.items():
            file_name = file_val.get('chunks', [{}])[0].get('metadata', {}).get('source', file_key)
            print(f"\n>>> Entering File: {file_name}")
            
            chunks = file_val.get('chunks', [])
            for i, chunk in enumerate(chunks):
                chunk_id = chunk.get('id')
                
                # Check if we should skip this chunk
                if chunk_id in processed_chunk_ids:
                    continue

                # LOGGING: Current progress
                print(f"    [Chunk {i+1}/{len(chunks)}] Processing ID: {chunk_id}...", end=" ", flush=True)

                text = chunk.get('text', '')
                metadata = chunk.get('metadata', {})
                
                start_time = _time.time()
                triplets = extract_triplets(text)
                duration = _time.time() - start_time

                if triplets:
                    for idx, t in enumerate(triplets):
                        record = {
                            "subject": t.get("subject"),
                            "relation": t.get("predicate"),
                            "object": t.get("object"),
                            "source": metadata.get("source"),
                            "triplet_id": f"{chunk_id}_{idx}",
                            "source_chunk_id": chunk_id # Used for the resume check
                        }
                        # WRITE ON THE GO
                        out_f.write(json.dumps(record) + "\n")
                    
                    # Force write to disk so it's saved even if script is killed
                    out_f.flush()
                    print(f"Done ({len(triplets)} triplets, {duration:.1f}s)")
                else:
                    print(f"Skipped (No triplets found)")

                # Prevent API throttling
                _time.sleep(0.2)

    print(f"\n[*] Extraction Complete. Output saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_incrementally()

    
# table_data = """|Revenues<br>Costs and expenses:<br>Operating costs<br>Depreciation and amortization<br>General and administrative<br>Total costs and expenses<br>Income (loss) from operations<br>Other income (expense):<br>Interest and other income<br>Interest expense<br>Total other (expense) income<br>Income (loss) before equity in earnings of<br>unconsolidated subsidiaries<br>Equity in earnings of consolidated subsidiaries<br>Equity in earnings of unconsolidated subsidiary<br>Net income (loss)|**Central**<br>**Martin**<br>**Offshore**<br>**Fourchon**<br>**Fourchon**<br>**Central**<br>**Intercompany**<br>**Port, L.L.C.**<br>**C-Port,**<br>**C-Port 2,**<br>**C-Port 3,**<br>**C-Terminal,**<br>**Holdings,**<br>**Support**<br>**C-Safety,**<br>**Base,**<br>**Heavy**<br>**Port,**<br>**Elimination**<br>**Consolidated**<br>**L.L.C.**<br>**L.L.C.**<br>**L.L.C.**<br>**L.L.C.**<br>**L.L.C.**<br> **Services, L.L.C.**<br>**L.L.C.**<br>**L.L.C.**<br>**Lift, L.L.C.**<br>**L.L.C.**<br>**Total**<br>**Entries**<br>**Financials**|\n|---|---|\n||242,624,365<br>$ 22,181,596<br>$ 128,053,866<br>$ 13,527,186<br>$ 15,664,091<br>$ 7,755,516<br>$ 240,237<br>$ –<br>$ 5,140,195<br>$ –<br>$ 435,187,052<br>$ 720,122<br>$ 435,907,174<br>$ 231,821,783<br>16,755,261<br>104,447,751<br>5,107,017<br>4,324,615<br>2,488,776<br>82,231<br>–<br>1,427,972<br>–<br>366,455,406<br>720,122<br>367,175,528<br>3,577,055<br>206,835<br>3,460,343<br>1,136,828<br>2,271,733<br>61,803<br>–<br>93,557<br>1,175,794<br>–<br>11,983,948<br>–<br>11,983,948<br>4,361,782<br>1,831,518<br>2,936,744<br>996,478<br>2,159,151<br>1,106,751<br>2,558<br>–<br>971,382<br>5,256<br>14,371,620<br>–<br>14,371,620|\n||239,760,620<br>18,793,614<br>110,844,838<br>7,240,323<br>8,755,499<br>3,657,330<br>84,789<br>93,557<br>3,575,148<br>5,256<br>392,810,974<br>720,122<br>393,531,096|"""
# result = extract_triplets(table_data)
# print(result)