import json
import os
from neo4j import GraphDatabase

# --- Configuration ---
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "testpassword")
HIERARCHY_FILE = "./essentials/hierarchy_store.json"
TRIPLETS_FILE = "./essentials/final_triplets_knowledge_graph.jsonl"

driver = GraphDatabase.driver(URI, auth=AUTH)

def insert_file(tx, name):
    query = "MERGE (f:File {name: $name})"
    tx.run(query, name=name)

def insert_chunk(tx, chunk_id, text, source_file):
    query = """
    MATCH (f:File {name: $source_file})
    MERGE (c:Chunk {chunk_id: $chunk_id})
    SET c.text = $text
    MERGE (f)-[:HAS_CHUNK]->(c)
    """
    tx.run(query, chunk_id=chunk_id, text=text, source_file=source_file)

def insert_triplet(tx, t):
    if t.get("status") == "skipped":
        return

    # Cypher query with standard // comments (not #)
    query = """
    MATCH (c:Chunk {chunk_id: $source_chunk_id})
    MERGE (s:Entity {name: $subject})
    MERGE (o:Entity {name: $object})
    MERGE (s)-[r:RELATED]->(o)
    SET r.predicate = $relation,
        r.triplet_id = $triplet_id,
        r.source = $source
    MERGE (c)-[:MENTIONS]->(s)
    MERGE (c)-[:MENTIONS]->(o)
    """
    tx.run(query, 
           source_chunk_id=t.get("source_chunk_id"),
           subject=t.get("subject"),
           object=t.get("object"),
           relation=t.get("relation"), 
           triplet_id=t.get("triplet_id"),
           source=t.get("source"))

def run_ingestion():
    with driver.session() as session:
        # 1. Process Hierarchy
        print(f"[*] Loading hierarchy from {HIERARCHY_FILE}...")
        try:
            with open(HIERARCHY_FILE, "r", encoding="utf-16") as f:
                hierarchy = json.load(f)
        except:
            with open(HIERARCHY_FILE, "r", encoding="utf-8") as f:
                hierarchy = json.load(f)

        for file_key, file_data in hierarchy.items():
            chunks = file_data.get("chunks", [])
            if not chunks: continue
            source_file = chunks[0]["metadata"]["source"]
            session.execute_write(insert_file, source_file)
            for chunk in chunks:
                session.execute_write(insert_chunk, chunk["id"], chunk["text"], source_file)

        # 2. Process Triplets (.jsonl format)
        print(f"[*] Processing triplets from {TRIPLETS_FILE}...")
        if os.path.exists(TRIPLETS_FILE):
            # Using errors="ignore" and strict line-by-line parsing
            with open(TRIPLETS_FILE, "r", encoding="utf-16", errors="ignore") as f:
                line_no = 0
                for line in f:
                    line_no += 1
                    clean_line = line.strip()
                    
                    # Skip empty lines or list structural artifacts
                    if not clean_line or clean_line in ["[", "]", "],"]:
                        continue
                        
                    try:
                        triplet_data = json.loads(clean_line)
                        session.execute_write(insert_triplet, triplet_data)
                    except json.JSONDecodeError:
                        # This skips the "incomplete line" and logs it
                        print(f"    [!] Skipping malformed data on line {line_no}")
                        continue
        
    print("✅ Ingestion Complete.")

if __name__ == "__main__":
    run_ingestion()
    driver.close()