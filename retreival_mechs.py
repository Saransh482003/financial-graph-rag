from neo4j import GraphDatabase
import json
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

# Initialize LLM for query routing
llm = ChatOpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY"),
    model="gpt-oss:20b-cloud", # Matches triplet_extractor or adjust as needed
    temperature=0,
)

driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "testpassword"))

# --- Query Definitions ---
QUERY_TEMPLATES = {
    "entity_facts": {
        "description": "Get factual triplets (relationships) directly connected to a specific financial entity (e.g. Revenue, EBITDA, Note Payable).",
        "query": """MATCH (e:Entity {name: $entity})-[r:RELATED]-(n:Entity)
RETURN e.name AS source, r.predicate AS relation, n.name AS target, r.source AS provenance
LIMIT $limit"""
    },
    "supporting_chunks": {
        "description": "Retrieve exact raw text chunks from documents that mention the specific entity.",
        "query": """MATCH (c:Chunk)-[:MENTIONS]->(e:Entity {name: $entity})
RETURN c.chunk_id AS chunk_id, c.text AS text, c.source AS source
LIMIT $limit"""
    },
    "multi_hop_path": {
        "description": "Find how an entity relates to other nodes indirectly (2 hops away). Good for dependencies and subsidiaries.",
        "query": """MATCH path = (e:Entity {name: $entity})-[*1..2]-(other:Entity)
RETURN [n IN nodes(path) | n.name] AS entities, [r IN relationships(path) | type(r)] AS relations
LIMIT $limit"""
    },
    "financial_time_series": {
        "description": "Retrieve values for a metric across different years (e.g., Net Income in 2023 vs 2024).",
        "query": """
        MATCH (metric:Entity {name: $entity})-[:RELATED]->(value:Entity)-[:RELATED]->(year:Entity)
        WHERE year.name =~ '20\d{2}'
        RETURN metric.name AS metric, value.name AS amount, year.name AS year, value.source AS source
        ORDER BY year.name DESC
        LIMIT $limit
        """
    },

    "document_structure": {
        "description": "Find which financial statements or report sections contain a specific entity (Lineage).",
        "query": """
        MATCH (f:File)-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity {name: $entity})
        RETURN f.name AS document, collect(DISTINCT c.chunk_id) AS relevant_chunks, count(c) AS frequency
        ORDER BY frequency DESC
        """
    },

    "semantic_expansion": {
        "description": "Find entities that are semantically similar or appear in the same context as the target entity.",
        "query": """
        MATCH (e:Entity {name: $entity})<-[:MENTIONS]-(c:Chunk)-[:MENTIONS]->(similar:Entity)
        WHERE e <> similar
        RETURN similar.name AS related_concept, count(c) AS co_occurrence_strength
        ORDER BY co_occurrence_strength DESC
        LIMIT $limit
        """
    },

    "cross_entity_link": {
        "description": "Find the direct connection between two specific financial concepts (e.g., how 'Revenue' relates to 'Accounts Receivable').",
        "query": """
        MATCH (e1:Entity {name: $entity1})-[r:RELATED]-(e2:Entity {name: $entity2})
        RETURN e1.name AS entity1, r.predicate AS connection, e2.name AS entity2, r.source AS source
        """
    },

    "global_summary": {
        "description": "Get the top financial metrics and their values for a specific year to provide an overview.",
        "query": """
        MATCH (y:Entity {name: $year})<-[:RELATED]-(val:Entity)<-[r:RELATED]-(metric:Entity)
        WHERE NOT metric.name =~ '20\d{2}'
        RETURN metric.name AS metric, val.name AS value, r.predicate AS type
        ORDER BY metric.name ASC
        LIMIT $limit
        """
    }
}

def select_queries_from_llm(user_question, context_entities):
    prompt_text = f"""
You are an expert Graph Query Router. We have a set of Neo4j query templates.
Available queries:
{json.dumps([{k: v['description']} for k, v in QUERY_TEMPLATES.items()], indent=2)}

Entities detected in user query: {context_entities}
User Question: "{user_question}"

Which queries are most relevant to answer the user question? 
Return ONLY a valid JSON list of strings containing exactly the query keys you want to use.
Example: ["entity_facts", "supporting_chunks"]
"""
    try:
        response = llm.invoke([SystemMessage(content=prompt_text)])
        import re
        match = re.search(r'(\[.*\])', response.content, re.DOTALL)
        if match:
            return json.loads(match.group(1))
    except Exception as e:
        print(f"Fallback to default queries due to error: {e}")
    return ["entity_facts", "supporting_chunks"]

# --- 1. Entity Search (Uses the index we created above) ---
def search_entities(question, limit=5):
    # This finds entities whose names are similar to words in the question
    query = """
    CALL db.index.fulltext.queryNodes('entityIndex', $q) YIELD node, score
    RETURN node.name AS entity, score
    ORDER BY score DESC LIMIT $limit
    """
    with driver.session() as session:
        # We add a fuzzy search operator '~' to each word for better matching
        fuzzy_q = " ".join([f"{word}~" for word in question.split() if len(word) > 3])
        result = session.run(query, q=fuzzy_q if fuzzy_q else question, limit=limit)
        return [record.data() for record in result]

# --- 2. Expand Neighborhood (Adjusted for our 'RELATED' schema) ---
def expand_entity(entity, limit=20):
    query = """
    MATCH (e:Entity {name: $entity})-[r:RELATED]-(n:Entity)
    RETURN e.name AS source, 
           r.predicate AS relation, 
           n.name AS target, 
           r.source AS provenance
    LIMIT $limit
    """
    with driver.session() as session:
        result = session.run(query, entity=entity, limit=limit)
        return [record.data() for record in result]

# --- 3. Retrieve Supporting Chunks (Adjusted for 'MENTIONS' label) ---
def get_chunks_for_entity(entity, limit=3):
    query = """
    MATCH (c:Chunk)-[:MENTIONS]->(e:Entity {name: $entity})
    RETURN c.chunk_id AS chunk_id, c.text AS text, c.source AS source
    LIMIT $limit
    """
    with driver.session() as session:
        result = session.run(query, entity=entity, limit=limit)
        return [record.data() for record in result]

# --- 4. Unified Graph-RAG Retrieval ---
def retrieve_graph_context(question):
    print(f"[*] Analyzing question: {question}")
    
    # Step A: Find the core financial entities mentioned
    entities_result = search_entities(question, limit=5)
    if not entities_result:
        return "No relevant entities found in Knowledge Graph."
    
    entity_names = [e["entity"] for e in entities_result]
    print(f"    > Found Entities: {entity_names}")

    # Step B: LLM Query Selection
    selected_query_keys = select_queries_from_llm(question, entity_names)
    print(f"    > LLM selected query templates: {selected_query_keys}")
    
    final_context = []

    for ent in entities_result:
        name = ent["entity"]
        ent_context = {"entity": name}

        # Execute only the selected queries
        with driver.session() as session:
            for query_key in selected_query_keys:
                if query_key in QUERY_TEMPLATES:
                    res = session.run(QUERY_TEMPLATES[query_key]["query"], entity=name, limit=10)
                    ent_context[query_key] = [record.data() for record in res]
        
        final_context.append(ent_context)

    return final_context, selected_query_keys

if __name__ == "__main__":
    # Test it out!
    user_query = "What was the trend in revenue and EBITDA over the last three years? Has EBITDA growth been faster or slower than revenue growth?"
    context_res = retrieve_graph_context(user_query)
    
    if isinstance(context_res, tuple) and len(context_res) == 2:
        context, queries = context_res
        print(f"\n--- QUERIES SELECTED: {queries} ---")
    else:
        context = context_res
        
    print("\n--- RETRIEVED CONTEXT ---")
    print(json.dumps(context, indent=2))
    
    driver.close()