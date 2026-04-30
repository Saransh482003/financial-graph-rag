import streamlit as st
from streamlit_agraph import agraph, Node, Edge, Config
from retreival_mechs import retrieve_graph_context, expand_entity
from run_llm import get_answer_from_oss_model

st.set_page_config(layout="wide", page_title="Financial Graph-RAG Explorer")

st.title("📈 Financial Knowledge Graph Explorer")
st.markdown("Visualize how the LLM traverses your audit data.")

# --- Sidebar for Settings ---
with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Top Entities to find", 1, 10, 3)
    show_chunks = st.checkbox("Show raw text chunks", value=True)

# --- State Management ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "graph_data" not in st.session_state:
    st.session_state.graph_data = {"nodes": [], "edges": []}

# --- UI Layout ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Chat with your Audit Data")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    if prompt := st.chat_input("Ask about the 2024 Audit..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 1. RETRIEVAL STEP
        with st.spinner("Searching graph..."):
            retrieval_result = retrieve_graph_context(prompt)
            
            if isinstance(retrieval_result, tuple) and len(retrieval_result) == 2:
                all_retrievals, selected_queries = retrieval_result
                st.info(f"**LLM Selected Graph Queries:** `{', '.join(selected_queries)}`")
            else:
                all_retrievals = []
                st.warning("No relevant entities found in Knowledge Graph.")

            # Prepare visualization data
            nodes = []
            edges = []
            seen_nodes = set()

            if all_retrievals:
                for ent_item in all_retrievals:
                    name = ent_item["entity"]
                    
                    # Add central entity node
                    if name not in seen_nodes:
                        nodes.append(Node(id=name, label=name, size=25, color="#FF4B4B"))
                        seen_nodes.add(name)
                    
                    # Add neighbors (using pure triplets directly from the db for visual stability)
                    facts = expand_entity(name)
                    for f in facts:
                        target = f['target']
                        if target not in seen_nodes:
                            nodes.append(Node(id=target, label=target, size=15, color="#1C83E1"))
                            seen_nodes.add(target)
                        edges.append(Edge(source=name, target=target, label=f['relation']))

            st.session_state.graph_data = {"nodes": nodes, "edges": edges}

        # 2. GENERATION STEP
        with st.chat_message("assistant"):
            with st.spinner("Consulting GPT-OSS:20B..."):
                answer = get_answer_from_oss_model(prompt, all_retrievals)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

with col2:
    st.subheader("Knowledge Graph Traversal")
    
    if st.session_state.graph_data["nodes"]:
        config = Config(width=700, height=600, 
                        directed=True, 
                        physics=True, 
                        hierarchical=False,
                        nodeHighlightBehavior=True,
                        highlightColor="#F7A7A7")

        agraph(nodes=st.session_state.graph_data["nodes"], 
               edges=st.session_state.graph_data["edges"], 
               config=config)
    else:
        st.info("Ask a question to see the graph traversal.")

    if show_chunks and "messages" in st.session_state and st.session_state.messages:
        with st.expander("View Retrieved Chunks"):
            # Re-run retrieval for display or store in session
            st.write(all_retrievals if 'all_retrievals' in locals() else "Submit a query first.")