import os

import streamlit as st
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI

try:
    # Preferred: Cypher generation + QA chain
    from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
except Exception:  # pragma: no cover
    GraphCypherQAChain = None


load_dotenv()


st.set_page_config(page_title="SAP O2C Graph Chat", layout="wide")

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


@st.cache_resource(show_spinner=False)
def get_graph() -> Neo4jGraph:
    if not NEO4J_URI or not NEO4J_USERNAME or not NEO4J_PASSWORD:
        raise RuntimeError(
            "Missing Neo4j env vars. Set NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD."
        )
    return Neo4jGraph(url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD)


@st.cache_resource(show_spinner=False)
def get_chain():
    if not OPENAI_API_KEY:
        raise RuntimeError("Missing OPENAI_API_KEY env var.")

    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
    graph = get_graph()

    if GraphCypherQAChain is None:
        raise RuntimeError("GraphCypherQAChain import failed; check langchain package versions.")

    return GraphCypherQAChain.from_llm(llm=llm, graph=graph, verbose=False)


st.title("SAP Order-to-Cash Graph Chat")
st.caption("Ask questions about Sales Orders, Deliveries, Materials, and Inventory (Neo4j + LangChain).")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Connection")
    st.write(f"Neo4j URI: `{NEO4J_URI or '(not set)'}`")
    st.write(f"LLM Model: `{OPENAI_MODEL}`")
    if st.button("Reset chat"):
        st.session_state.messages = []
        st.rerun()


chain = get_chain()


def run_question(question: str) -> tuple[str, str]:
    """
    Returns: (answer, cypher_if_available)
    """
    # GraphCypherQAChain output shape can vary by langchain versions.
    for payload in ({"query": question}, {"question": question}):
        try:
            result = chain.invoke(payload)
            answer = (
                result.get("result")
                or result.get("answer")
                or result.get("output_text")
                or str(result)
            )

            cypher = ""
            # Some versions include intermediate steps
            steps = result.get("intermediate_steps") or result.get("intermediate_step")
            if isinstance(steps, dict) and "cypher" in steps:
                cypher = str(steps["cypher"])
            elif isinstance(steps, list) and steps:
                # best-effort
                cypher = str(steps[0])

            return answer, cypher
        except Exception:
            continue

    # Fallback for older chain APIs
    result = chain.run(question)
    return str(result), ""


for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])


prompt = st.chat_input("Ask about orders, deliveries, materials, or inventory...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and querying the graph..."):
            answer, cypher = run_question(prompt)
            st.write(answer)
            if cypher:
                with st.expander("Generated Cypher (for debugging)"):
                    st.code(cypher, language="cypher")

    st.session_state.messages.append({"role": "assistant", "content": answer})

