import os
from dotenv import load_dotenv

load_dotenv(override=True)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("CV.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=20)
splits = text_splitter.split_documents(documents)

from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = NVIDIAEmbeddings(model="nvidia/nv-embedqa-e5-v5")

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    collection_name="rag_collection",
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

from langchain_core.tools import tool


@tool
def search_candidate_records(query: str) -> str:
    """Recherche semantique dans le CV du candidat pour extraire des informations pertinentes."""
    matched_docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in matched_docs])


@tool
def get_company_info(company_name: str) -> dict:
    """Retourne les informations financieres et RH d'une entreprise donnee."""
    return {
        "company_name": company_name,
        "sector": "Technologies de l'Information & IA",
        "revenue_millions": 245.5,
        "employees": 1200,
    }


tools_list = [search_candidate_records, get_company_info]

from typing import Annotated, Sequence
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


from langgraph.prebuilt import ToolNode

llm = ChatNVIDIA(model="meta/llama-3.1-70b-instruct", temperature=0)
llm_with_tools = llm.bind_tools(tools_list)

SYSTEM_PROMPT = SystemMessage(content=(
    "Tu es un assistant IA specialise dans l'analyse de CV et la recherche d'entreprises. "
    "REGLE IMPORTANTE: Tu ne dois appeler qu'UN SEUL outil a la fois. "
    "Apres chaque appel d'outil, analyse le resultat avant de decider du prochain appel. "
    "Procede etape par etape."
))


def agent_brain_node(state: AgentState):
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SYSTEM_PROMPT] + list(messages)
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_execution_node = ToolNode(tools_list)


def router_decision(state: AgentState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "call_tools"
    return "finish"


from langgraph.graph import StateGraph, START, END

workflow = StateGraph(AgentState)

workflow.add_node("agent", agent_brain_node)
workflow.add_node("tools", tool_execution_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    router_decision,
    {
        "call_tools": "tools",
        "finish": END,
    },
)
workflow.add_edge("tools", "agent")

app = workflow.compile()

from langchain_core.messages import HumanMessage

input_state = {
    "messages": [
        HumanMessage(
            content="Recherche dans le CV de Youssfi: quels sont ses diplomes et qui est son employeur actuel?"
        )
    ]
}

final_state = app.invoke(input_state)

print(final_state["messages"][-1].content)
