from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# ============================================
# SETUP - Load documents & embeddings once
# ============================================
print("🔧 Setting up RAG pipeline...")
loader = TextLoader("use_case_1/data/rbi_circular.txt")
documents = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
chunks = splitter.split_documents(documents)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
llm = ChatGroq(model="llama-3.1-8b-instant")
print("✅ Setup complete!\n")

# ============================================
# STATE - Shared memory between all agents
# ============================================
class RegulationState(TypedDict):
    circular_text: str
    extracted_rules: str
    impacted_departments: str
    final_report: str

# ============================================
# AGENT 1 - Regulation Reader
# ============================================
def regulation_reader(state: RegulationState) -> RegulationState:
    print("📖 Agent 1: Reading regulation...")
    
    docs = retriever.invoke("What are all the rules and requirements in this circular?")
    context = "\n".join([d.page_content for d in docs])
    
    prompt = f"""You are a regulation reader. Extract all key rules from this RBI circular.
    
Circular content:
{context}

List all rules clearly and concisely:"""
    
    result = llm.invoke(prompt)
    print(f"   ✅ Extracted rules\n")
    
    return {"extracted_rules": result.content}

# ============================================
# AGENT 2 - Impact Analyzer
# ============================================
def impact_analyzer(state: RegulationState) -> RegulationState:
    print("🔍 Agent 2: Analyzing impact...")
    
    docs = retriever.invoke("Which departments systems and processes are impacted?")
    context = "\n".join([d.page_content for d in docs])
    
    prompt = f"""You are an impact analyzer at a bank. Based on these rules:

{state['extracted_rules']}

And this context:
{context}

Identify:
1. Which departments are impacted
2. What changes they need to make
3. Timeline/deadlines they must meet"""
    
    result = llm.invoke(prompt)
    print(f"   ✅ Impact analysis done\n")
    
    return {"impacted_departments": result.content}

# ============================================
# AGENT 3 - Report Generator
# ============================================
def report_generator(state: RegulationState) -> RegulationState:
    print("📝 Agent 3: Generating compliance report...")
    
    prompt = f"""You are a compliance officer. Create a professional compliance report.

EXTRACTED RULES:
{state['extracted_rules']}

IMPACT ANALYSIS:
{state['impacted_departments']}

Write a structured compliance report with:
1. Executive Summary
2. Key Regulatory Changes
3. Departments Impacted & Actions Required
4. Deadlines & Penalties
5. Recommendations"""
    
    result = llm.invoke(prompt)
    print(f"   ✅ Report generated\n")
    
    return {"final_report": result.content}

# ============================================
# BUILD THE GRAPH
# ============================================
def build_graph():
    graph = StateGraph(RegulationState)
    
    # Add nodes (agents)
    graph.add_node("regulation_reader", regulation_reader)
    graph.add_node("impact_analyzer", impact_analyzer)
    graph.add_node("report_generator", report_generator)
    
    # Add edges (flow)
    graph.add_edge(START, "regulation_reader")
    graph.add_edge("regulation_reader", "impact_analyzer")
    graph.add_edge("impact_analyzer", "report_generator")
    graph.add_edge("report_generator", END)
    
    return graph.compile()

# ============================================
# RUN IT
# ============================================
if __name__ == "__main__":
    print("="*60)
    print("🏦 Regulation Change Impact Assistant - Multi Agent")
    print("="*60 + "\n")
    
    app = build_graph()
    
    initial_state = RegulationState(
        circular_text="",
        extracted_rules="",
        impacted_departments="",
        final_report=""
    )
    
    result = app.invoke(initial_state)
    
    print("\n" + "="*60)
    print("📊 FINAL COMPLIANCE REPORT")
    print("="*60)
    print(result["final_report"])