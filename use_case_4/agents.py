from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from dotenv import load_dotenv
import pandas as pd

load_dotenv()

# ============================================
# SETUP
# ============================================
print("🔧 Setting up expense RAG pipeline...")
df = pd.read_csv("use_case_4/data/expenses.csv")
documents = []
for _, row in df.iterrows():
    content = f"Employee: {row['employee']}, Amount: {row['amount']}, Category: {row['category']}, Date: {row['date']}, Receipt: {row['receipt_no']}, Description: {row['description']}"
    documents.append(Document(page_content=content))

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
llm = ChatGroq(model="llama-3.1-8b-instant")
print("✅ Setup complete!\n")

# ============================================
# STATE
# ============================================
class ExpenseState(TypedDict):
    raw_data: str
    duplicate_analysis: str
    suspicious_analysis: str
    audit_report: str

# ============================================
# AGENT 1 - Receipt Verifier
# ============================================
def receipt_verifier(state: ExpenseState) -> ExpenseState:
    print("🧾 Agent 1: Verifying receipts & detecting duplicates...")
    
    all_expenses = "\n".join([d.page_content for d in documents])
    
    prompt = f"""You are a receipt verifier. Analyze these expense records and find:
1. Duplicate receipt numbers
2. Same employee claiming same expense twice
3. Any receipt anomalies

Expense Records:
{all_expenses}

List all duplicates found clearly:"""
    
    result = llm.invoke(prompt)
    print("   ✅ Receipt verification done\n")
    return {"duplicate_analysis": result.content}

# ============================================
# AGENT 2 - Fraud Pattern Detector
# ============================================
def fraud_detector(state: ExpenseState) -> ExpenseState:
    print("🚨 Agent 2: Detecting fraud patterns...")
    
    all_expenses = "\n".join([d.page_content for d in documents])
    
    prompt = f"""You are a fraud detection expert. Analyze these expenses for:
1. Inflated amounts (unusually high)
2. Suspicious spending patterns
3. Policy violations
4. Weekend/holiday claims
5. Round number fraud (exactly 500, 1000 etc)

Expense Records:
{all_expenses}

Previous duplicate findings:
{state['duplicate_analysis']}

List all suspicious findings with employee names and amounts:"""
    
    result = llm.invoke(prompt)
    print("   ✅ Fraud detection done\n")
    return {"suspicious_analysis": result.content}

# ============================================
# AGENT 3 - Audit Report Generator
# ============================================
def audit_report_generator(state: ExpenseState) -> ExpenseState:
    print("📋 Agent 3: Generating audit report...")
    
    prompt = f"""You are a senior auditor. Create a professional audit report.

DUPLICATE CLAIMS FOUND:
{state['duplicate_analysis']}

SUSPICIOUS PATTERNS FOUND:
{state['suspicious_analysis']}

Write a structured audit report with:
1. Executive Summary
2. Duplicate Claims (with employee names & amounts)
3. Suspicious Transactions
4. Risk Level (High/Medium/Low) for each finding
5. Recommended Actions
6. Total Amount at Risk"""
    
    result = llm.invoke(prompt)
    print("   ✅ Audit report generated\n")
    return {"audit_report": result.content}

# ============================================
# BUILD GRAPH
# ============================================
def build_graph():
    graph = StateGraph(ExpenseState)
    
    graph.add_node("receipt_verifier", receipt_verifier)
    graph.add_node("fraud_detector", fraud_detector)
    graph.add_node("audit_report_generator", audit_report_generator)
    
    graph.add_edge(START, "receipt_verifier")
    graph.add_edge("receipt_verifier", "fraud_detector")
    graph.add_edge("fraud_detector", "audit_report_generator")
    graph.add_edge("audit_report_generator", END)
    
    return graph.compile()

# ============================================
# RUN
# ============================================
if __name__ == "__main__":
    print("="*60)
    print("💰 AI Expense Manipulation Detection - Multi Agent")
    print("="*60 + "\n")
    
    app = build_graph()
    
    initial_state = ExpenseState(
        raw_data="",
        duplicate_analysis="",
        suspicious_analysis="",
        audit_report=""
    )
    
    result = app.invoke(initial_state)
    
    print("\n" + "="*60)
    print("📊 FINAL AUDIT REPORT")
    print("="*60)
    print(result["audit_report"])