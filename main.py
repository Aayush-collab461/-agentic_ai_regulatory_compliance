from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from dotenv import load_dotenv
import pandas as pd
import shutil
import os

load_dotenv()

app = FastAPI(title="AI Banking Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = ChatGroq(model="llama-3.1-8b-instant")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ============================================
# USE CASE 1 - Regulation Pipeline
# ============================================
class RegulationState(TypedDict):
    extracted_rules: str
    impacted_departments: str
    final_report: str

def build_regulation_graph(retriever):
    def regulation_reader(state):
        docs = retriever.invoke("What are all the rules and requirements?")
        context = "\n".join([d.page_content for d in docs])
        result = llm.invoke(f"Extract all key rules from this RBI circular:\n{context}")
        return {"extracted_rules": result.content}

    def impact_analyzer(state):
        docs = retriever.invoke("Which departments are impacted?")
        context = "\n".join([d.page_content for d in docs])
        result = llm.invoke(f"Based on rules:\n{state['extracted_rules']}\nAnd context:\n{context}\nIdentify impacted departments and required changes:")
        return {"impacted_departments": result.content}

    def report_generator(state):
        result = llm.invoke(f"""Create a professional compliance report:

RULES: {state['extracted_rules']}
IMPACT: {state['impacted_departments']}

Include: Executive Summary, Key Changes, Departments Impacted, Deadlines, Recommendations""")
        return {"final_report": result.content}

    graph = StateGraph(RegulationState)
    graph.add_node("reader", regulation_reader)
    graph.add_node("analyzer", impact_analyzer)
    graph.add_node("reporter", report_generator)
    graph.add_edge(START, "reader")
    graph.add_edge("reader", "analyzer")
    graph.add_edge("analyzer", "reporter")
    graph.add_edge("reporter", END)
    return graph.compile()

# ============================================
# USE CASE 4 - Expense Pipeline
# ============================================
class ExpenseState(TypedDict):
    duplicate_analysis: str
    suspicious_analysis: str
    audit_report: str

def build_expense_graph(documents):
    def receipt_verifier(state):
        all_expenses = "\n".join([d.page_content for d in documents])
        result = llm.invoke(f"Find duplicate receipts and double claims:\n{all_expenses}")
        return {"duplicate_analysis": result.content}

    def fraud_detector(state):
        all_expenses = "\n".join([d.page_content for d in documents])
        result = llm.invoke(f"Find suspicious/inflated expenses:\n{all_expenses}\nDuplicates already found:\n{state['duplicate_analysis']}")
        return {"suspicious_analysis": result.content}

    def audit_reporter(state):
        result = llm.invoke(f"""Create professional audit report:

DUPLICATES: {state['duplicate_analysis']}
SUSPICIOUS: {state['suspicious_analysis']}

Include: Executive Summary, Duplicate Claims, Suspicious Transactions, Risk Levels, Recommendations, Total Amount at Risk""")
        return {"audit_report": result.content}

    graph = StateGraph(ExpenseState)
    graph.add_node("verifier", receipt_verifier)
    graph.add_node("detector", fraud_detector)
    graph.add_node("reporter", audit_reporter)
    graph.add_edge(START, "verifier")
    graph.add_edge("verifier", "detector")
    graph.add_edge("detector", "reporter")
    graph.add_edge("reporter", END)
    return graph.compile()

# ============================================
# API ENDPOINTS
# ============================================
@app.get("/")
def root():
    return {"message": "AI Banking Assistant API is running!"}

from langchain_community.document_loaders import PyPDFLoader, TextLoader
import os

@app.post("/analyze-regulation")
async def analyze_regulation(file: UploadFile = File(...)):
    os.makedirs("temp", exist_ok=True)
    path = f"temp/{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Auto-detect PDF or TXT
    if file.filename.endswith(".pdf"):
        loader = PyPDFLoader(path)
    else:
        loader = TextLoader(path)

    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    graph = build_regulation_graph(retriever)
    result = graph.invoke(RegulationState(
        extracted_rules="",
        impacted_departments="",
        final_report=""
    ))
    return {"report": result["final_report"]}

@app.post("/analyze-expenses")
async def analyze_expenses(file: UploadFile = File(...)):
    # Save uploaded file
    os.makedirs("temp", exist_ok=True)
    path = f"temp/{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Load & process
    df = pd.read_csv(path)
    documents = []
    for _, row in df.iterrows():
        content = f"Employee: {row['employee']}, Amount: {row['amount']}, Category: {row['category']}, Date: {row['date']}, Receipt: {row['receipt_no']}, Description: {row['description']}"
        documents.append(Document(page_content=content))

    # Run agents
    graph = build_expense_graph(documents)
    result = graph.invoke(ExpenseState(
        duplicate_analysis="",
        suspicious_analysis="",
        audit_report=""
    ))

    return {"report": result["audit_report"]}

@app.post("/analyze-regulation-mcp")
async def analyze_regulation_mcp(filename: str):
    """Fetch regulation directly from Google Drive via MCP"""
    from use_case_1.mcp_agent import fetch_regulation_from_drive
    
    doc_content = await fetch_regulation_from_drive(filename)
    
    # Convert to document and run through RAG + agents
    from langchain_core.documents import Document
    docs = [Document(page_content=doc_content)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    graph = build_regulation_graph(retriever)
    result = graph.invoke(RegulationState(
        extracted_rules="",
        impacted_departments="",
        final_report=""
    ))
    return {"report": result["final_report"], "source": "Google Drive via MCP"}

from feedback import save_feedback, get_feedback_stats

@app.post("/submit-feedback")
async def submit_feedback(
    use_case: str,
    filename: str,
    ai_report: str,
    rating: int,
    comment: str,
    accurate: str
):
    save_feedback(use_case, filename, ai_report, rating, comment, accurate)
    return {"message": "Feedback saved! This helps improve future reports."}

@app.get("/feedback-stats")
async def feedback_stats():
    return get_feedback_stats()