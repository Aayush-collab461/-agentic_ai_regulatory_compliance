import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

print("📊 Loading expense data...")
df = pd.read_csv("use_case_4/data/expenses.csv")

# Convert each row to a document
documents = []
for _, row in df.iterrows():
    content = f"Employee: {row['employee']}, Amount: {row['amount']}, Category: {row['category']}, Date: {row['date']}, Receipt: {row['receipt_no']}, Description: {row['description']}"
    documents.append(Document(page_content=content))

print(f"   Loaded {len(documents)} expense records")

print("🔢 Creating embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(documents, embeddings)
print("   Stored in FAISS ✅")

llm = ChatGroq(model="llama-3.1-8b-instant")
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

print("\n" + "="*50)
print("💰 AI Expense Manipulation Detector Ready!")
print("="*50 + "\n")

questions = [
    "Are there any duplicate expense claims with same receipt number?",
    "Which employee has the highest expenses?",
    "Are there any suspicious or inflated amounts?"
]

for q in questions:
    print(f"❓ Question: {q}")
    docs = retriever.invoke(q)
    context = "\n".join([d.page_content for d in docs])
    prompt = f"Analyze these expense records for fraud/manipulation:\n{context}\n\nQuestion: {q}\nGive a clear analysis:"
    result = llm.invoke(prompt)
    print(f"✅ Answer: {result.content}")
    print("-"*40)