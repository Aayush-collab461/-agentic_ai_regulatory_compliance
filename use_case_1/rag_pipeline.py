from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS # type: ignore
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

print("📄 Loading document...")
loader = TextLoader("use_case_1/data/rbi_circular.txt")
documents = loader.load()

print("✂️ Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print(f"   Created {len(chunks)} chunks")

print("🔢 Creating embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
print("   Stored in FAISS ✅")

print("🤖 Setting up LLM...")
llm = ChatGroq(model="llama-3.1-8b-instant")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("\n" + "="*50)
print("🏦 RBI Regulation Impact Assistant Ready!")
print("="*50 + "\n")

questions = [
    "What are the KYC requirements?",
    "Which departments are impacted by this circular?",
    "What is the penalty for non-compliance?"
]

for q in questions:
    print(f"❓ Question: {q}")
    docs = retriever.invoke(q)
    context = "\n".join([d.page_content for d in docs])
    prompt = f"Based on this regulation:\n{context}\n\nAnswer: {q}"
    result = llm.invoke(prompt)
    print(f"✅ Answer: {result.content}")
    print("-"*40)