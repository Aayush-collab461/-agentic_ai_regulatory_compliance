import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="AI Banking Assistant",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 AI Banking Assistant")
st.markdown("*Powered by RAG + LangGraph Multi-Agent System*")
st.divider()

# Sidebar
with st.sidebar:
    st.header("⚙️ Select Use Case")
    use_case = st.radio(
        "Choose:",
        ["🏛️ Regulation Impact Analyzer", "💰 Expense Fraud Detector"]
    )
    st.divider()
    st.markdown("**Tech Stack:**")
    st.markdown("- 🔗 LangChain")
    st.markdown("- 🕸️ LangGraph")
    st.markdown("- ⚡ FastAPI")
    st.markdown("- 🤖 Groq LLM")
    st.markdown("- 📊 FAISS Vector DB")

    # Feedback stats in sidebar
    st.divider()
    st.markdown("**📊 Feedback Stats:**")
    try:
        stats = requests.get("http://localhost:8000/feedback-stats").json()
        if stats["total"] > 0:
            st.metric("Total Reviews", stats["total"])
            st.metric("Avg Rating", f"{stats['avg_rating']}/5")
            st.metric("Accuracy Rate", f"{stats['accuracy_rate']}%")
        else:
            st.caption("No feedback submitted yet.")
    except:
        st.caption("Start FastAPI to see stats.")

# ─────────────────────────────────────────────
# HELPER — Feedback form (reused in both use cases)
# ─────────────────────────────────────────────
def show_feedback_form(use_case_name, filename, report):
    st.divider()
    st.subheader("📝 Help improve future reports")
    col1, col2 = st.columns(2)
    with col1:
        rating = st.slider("Rate this report (1-5)", 1, 5, 4,
                           key=f"rating_{use_case_name}")
        accurate = st.radio("Was the AI output accurate?",
                            ["yes", "partial", "no"],
                            key=f"accurate_{use_case_name}")
    with col2:
        comment = st.text_area("Any corrections or comments?",
                               placeholder="e.g. Missed the deadline for Point 3...",
                               key=f"comment_{use_case_name}")
    if st.button("📤 Submit Feedback", key=f"fb_btn_{use_case_name}"):
        try:
            feedback_response = requests.post(
                "http://localhost:8000/submit-feedback",
                params={
                    "use_case": use_case_name,
                    "filename": filename,
                    "ai_report": report,
                    "rating": rating,
                    "comment": comment,
                    "accurate": accurate
                }
            )
            if feedback_response.status_code == 200:
                st.success("✅ Feedback submitted! Thank you.")
        except:
            st.error("Could not submit feedback. Make sure FastAPI is running.")

# ─────────────────────────────────────────────
# USE CASE 1 — Regulation Impact Analyzer
# ─────────────────────────────────────────────
if use_case == "🏛️ Regulation Impact Analyzer":
    st.header("🏛️ Regulation Change Impact Analyzer")
    st.markdown("Upload an RBI/SEBI circular and get instant compliance impact analysis.")

    # ENHANCEMENT 1 — PDF + TXT support
    uploaded_file = st.file_uploader(
        "Upload Regulation Document (.txt or .pdf)",
        type=["txt", "pdf"]
    )

    # ENHANCEMENT 2 — MCP / Google Drive option
    st.divider()
    st.subheader("🔗 Or fetch directly from Google Drive (MCP)")
    drive_filename = st.text_input(
        "Enter filename in Google Drive:",
        placeholder="e.g. RBI_KYC_Circular_2024.pdf"
    )
    if drive_filename and st.button("📂 Fetch from Drive & Analyze"):
        with st.spinner("🔗 Connecting to Google Drive via MCP..."):
            try:
                response = requests.post(
                    "http://localhost:8000/analyze-regulation-mcp",
                    params={"filename": drive_filename}
                )
                if response.status_code == 200:
                    report = response.json()["report"]
                    st.success("✅ Fetched from Google Drive!")
                    st.divider()
                    st.subheader("📊 Compliance Impact Report")
                    st.markdown(report)
                    st.download_button(
                        "📥 Download Report",
                        report,
                        file_name="compliance_report.txt",
                        use_container_width=True
                    )
                    # ENHANCEMENT 3 — Feedback
                    show_feedback_form("regulation", drive_filename, report)
                else:
                    st.error("Could not fetch from Drive. Check the filename.")
            except:
                st.error("MCP connection failed. Make sure FastAPI is running.")

    st.divider()

    # Original upload flow
    if uploaded_file:
        st.success(f"✅ File uploaded: {uploaded_file.name}")

        if st.button("🚀 Analyze Regulation", type="primary", use_container_width=True):
            with st.spinner("🤖 3 AI Agents analyzing the regulation..."):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.info("📖 Agent 1: Reading regulation...")
                with col2:
                    st.info("🔍 Agent 2: Analyzing impact...")
                with col3:
                    st.info("📝 Agent 3: Generating report...")

                # ENHANCEMENT 1 — detect PDF vs TXT for correct MIME type
                mime_type = "application/pdf" if uploaded_file.name.endswith(".pdf") else "text/plain"

                response = requests.post(
                    "http://localhost:8000/analyze-regulation",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), mime_type)}
                )

                if response.status_code == 200:
                    report = response.json()["report"]
                    st.divider()
                    st.subheader("📊 Compliance Impact Report")
                    st.markdown(report)
                    st.download_button(
                        "📥 Download Report",
                        report,
                        file_name="compliance_report.txt",
                        use_container_width=True
                    )
                    # ENHANCEMENT 3 — Feedback form
                    show_feedback_form("regulation", uploaded_file.name, report)
                else:
                    st.error("Something went wrong. Make sure FastAPI is running!")

# ─────────────────────────────────────────────
# USE CASE 4 — Expense Fraud Detector
# ─────────────────────────────────────────────
elif use_case == "💰 Expense Fraud Detector":
    st.header("💰 AI Expense Manipulation Detector")
    st.markdown("Upload expense data and get instant fraud detection audit report.")

    uploaded_file = st.file_uploader(
        "Upload Expense File (.csv)",
        type=["csv"]
    )

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ File uploaded: {uploaded_file.name} ({len(df)} records)")
        st.dataframe(df, use_container_width=True)

        if st.button("🚀 Detect Fraud", type="primary", use_container_width=True):
            uploaded_file.seek(0)
            with st.spinner("🤖 3 AI Agents analyzing expenses..."):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.info("🧾 Agent 1: Verifying receipts...")
                with col2:
                    st.info("🚨 Agent 2: Detecting fraud...")
                with col3:
                    st.info("📋 Agent 3: Writing audit report...")

                response = requests.post(
                    "http://localhost:8000/analyze-expenses",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                )

                if response.status_code == 200:
                    report = response.json()["report"]
                    st.divider()
                    st.subheader("📊 Audit Report")
                    st.markdown(report)
                    st.download_button(
                        "📥 Download Audit Report",
                        report,
                        file_name="audit_report.txt",
                        use_container_width=True
                    )
                    # ENHANCEMENT 3 — Feedback form
                    show_feedback_form("expense", uploaded_file.name, report)
                else:
                    st.error("Something went wrong. Make sure FastAPI is running!")