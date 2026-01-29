"""
Streamlit Web Interface for Research Paper RAG System.
Allows users to upload PDFs and query them with confidence scores.
"""
import streamlit as st
import time
from pathlib import Path
import tempfile
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.ingestion import ingest_research_paper
from src.orchestration import query_paper
from src.ingestion.embedding_store import EmbeddingStore


# Page configuration
st.set_page_config(
    page_title="Research Paper RAG System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .confidence-high {
        color: #27ae60;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .confidence-medium {
        color: #f39c12;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .confidence-low {
        color: #e74c3c;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-size: 1rem;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #27ae60;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #f39c12;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'ingested_papers' not in st.session_state:
        st.session_state.ingested_papers = {}
    if 'current_paper_id' not in st.session_state:
        st.session_state.current_paper_id = None
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []


def get_confidence_color(confidence: float) -> str:
    """Get CSS class based on confidence score."""
    if confidence >= 0.8:
        return "confidence-high"
    elif confidence >= 0.6:
        return "confidence-medium"
    else:
        return "confidence-low"


def get_confidence_emoji(confidence: float) -> str:
    """Get emoji based on confidence score."""
    if confidence >= 0.8:
        return "✅"
    elif confidence >= 0.6:
        return "⚠️"
    else:
        return "❌"


def ingest_pdf(uploaded_file) -> tuple:
    """Ingest uploaded PDF file."""
    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        # Ingest the paper
        with st.spinner("📚 Processing paper... This may take 30-60 seconds..."):
            paper_id = ingest_research_paper(tmp_path)
        
        # Clean up
        os.unlink(tmp_path)
        
        return paper_id, None
    except Exception as e:
        return None, str(e)


def main():
    """Main Streamlit application."""
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">📄 Research Paper RAG System</div>', unsafe_allow_html=True)
    st.markdown("### Section-Aware Retrieval with Confidence Scoring")
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📋 About")
        st.markdown("""
        This system uses:
        - **Section-aware chunking**
        - **Hybrid section detection**
        - **LangGraph orchestration**
        - **Confidence-based refinement**
        """)
        
        st.markdown("---")
        
        st.markdown("## 📊 Statistics")
        store = EmbeddingStore()
        stats = store.get_stats()
        st.metric("Total Chunks", stats.get('total_chunks', 0))
        
        if stats.get('section_distribution'):
            st.markdown("### Sections")
            for section, count in sorted(stats['section_distribution'].items()):
                st.text(f"{section}: {count}")
        
        st.markdown("---")
        
        st.markdown("## ⚙️ Settings")
        use_unstructured = st.checkbox(
            "Use advanced PDF parsing",
            help="Better for scanned PDFs but slower"
        )
        
        show_metadata = st.checkbox(
            "Show detailed metadata",
            value=True
        )
    
    # Main content - Two columns
    col1, col2 = st.columns([1, 1])
    
    # Left column - Upload
    with col1:
        st.markdown('<div class="section-header">1️⃣ Upload Research Paper</div>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf'],
            help="Upload a research paper in PDF format"
        )
        
        if uploaded_file is not None:
            st.markdown(f"**Filename:** {uploaded_file.name}")
            st.markdown(f"**Size:** {uploaded_file.size / 1024:.2f} KB")
            
            if st.button("🚀 Ingest Paper", key="ingest_btn"):
                paper_id, error = ingest_pdf(uploaded_file)
                
                if paper_id:
                    st.session_state.ingested_papers[uploaded_file.name] = paper_id
                    st.session_state.current_paper_id = paper_id
                    
                    st.markdown(f'<div class="success-box">✅ <b>Paper ingested successfully!</b><br>Paper ID: <code>{paper_id}</code></div>', unsafe_allow_html=True)
                else:
                    st.error(f"❌ Error ingesting paper: {error}")
        
        # Show ingested papers
        if st.session_state.ingested_papers:
            st.markdown("---")
            st.markdown("### 📚 Ingested Papers")
            
            paper_options = {name: pid for name, pid in st.session_state.ingested_papers.items()}
            selected_paper = st.selectbox(
                "Select a paper to query",
                options=list(paper_options.keys())
            )
            
            if selected_paper:
                st.session_state.current_paper_id = paper_options[selected_paper]
                st.markdown(f'<div class="info-box">📄 Active Paper: <b>{selected_paper}</b><br>ID: <code>{st.session_state.current_paper_id}</code></div>', unsafe_allow_html=True)
    
    # Right column - Query
    with col2:
        st.markdown('<div class="section-header">2️⃣ Query the Paper</div>', unsafe_allow_html=True)
        
        if st.session_state.current_paper_id:
            # Query input
            query_input = st.text_area(
                "Enter your question:",
                height=100,
                placeholder="e.g., What methodology was used in this research?",
                help="Ask questions about the paper content"
            )
            
            # Quick query buttons
            st.markdown("**Quick Queries:**")
            quick_queries = [
                "What is the main contribution of this paper?",
                "What methodology was used?",
                "What were the key results?",
                "What are the limitations mentioned?"
            ]
            
            cols = st.columns(2)
            for idx, qq in enumerate(quick_queries):
                with cols[idx % 2]:
                    if st.button(qq, key=f"quick_{idx}"):
                        query_input = qq
            
            if st.button("🔍 Get Answer", key="query_btn", type="primary"):
                if query_input:
                    with st.spinner("🤔 Analyzing paper and generating answer..."):
                        start_time = time.time()
                        result = query_paper(
                            query=query_input,
                            paper_id=st.session_state.current_paper_id,
                            verbose=False
                        )
                        elapsed_time = time.time() - start_time
                    
                    # Store in history
                    st.session_state.query_history.insert(0, {
                        'query': query_input,
                        'result': result,
                        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
                    # Display results
                    st.markdown("---")
                    st.markdown("### 📝 Answer")
                    
                    # Confidence score
                    confidence = result.get('confidence', 0.0)
                    confidence_class = get_confidence_color(confidence)
                    confidence_emoji = get_confidence_emoji(confidence)
                    
                    st.markdown(
                        f'<div class="{confidence_class}">{confidence_emoji} Confidence: {confidence:.1%}</div>',
                        unsafe_allow_html=True
                    )
                    
                    # Answer
                    st.markdown("#### Answer:")
                    st.markdown(result['answer'])
                    
                    # Metadata
                    if show_metadata:
                        with st.expander("📊 Detailed Metadata"):
                            metadata = result.get('metadata', {})
                            
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.metric("Chunks Used", metadata.get('chunks_used', 0))
                                st.metric("Total Tokens", metadata.get('total_tokens', 0))
                            with col_b:
                                st.metric("Refinement Iterations", metadata.get('refinement_iterations', 0))
                                st.metric("Time Taken", f"{elapsed_time:.2f}s")
                            
                            if metadata.get('sections_used'):
                                st.markdown("**Sections Referenced:**")
                                st.write(", ".join(metadata['sections_used']))
                            
                            if metadata.get('evaluation_reasoning'):
                                st.markdown("**Evaluation:**")
                                st.info(metadata['evaluation_reasoning'])
                else:
                    st.warning("⚠️ Please enter a question.")
        else:
            st.markdown('<div class="warning-box">⚠️ <b>No paper selected</b><br>Please upload and ingest a paper first.</div>', unsafe_allow_html=True)
    
    # Query History
    if st.session_state.query_history:
        st.markdown("---")
        st.markdown('<div class="section-header">📜 Query History</div>', unsafe_allow_html=True)
        
        for idx, item in enumerate(st.session_state.query_history[:5]):  # Show last 5
            with st.expander(f"🔍 {item['query'][:80]}... ({item['timestamp']})"):
                st.markdown(f"**Confidence:** {item['result']['confidence']:.1%}")
                st.markdown(f"**Answer:**\n\n{item['result']['answer']}")
                
                if show_metadata and 'metadata' in item['result']:
                    metadata = item['result']['metadata']
                    st.markdown(f"**Sections:** {', '.join(metadata.get('sections_used', []))}")
                    st.markdown(f"**Chunks:** {metadata.get('chunks_used', 0)}")


if __name__ == "__main__":
    main()
