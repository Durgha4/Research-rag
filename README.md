# Research Paper Section-Aware RAG System

A sophisticated retrieval-augmented generation system for research papers with section-aware chunking and intelligent query routing using LangChain and LangGraph.

## Features

- **Hybrid Section Detection**: Rule-based + LLM semantic inference
- **Section-Aware Chunking**: Maintains document structure integrity
- **Intelligent Query Routing**: Maps queries to relevant sections
- **Confidence-Based Refinement**: Iterative improvement loop
- **LangGraph State Management**: Robust workflow orchestration

## Project Structure

```
research_paper_rag/
├── app.py                       # 🌐 Streamlit Web Interface (NEW!)
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_loader.py
│   │   ├── section_detector.py
│   │   ├── section_chunker.py
│   │   └── embedding_store.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── query_analyzer.py
│   │   ├── section_retriever.py
│   │   └── context_assembler.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── answer_generator.py
│   │   └── confidence_evaluator.py
│   └── orchestration/
│       ├── __init__.py
│       ├── state.py
│       ├── nodes.py
│       ├── graph.py
│       └── refinement.py
├── data/
│   ├── README.md
│   ├── sample_papers/         # Place your PDF files here
│   ├── processed/             # Processed papers (optional)
│   ├── output/                # Query results
│   └── download_samples.py    # Download sample papers from arXiv
├── tests/
│   └── __init__.py
├── main.py                    # CLI interface
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Web Interface (Recommended) 🌐

```bash
# Run the Streamlit web app
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

**Features:**
- 📤 Drag & drop PDF upload
- 🔍 Interactive query interface
- 📊 Visual confidence scores
- 📜 Query history
- 🎨 Beautiful UI

See [STREAMLIT_GUIDE.md](STREAMLIT_GUIDE.md) for detailed instructions.

### Command Line Interface

#### 1. Ingest Research Paper

```python
from src.ingestion.document_loader import ingest_research_paper

paper_id = ingest_research_paper("path/to/paper.pdf")

# Or use the data folder
paper_id = ingest_research_paper("data/sample_papers/paper.pdf")
```

#### 2. Download Sample Papers (Optional)

```bash
# Interactive downloader for sample papers from arXiv
python data/download_samples.py

# Or manually place PDFs in data/sample_papers/
```

#### 3. Query the System

```python
from src.orchestration.graph import create_rag_graph

graph = create_rag_graph()
result = graph.invoke({
    "query": "What methodology was used?",
    "paper_id": paper_id
})
print(result["final_answer"])
```

## Configuration

Edit `src/config/settings.py` to configure:
- LLM models
- Embedding models
- Chunk sizes
- Confidence thresholds
- Database settings
