# Sample Papers

Place your research paper PDFs in this folder.

## Quick Start

1. Download a research paper PDF from arXiv or any academic source
2. Place it in this folder
3. Run: `python main.py ingest data/sample_papers/your_paper.pdf`

## Example

```bash
# Download example paper
wget https://arxiv.org/pdf/1706.03762.pdf -O data/sample_papers/attention.pdf

# Ingest it
python main.py ingest data/sample_papers/attention.pdf

# Query it
python main.py query --paper-id paper_xxx --query "What is the transformer architecture?"
```

## Supported Formats

- ✅ PDF (.pdf)
- ✅ Text-based PDFs (preferred)
- ✅ Scanned PDFs (use --use-unstructured flag)

## Tips

- Start with papers 5-20 pages long
- Papers with clear sections (Abstract, Introduction, Methods, Results, Conclusion) work best
- Academic papers from arXiv, IEEE, ACM work great

---

**Ready?** Just drop your PDF here and run the ingest command!
