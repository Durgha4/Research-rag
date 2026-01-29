# Data Folder

This folder is for storing research papers (PDFs) that you want to process with the RAG system.

## 📁 Folder Structure

```
data/
├── README.md                  # This file
├── sample_papers/             # Sample/example papers
│   └── [Your sample PDFs here]
├── processed/                 # Papers that have been ingested
│   └── [Processed PDFs moved here]
└── output/                    # Query results and reports
    └── [Generated outputs]
```

## 📄 How to Add PDFs

### Option 1: Place PDFs Directly
```bash
# Copy your PDF to sample_papers folder
cp /path/to/your/paper.pdf data/sample_papers/

# Ingest it
python main.py ingest data/sample_papers/paper.pdf
```

### Option 2: Use Absolute Paths
```bash
# Ingest from anywhere
python main.py ingest /full/path/to/paper.pdf
```

### Option 3: Organize by Topic
```bash
data/
├── sample_papers/
│   ├── machine_learning/
│   │   ├── paper1.pdf
│   │   └── paper2.pdf
│   ├── nlp/
│   │   ├── paper3.pdf
│   │   └── paper4.pdf
│   └── computer_vision/
       └── paper5.pdf
```

## 🎯 Sample Papers

You can download research papers from:
- **arXiv**: https://arxiv.org/ (Free academic papers)
- **Papers with Code**: https://paperswithcode.com/
- **Google Scholar**: https://scholar.google.com/
- **IEEE Xplore**: https://ieeexplore.ieee.org/
- **ACM Digital Library**: https://dl.acm.org/

## 📝 Recommended Paper Formats

✅ **Supported**: PDF files (.pdf)
✅ **Best Results**: 
   - Academic papers with clear section headers
   - Papers with standard structure (Abstract, Introduction, Methods, Results, Conclusion)
   - Text-based PDFs (not scanned images)

⚠️ **For Scanned PDFs**: Use the `--use-unstructured` flag for better OCR

## 🚀 Quick Examples

### Ingest a sample paper
```bash
python main.py ingest data/sample_papers/research_paper.pdf
```

### Batch ingest multiple papers
```bash
for pdf in data/sample_papers/*.pdf; do
    python main.py ingest "$pdf"
done
```

### Ingest with advanced parsing
```bash
python main.py ingest data/sample_papers/paper.pdf --use-unstructured
```

## 📊 Sample Paper Suggestions

Here are some example papers you can try (download from arXiv):

1. **"Attention Is All You Need"** (Transformer paper)
   - arXiv: 1706.03762
   - Great for testing NLP papers

2. **"BERT: Pre-training of Deep Bidirectional Transformers"**
   - arXiv: 1810.04805
   - Well-structured paper

3. **"ResNet: Deep Residual Learning for Image Recognition"**
   - arXiv: 1512.03385
   - Computer vision classic

4. **Any recent arXiv paper in your field of interest**

## 🗂️ File Naming Convention (Recommended)

```
[Author]_[Year]_[ShortTitle].pdf

Examples:
- Vaswani_2017_Attention.pdf
- Devlin_2018_BERT.pdf
- He_2015_ResNet.pdf
```

## 🔍 Checking Your Data

```bash
# List all PDFs in data folder
find data/ -name "*.pdf"

# Count PDFs
find data/ -name "*.pdf" | wc -l

# Check file sizes
du -h data/sample_papers/
```

## 💡 Tips

1. **Start Small**: Begin with a 5-10 page paper to test the system
2. **Organize by Topic**: Create subfolders for different research areas
3. **Keep Originals**: Move processed papers to `data/processed/` folder
4. **Clean PDFs**: Text-based PDFs work better than scanned images
5. **Check Sections**: Papers with clear section headers work best

## 🗑️ Cleaning Up

```bash
# Remove all sample PDFs (be careful!)
rm data/sample_papers/*.pdf

# Remove processed PDFs
rm data/processed/*.pdf

# Clear outputs
rm data/output/*.txt
```

## 📂 .gitignore

The data folder is configured in `.gitignore` to prevent accidentally committing large PDF files:

```
# Data folder
data/sample_papers/*.pdf
data/processed/*.pdf
data/output/*
!data/sample_papers/README.md
```

## 🎓 Example Workflow

```bash
# 1. Download a paper from arXiv
wget https://arxiv.org/pdf/1706.03762.pdf -O data/sample_papers/attention.pdf

# 2. Ingest it
python main.py ingest data/sample_papers/attention.pdf

# 3. Query it
python main.py query \
  --paper-id paper_xxx \
  --query "What is the multi-head attention mechanism?"

# 4. Move to processed
mv data/sample_papers/attention.pdf data/processed/
```

## ⚠️ Important Notes

- **Copyright**: Only use papers you have the right to access
- **Size Limits**: The system works best with papers under 50 pages
- **File Format**: Only PDF files are supported
- **Language**: Currently optimized for English papers

---

**Ready to add your papers?** Just drop PDFs in `data/sample_papers/` and start querying!
