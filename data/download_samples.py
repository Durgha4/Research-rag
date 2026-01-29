#!/usr/bin/env python3
"""
Helper script to download sample research papers from arXiv.
"""
import os
import sys
import urllib.request
from pathlib import Path


# Sample papers with arXiv IDs
SAMPLE_PAPERS = {
    "1": {
        "name": "Attention Is All You Need (Transformer)",
        "arxiv_id": "1706.03762",
        "filename": "vaswani_2017_attention.pdf",
        "description": "The original Transformer paper - foundational for modern NLP"
    },
    "2": {
        "name": "BERT: Pre-training of Deep Bidirectional Transformers",
        "arxiv_id": "1810.04805",
        "filename": "devlin_2018_bert.pdf",
        "description": "BERT paper - revolutionized NLP transfer learning"
    },
    "3": {
        "name": "ResNet: Deep Residual Learning",
        "arxiv_id": "1512.03385",
        "filename": "he_2015_resnet.pdf",
        "description": "ResNet paper - breakthrough in computer vision"
    },
    "4": {
        "name": "GPT-3: Language Models are Few-Shot Learners",
        "arxiv_id": "2005.14165",
        "filename": "brown_2020_gpt3.pdf",
        "description": "GPT-3 paper - demonstrates few-shot learning at scale"
    },
    "5": {
        "name": "Adam: A Method for Stochastic Optimization",
        "arxiv_id": "1412.6980",
        "filename": "kingma_2014_adam.pdf",
        "description": "Adam optimizer - widely used in deep learning"
    }
}


def download_paper(arxiv_id: str, filename: str, target_dir: str = "data/sample_papers"):
    """Download a paper from arXiv."""
    # Create directory if it doesn't exist
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    
    # Construct URL
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    filepath = os.path.join(target_dir, filename)
    
    # Check if file already exists
    if os.path.exists(filepath):
        print(f"✓ File already exists: {filename}")
        return True
    
    print(f"Downloading {filename}...")
    print(f"  URL: {url}")
    
    try:
        # Download with progress
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded * 100 / total_size, 100)
            print(f"\r  Progress: {percent:.1f}%", end='', flush=True)
        
        urllib.request.urlretrieve(url, filepath, reporthook=show_progress)
        print(f"\n✓ Downloaded: {filepath}")
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading {filename}: {e}")
        return False


def show_menu():
    """Display menu of available papers."""
    print("\n" + "="*70)
    print("SAMPLE PAPER DOWNLOADER")
    print("="*70)
    print("\nAvailable Papers:\n")
    
    for key, paper in SAMPLE_PAPERS.items():
        print(f"{key}. {paper['name']}")
        print(f"   arXiv: {paper['arxiv_id']}")
        print(f"   {paper['description']}\n")
    
    print("A. Download ALL papers")
    print("Q. Quit\n")


def main():
    """Main function."""
    # Check if we're in the right directory
    if not os.path.exists("main.py"):
        print("⚠ Please run this script from the research_paper_rag/ directory")
        print("Usage: python data/download_samples.py")
        sys.exit(1)
    
    while True:
        show_menu()
        choice = input("Enter your choice: ").strip().upper()
        
        if choice == 'Q':
            print("\nGoodbye!")
            break
        
        elif choice == 'A':
            # Download all papers
            print("\n" + "="*70)
            print("DOWNLOADING ALL PAPERS")
            print("="*70 + "\n")
            
            success_count = 0
            for paper in SAMPLE_PAPERS.values():
                if download_paper(paper['arxiv_id'], paper['filename']):
                    success_count += 1
                print()
            
            print(f"\n✓ Downloaded {success_count}/{len(SAMPLE_PAPERS)} papers")
            print(f"✓ Papers saved to: data/sample_papers/")
            print("\nNext steps:")
            print("  1. python main.py ingest data/sample_papers/[filename].pdf")
            print("  2. python main.py query --paper-id paper_xxx --query 'Your question'\n")
            break
        
        elif choice in SAMPLE_PAPERS:
            # Download selected paper
            paper = SAMPLE_PAPERS[choice]
            print("\n" + "="*70)
            print(f"DOWNLOADING: {paper['name']}")
            print("="*70 + "\n")
            
            if download_paper(paper['arxiv_id'], paper['filename']):
                print(f"\n✓ Paper saved to: data/sample_papers/{paper['filename']}")
                print("\nNext steps:")
                print(f"  1. python main.py ingest data/sample_papers/{paper['filename']}")
                print("  2. python main.py query --paper-id paper_xxx --query 'Your question'\n")
            
            input("Press Enter to continue...")
        
        else:
            print("\n⚠ Invalid choice. Please try again.\n")
            input("Press Enter to continue...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
        sys.exit(0)
