"""
Main application entry point.
Provides CLI interface for the Research Paper RAG system.
"""
import argparse
import sys
from pathlib import Path

from src.ingestion import ingest_research_paper
from src.orchestration import query_paper, visualize_graph
from src.ingestion.embedding_store import EmbeddingStore
from src.config import settings


def ingest_command(args):
    """Handle ingestion command."""
    pdf_path = args.pdf_path
    
    if not Path(pdf_path).exists():
        print(f"Error: PDF file not found: {pdf_path}")
        sys.exit(1)
    
    print(f"\nIngesting research paper: {pdf_path}")
    paper_id = ingest_research_paper(
        pdf_path=pdf_path,
        use_unstructured=args.use_unstructured
    )
    
    print(f"\n✓ Paper successfully ingested!")
    print(f"✓ Paper ID: {paper_id}")
    print(f"\nYou can now query this paper using:")
    print(f"  python main.py query --paper-id {paper_id} --query 'Your question here'")


def query_command(args):
    """Handle query command."""
    paper_id = args.paper_id
    query = args.query
    
    print(f"\nQuerying paper: {paper_id}")
    print(f"Query: {query}\n")
    
    result = query_paper(
        query=query,
        paper_id=paper_id,
        verbose=True
    )
    
    # Optionally save to file
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            f.write(f"Query: {query}\n\n")
            f.write(f"Answer:\n{result['answer']}\n\n")
            f.write(f"Confidence: {result['confidence']:.2f}\n")
            f.write(f"Metadata: {result['metadata']}\n")
        print(f"\n✓ Result saved to: {output_path}")


def stats_command(args):
    """Handle stats command."""
    store = EmbeddingStore()
    
    if args.paper_id:
        stats = store.get_stats(paper_id=args.paper_id)
        print(f"\nStatistics for Paper: {args.paper_id}")
    else:
        stats = store.get_stats()
        print("\nGlobal Statistics")
    
    print("="*60)
    print(f"Total Chunks: {stats.get('total_chunks', 0)}")
    
    if stats.get('section_distribution'):
        print("\nSection Distribution:")
        for section, count in sorted(stats['section_distribution'].items()):
            print(f"  {section}: {count} chunks")
    
    print("="*60)


def visualize_command(args):
    """Handle visualization command."""
    print("\nGenerating workflow visualization...")
    mermaid = visualize_graph()
    
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            f.write(mermaid)
        print(f"✓ Mermaid diagram saved to: {output_path}")


def interactive_mode():
    """Interactive mode for querying papers."""
    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    
    # Get paper ID
    paper_id = input("\nEnter Paper ID: ").strip()
    
    if not paper_id:
        print("Error: Paper ID required")
        return
    
    print(f"\nQuerying paper: {paper_id}")
    print("Type 'exit' or 'quit' to exit\n")
    
    while True:
        try:
            query = input("\nYour question: ").strip()
            
            if query.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
            
            if not query:
                continue
            
            result = query_paper(
                query=query,
                paper_id=paper_id,
                verbose=False
            )
            
            print("\n" + "="*60)
            print("ANSWER")
            print("="*60)
            print(f"\n{result['answer']}\n")
            print(f"Confidence: {result['confidence']:.2f}")
            if result['metadata'].get('sections_used'):
                print(f"Sections: {', '.join(result['metadata']['sections_used'])}")
            print("="*60)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Research Paper Section-Aware RAG System"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest a research paper')
    ingest_parser.add_argument('pdf_path', help='Path to PDF file')
    ingest_parser.add_argument(
        '--use-unstructured',
        action='store_true',
        help='Use UnstructuredPDFLoader for better layout detection'
    )
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query a research paper')
    query_parser.add_argument('--paper-id', required=True, help='Paper ID')
    query_parser.add_argument('--query', required=True, help='Question to ask')
    query_parser.add_argument('--output', help='Output file path (optional)')
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show statistics')
    stats_parser.add_argument('--paper-id', help='Paper ID (optional)')
    
    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Visualize workflow')
    viz_parser.add_argument('--output', default='graph.mmd', help='Output file')
    
    # Interactive command
    subparsers.add_parser('interactive', help='Interactive query mode')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Route to appropriate handler
    if args.command == 'ingest':
        ingest_command(args)
    elif args.command == 'query':
        query_command(args)
    elif args.command == 'stats':
        stats_command(args)
    elif args.command == 'visualize':
        visualize_command(args)
    elif args.command == 'interactive':
        interactive_mode()


if __name__ == "__main__":
    main()
