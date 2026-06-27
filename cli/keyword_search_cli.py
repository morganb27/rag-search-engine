#!/usr/bin/env python3

import argparse
from lib.keyword_search import search_command, tokenize_term, InvertedIndex
from lib.search_utils import DEFAULT_SEARCH_LIMIT

MOVIES = []

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    build_parser = subparsers.add_parser("build", help="Build the inverted index")
    tf_parser = subparsers.add_parser("tf", help="Get term frequency for a term in a document")
    idf_parser = subparsers.add_parser("idf", help="Calculate the IDF score of a term across all documents")
    tfidf_parser = subparsers.add_parser("tfidf", help="Calculate the TF-IDF score of a term in a document")
    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")

    search_parser.add_argument("query", type=str, help="Search query")

    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to search")

    idf_parser.add_argument("term", type=str, help="Term to search")

    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term to search")

    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            inverted_index = InvertedIndex()
            try:
                inverted_index.load()
            except FileNotFoundError:
                print("Error: index not found. Please run the 'build' command first.")
                exit(1)
            doc_ids = []
            for token in args.query.split():
                doc_ids.extend(inverted_index.get_documents(token))
            
            for doc_id in doc_ids[:DEFAULT_SEARCH_LIMIT]:
                doc = inverted_index.docmap[doc_id]
                print(f"{doc.get("id", "")}. {doc.get("title", "")}")

        case "build":
            inverted_index = InvertedIndex()
            inverted_index.build()
            inverted_index.save()
        
        case "tf":
            print(f"Searching term frequencies for: {args.term} in doc {args.doc_id}")
            inverted_index = InvertedIndex()
            try:
                inverted_index.load()
            except FileNotFoundError:
                print("Error: index not found. Please run the 'build' command first.")
                exit(1)
            token = tokenize_term(args.term)
            print(inverted_index.get_tf(args.doc_id, args.term))
        
        case "idf":
            print(f"Calculating IDF score of: {args.term} across all documents")
            inverted_index = InvertedIndex()
            try:
                inverted_index.load()
            except FileNotFoundError:
                print("Error: index not found. Please run the 'build' command first.")
                exit(1)
            token = tokenize_term(args.term)
            idf = inverted_index.get_idf(token)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        
        case "tfidf":
            print(f"Calculating TF-IDF score of: {args.term} in doc {args.doc_id}")
            inverted_index = InvertedIndex()
            try:
                inverted_index.load()
            except FileNotFoundError:
                print("Error: index not found. Please run the 'build' command first.")
                exit(1)
            token = tokenize_term(args.term)
            tf_idf = inverted_index.get_tfidf(args.doc_id, token)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        
        case "bm25idf":
            print(f"Calculating BM25 score of: {args.term}")
            inverted_index = InvertedIndex()
            try:
                inverted_index.load()
            except FileNotFoundError:
                print("Error: index not found. Please run the 'build' command first.")
                exit(1)
            token = tokenize_term(args.term)
            bm25idf = inverted_index.get_bm25_idf(token)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")


        
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()