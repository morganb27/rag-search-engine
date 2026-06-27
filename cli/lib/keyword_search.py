import os
import string
import pickle
from nltk.stem import PorterStemmer
from collections import defaultdict
from .search_utils import DEFAULT_SEARCH_LIMIT, load_movies, load_stopwords
from collections import Counter
import math


STOPWORDS = load_stopwords()
STEMMER = PorterStemmer()

class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap = {}
        self.term_frequencies = defaultdict(Counter)

    def get_documents(self, term):
        term = preprocess_text(term)
        return sorted(self.index.get(term, set()))
    
    def get_tf(self, doc_id, term):
        return self.term_frequencies.get(doc_id, {}).get(term, 0)
    
    def get_idf(self, term):
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index.get(term, set()))
        return math.log((total_doc_count + 1) / (term_match_doc_count + 1))
    
    def get_tfidf(self, doc_id, term):
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf
    
    def get_bm25_idf(self, term: str) -> float:
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index.get(term, set()))
        return math.log((total_doc_count - term_match_doc_count + 0.5) / (term_match_doc_count + 0.5) + 1)

    def build(self):
        movies = load_movies()
        for movie in movies:
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, f"{movie['title']} {movie['description']}")

    def save(self):
        os.makedirs("cache", exist_ok=True)
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)

    def __add_document(self, doc_id, text):
        text = preprocess_text(text)
        for word in text.split():
            self.index[word].add(doc_id)
            self.term_frequencies[doc_id][word] += 1

    def load(self):
        with open("cache/index.pkl", "rb") as f:
            self.index = pickle.load(f)
            
        with open("cache/docmap.pkl", "rb") as f:
            self.docmap = pickle.load(f)
        
        with open("cache/term_frequencies.pkl", "rb") as f:
            self.term_frequencies = pickle.load(f)




def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    movies = load_movies()
    results = []
    for movie in movies:
        preprocessed_query = preprocess_text(query).split()
        preprocessed_title = preprocess_text(movie["title"]).split()
        if any(token in part for token in preprocessed_query for part in preprocessed_title):
            results.append(movie)
            if len(results) >= limit:
                break
    return results


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(word for word in text.split() if word not in STOPWORDS)
    text = " ".join(STEMMER.stem(word) for word in text.split())
    return text

def tokenize_term(term: str) -> str:
    tokens = preprocess_text(term).split()
    if len(tokens) != 1:
        raise ValueError(f"Expected exactly one token, got {len(tokens)} for term: '{term}'")
    return tokens[0]