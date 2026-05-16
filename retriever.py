#!/usr/bin/env python3
"""
Retriever: BM25 + TF-IDF hybrid for SHL catalog.
No external model downloads needed.
"""
import json
import pickle
import re
from pathlib import Path
from typing import Optional
import numpy as np

DATA_DIR = Path(__file__).parent

# Synonyms and role → keyword mapping for query expansion
ROLE_SYNONYMS = {
    "java developer": ["Java", "programming", "backend", "software", "OOP", "JVM"],
    "python developer": ["Python", "programming", "backend", "software", "scripting"],
    "frontend developer": ["JavaScript", "React", "Angular", "CSS", "UI", "web development"],
    "full stack": ["JavaScript", "React", "Node.js", "Python", "Java", "backend", "frontend"],
    "data scientist": ["Python", "machine learning", "ML", "statistics", "data analysis", "SQL"],
    "data analyst": ["data analysis", "SQL", "Excel", "statistics", "business intelligence"],
    "devops": ["Docker", "Kubernetes", "AWS", "cloud", "CI/CD", "automation", "infrastructure"],
    "qa engineer": ["testing", "QA", "Selenium", "automation", "manual testing", "quality assurance"],
    "cloud engineer": ["AWS", "cloud", "Docker", "Kubernetes", "infrastructure", "DevOps"],
    "manager": ["leadership", "management", "personality", "behavior", "OPQ"],
    "director": ["leadership", "executive", "personality", "cognitive", "strategic"],
    "sales": ["sales", "personality", "behavior", "situational judgement"],
    "customer service": ["customer service", "interpersonal", "behavioral", "situational judgement"],
    "graduate": ["graduate", "numerical", "verbal", "inductive", "general ability", "cognitive"],
    "entry level": ["entry level", "general ability", "numerical", "verbal"],
    "business analyst": ["business analyst", "requirements", "stakeholder", "analytical"],
    "project manager": ["project management", "PMP", "planning", "Scrum", "Agile"],
    "scrum master": ["Scrum", "Agile", "sprint", "ceremony", "product owner"],
    "accountant": ["accounting", "financial", "Excel", "numerical", "finance"],
    "security engineer": ["cybersecurity", "security", "network", "ethical hacking"],
    "network engineer": ["networking", "TCP/IP", "routing", "protocols", "infrastructure"],
}

TEST_TYPE_SYNONYMS = {
    "personality": ["P"],
    "behavior": ["P", "B"],
    "cognitive": ["A"],
    "ability": ["A"],
    "aptitude": ["A"],
    "reasoning": ["A"],
    "knowledge": ["K"],
    "skills": ["K"],
    "technical": ["K"],
    "simulation": ["S"],
    "coding": ["S", "K"],
    "programming": ["S", "K"],
    "situational": ["B"],
    "competency": ["C"],
    "360": ["C"],
}


class SHLRetriever:
    def __init__(self):
        self.catalog = None
        self.bm25 = None
        self.tfidf = None
        self.tfidf_matrix = None
        self._load()

    def _build_doc(self, item: dict) -> str:
        """Build a searchable text document for an item."""
        type_labels = {
            "A": "ability aptitude cognitive reasoning numerical verbal inductive deductive",
            "P": "personality behavior traits questionnaire occupational",
            "B": "behavioral situational judgement scenarios",
            "K": "knowledge skills technical",
            "S": "simulation coding programming practical hands-on",
            "C": "competencies 360 feedback development",
            "E": "exercise assessment",
            "D": "development 360 feedback",
        }
        type_str = " ".join(type_labels.get(t, t) for t in item.get("test_types", []))
        levels_str = " ".join(item.get("job_levels", []))
        kw_str = " ".join(item.get("keywords", []))
        langs_str = " ".join(item.get("languages", []))
        
        return f"{item['name']} {item['name']} {item['description']} {type_str} {levels_str} {kw_str} {langs_str}"

    def _load(self):
        from rank_bm25 import BM25Okapi
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        with open(DATA_DIR / "catalog.json") as f:
            self.catalog = json.load(f)

        docs = [self._build_doc(item) for item in self.catalog]
        tokenized = [re.findall(r'\w+', d.lower()) for d in docs]
        
        self.bm25 = BM25Okapi(tokenized)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        self.tfidf_matrix = normalize(self.tfidf.fit_transform(docs))

    def _expand_query(self, query: str) -> str:
        """Expand query with role-specific synonyms."""
        q_lower = query.lower()
        expansions = []
        for role, keywords in ROLE_SYNONYMS.items():
            if role in q_lower:
                expansions.extend(keywords)
        return query + " " + " ".join(expansions)

    def search(self, query: str, top_k: int = 10, 
               filter_test_types: Optional[list] = None,
               filter_job_levels: Optional[list] = None) -> list[dict]:
        """Hybrid BM25 + TF-IDF search with optional filters."""
        from sklearn.preprocessing import normalize
        import scipy.sparse as sp
        
        expanded = self._expand_query(query)
        tokens = re.findall(r'\w+', expanded.lower())

        # BM25 scores
        bm25_scores = np.array(self.bm25.get_scores(tokens))
        
        # TF-IDF cosine scores
        try:
            q_vec = normalize(self.tfidf.transform([expanded]))
            tfidf_scores = (self.tfidf_matrix @ q_vec.T).toarray().flatten()
        except Exception:
            tfidf_scores = np.zeros(len(self.catalog))

        # Normalize scores to [0,1]
        def norm(arr):
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        hybrid = 0.6 * norm(bm25_scores) + 0.4 * norm(tfidf_scores)

        # Apply filters
        mask = np.ones(len(self.catalog), dtype=bool)
        if filter_test_types:
            for i, item in enumerate(self.catalog):
                if not any(t in item.get("test_types", []) for t in filter_test_types):
                    mask[i] = False
        if filter_job_levels:
            for i, item in enumerate(self.catalog):
                item_levels = [l.lower() for l in item.get("job_levels", [])]
                if not any(l.lower() in item_levels for l in filter_job_levels):
                    mask[i] = False

        hybrid[~mask] = -1

        top_indices = np.argsort(hybrid)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if hybrid[idx] < 0:
                continue
            item = self.catalog[idx].copy()
            item["_score"] = float(hybrid[idx])
            results.append(item)

        return results


# Singleton
_retriever = None

def get_retriever() -> SHLRetriever:
    global _retriever
    if _retriever is None:
        _retriever = SHLRetriever()
    return _retriever


if __name__ == "__main__":
    r = get_retriever()
    results = r.search("hiring a Java developer with stakeholder management")
    print("Top results:")
    for res in results[:5]:
        print(f"  [{res['_score']:.3f}] {res['name']} ({res['test_types']})")
