import math
import heapq
from collections import Counter, defaultdict

from cs329z_hw1.tokenizer import tokenize


class BM25Index:
    def __init__(self, docs: list[str]):
        self.k1 = 1.5
        self.b = 0.75
        self.N = len(docs)
        # {term: {doc_id : term_freq}}
        self.inverted_index = defaultdict(dict)
        self.doc_lengths = []
        
        for doc_id, doc in enumerate(docs):
            tokens = tokenize(doc)
            self.doc_lengths.append(len(tokens))
            terms_count = Counter(tokens)
            for term, freq in terms_count.items():
                self.inverted_index[term][doc_id] = freq

        self.avgdl = ( 
            sum(self.doc_lengths) / self.N
            if self.N > 0 else 0.0
        )


    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        query_terms = set(tokenize(query))
        if not query_terms or self.avgdl == 0:
            return []

        scoresByDocId = defaultdict(float)
        for term in query_terms:
            freqMap = self.inverted_index.get(term)
            if not freqMap:
                continue
            # document frequency
            df = len(freqMap)
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))

            for doc_id, tf in freqMap.items():
                dl = self.doc_lengths[doc_id]

                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score = idf * tf * (self.k1 + 1) / denominator
                scoresByDocId[doc_id] += score

        return heapq.nsmallest(k, scoresByDocId.items(), key=lambda item: (-item[1], item[0]))