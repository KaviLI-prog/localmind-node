"""LocalMind document Q&A: stdlib TF-IDF retrieval over user-pasted/uploaded text.

No embeddings service, no uploads: documents live on-device only (optional local persistence by server), retrieval is
lexical (BM25-flavoured TF-IDF), answers come from the local Ollama model when
reachable, else extractive (top passages verbatim) so the feature always works.
"""
from __future__ import annotations
import math, re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]", re.I)
STOP = set("the a an and or of to in is are was were for on with as by at from this that it be".split())

def tokens(text):
    return [t.lower() for t in TOKEN.findall(text) if t.lower() not in STOP and len(t) > 1 or '\u4e00' <= t <= '\u9fff']

def chunk_text(text, size=700, overlap=120):
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    chunks, i = [], 0
    while i < len(text):
        end = min(len(text), i + size)
        if end < len(text):  # prefer sentence/paragraph boundary
            cut = max(text.rfind("\n\n", i, end), text.rfind(". ", i, end), text.rfind("。", i, end))
            if cut > i + size // 2:
                end = cut + 1
        chunks.append(text[i:end].strip())
        if end >= len(text):
            break
        i = max(i + 1, end - overlap)
    return [c for c in chunks if c]

class DocIndex:
    """In-memory index: add documents, retrieve cited passages for a question."""
    def __init__(self):
        self.chunks = []  # {doc, idx, text, tf}
        self.df = Counter()
        self.raw = []  # {name,text} for local persistence/export

    def add(self, name, text):
        parts = chunk_text(text)
        for j, p in enumerate(parts):
            tf = Counter(tokens(p))
            self.chunks.append({"doc": name, "idx": j, "text": p, "tf": tf})
            for t in tf:
                self.df[t] += 1
        self.raw.append({"name": name, "text": text})
        return {"doc": name, "chunks": len(parts), "chars": len(text)}

    def export_docs(self):
        return list(self.raw)

    def clear(self):
        self.chunks, self.df, self.raw = [], Counter(), []

    def stats(self):
        docs = sorted({c["doc"] for c in self.chunks})
        return {"documents": docs, "chunks": len(self.chunks)}

    def search(self, question, k=4):
        q = Counter(tokens(question))
        if not q or not self.chunks:
            return []
        n = len(self.chunks)
        scored = []
        for c in self.chunks:
            score = 0.0
            for t, qn in q.items():
                if t in c["tf"]:
                    idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    tf = c["tf"][t]
                    score += qn * idf * (tf * 2.2) / (tf + 1.2)  # BM25-ish saturation
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda x: -x[0])
        return [{"doc": c["doc"], "chunk": c["idx"], "score": round(s, 3), "text": c["text"]}
                for s, c in scored[:k]]

    def build_prompt(self, question, hits):
        ctx = "\n\n".join(f"[{i+1}] ({h['doc']} #{h['chunk']}) {h['text']}" for i, h in enumerate(hits))
        return ("Answer using ONLY the passages below. Cite sources like [1]. "
                "If the passages do not contain the answer, say so plainly.\n\n"
                f"Passages:\n{ctx}\n\nQuestion: {question}")

    def extractive_answer(self, hits):
        if not hits:
            return "No relevant passage found in your documents. Add a document or rephrase the question."
        lines = ["Local model runtime is offline, so here are the most relevant passages verbatim:"]
        for i, h in enumerate(hits):
            lines.append(f"\n[{i+1}] {h['doc']} #{h['chunk']}:\n{h['text'][:500]}")
        return "\n".join(lines)
