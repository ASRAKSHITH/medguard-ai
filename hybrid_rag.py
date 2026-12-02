"""
MedGuard AI — Hybrid RAG Engine (BM25 Lexical + Dense Vector + RRF + Provenance)
================================================================================
Core Retrieval & Provenance Concepts Implemented:
1. Structure-Aware Section Chunking:
   - Chunks official US FDA SPL labels by clinical section (boxed_warning,
     drug_interactions, contraindications, dosage) with metadata provenance
     rather than fixed-character slicing that splits safety warnings mid-sentence.
2. Okapi BM25 (Sparse Lexical Retrieval):
   - Captures exact medical identifiers, enzyme codes, and numeric thresholds
     (e.g., CYP2C9, eGFR 30, INR 2.0-3.0).
3. Semantic Vector Retrieval (Cosine Similarity):
   - Uses TF-IDF word/bigram vectors with clinical synonym expansion to match
     lay paraphrases ("stomach bleed" <-> "gastrointestinal hemorrhage").
4. Reciprocal Rank Fusion (RRF):
   - Merges unbounded BM25 scores and bounded [0,1] cosine scores cleanly using
     rank positions: RRF(d) = 1/(k + rank_bm25) + 1/(k + rank_vec), where k=60.
5. Inline Provenance & Deterministic Conflict Resolution:
   - Every chunk carries inline claim-to-source metadata (`source_id`, `authority_rank`, `effective_date`).
   - Detects conflicting clinical thresholds across sources, resolves via an explicit
     policy ('prefer_authoritative', 'prefer_newer', or 'escalate_to_human'), and
     writes an immutable audit record to `logs/conflict_audit.jsonl`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
CONFLICT_AUDIT_LOG = LOG_DIR / "conflict_audit.jsonl"


@dataclass
class ProvenanceChunk:
    chunk_id: str
    drug_name: str
    section: str
    text: str
    source_id: str
    authority: str               # e.g., "US FDA SPL (Authoritative)" vs "Legacy Clinic Note"
    authority_rank: int          # Higher = more authoritative (10 = FDA, 5 = Peer Guideline, 1 = Blog/Note)
    effective_date: str          # YYYY-MM-DD
    numeric_thresholds: List[str]


# Clinical synonym expansion map to boost semantic vector recall for medical paraphrases
CLINICAL_SYNONYMS = {
    "stomach bleed": "gastrointestinal bleeding hemorrhage ulceration",
    "blood thinner": "anticoagulant warfarin inr bleeding",
    "painkiller": "nsaid ibuprofen naproxen aspirin",
    "kidney": "renal egfr nephropathy papillary necrosis",
    "diabetes pill": "metformin lactic acidosis",
    "heart attack": "myocardial infarction cardiovascular thrombotic",
    "liver": "hepatic cyp2c9 metabolism",
}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_.-]+", text.lower())


def _extract_numeric_thresholds(text: str) -> List[str]:
    """Extracts clinical numeric entities like 'eGFR 30', '30% to 50%', 'INR 2.0 to 3.0'."""
    patterns = [
        r"(?:egfr\s*(?:below|<|<=|between)?\s*\d+(?:\s*(?:to|and|-)\s*\d+)?)",
        r"(?:inr\s*(?:is|typically|of)?\s*\d+(?:\.\d+)?(?:\s*to\s*\d+(?:\.\d+)?)?)",
        r"(?:\d+(?:\.\d+)?\s*(?:mg|ml/min|%|fold))",
    ]
    found: List[str] = []
    lower = text.lower()
    for pat in patterns:
        found.extend(re.findall(pat, lower))
    return sorted(set(found))


class OkapiBM25:
    """Pure-Python Okapi BM25 lexical ranker (k1=1.5, b=0.75)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_tokens: List[List[str]] = []
        self.doc_freqs: Counter = Counter()
        self.doc_lens: List[int] = []
        self.avg_dl: float = 0.0
        self.n_docs: int = 0

    def fit(self, documents: List[str]) -> None:
        self.corpus_tokens = [_tokenize(doc) for doc in documents]
        self.n_docs = len(self.corpus_tokens)
        self.doc_lens = [len(toks) for toks in self.corpus_tokens]
        self.avg_dl = sum(self.doc_lens) / max(self.n_docs, 1)
        self.doc_freqs = Counter()
        for toks in self.corpus_tokens:
            for term in set(toks):
                self.doc_freqs[term] += 1

    def score_all(self, query: str) -> List[float]:
        q_tokens = _tokenize(query)
        scores = [0.0] * self.n_docs
        for term in q_tokens:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, doc_toks in enumerate(self.corpus_tokens):
                tf = doc_toks.count(term)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-6)))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores


class HybridClinicalRAG:
    """
    Hybrid RAG combining:
      1. Okapi BM25 (exact lexical/code/dosage matching)
      2. Semantic Vector Cosine Similarity (word + char_wb n-gram dense space + clinical synonyms)
      3. Reciprocal Rank Fusion (RRF, k=60)
      4. Inline Provenance & Conflict Resolution with Audit Logging
    """

    def __init__(self, rrf_k: int = 60):
        self.rrf_k = rrf_k
        self.chunks: List[ProvenanceChunk] = []
        self.bm25 = OkapiBM25()
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.doc_vectors = None
        self._seed_baseline_knowledge()

    def _expand_semantic_text(self, text: str) -> str:
        lower = text.lower()
        extras = []
        for phrase, syn in CLINICAL_SYNONYMS.items():
            if phrase in lower or any(w in lower for w in phrase.split() if len(w) > 4):
                extras.append(syn)
        return f"{text} {' '.join(extras)}".strip()

    def _seed_baseline_knowledge(self) -> None:
        """
        Seeds the index with authoritative US FDA SPL sections alongside an older
        2019 legacy clinic note so conflict detection and authority-based resolution
        can be verified deterministically.
        """
        initial_chunks = [
            ProvenanceChunk(
                chunk_id="fda-warfarin-boxed",
                drug_name="warfarin",
                section="boxed_warning",
                text="BOXED WARNING: Warfarin sodium can cause major or fatal bleeding. Perform regular monitoring of INR (target INR 2.0 to 3.0). Bleeding risk increases markedly with concurrent NSAIDs or age > 65.",
                source_id="FDA-SPL:warfarin-2025-09#boxed_warning",
                authority="US FDA Official Label (SPL)",
                authority_rank=10,
                effective_date="2025-09-14",
                numeric_thresholds=["inr 2.0 to 3.0"],
            ),
            ProvenanceChunk(
                chunk_id="fda-warfarin-interactions-nsaid",
                drug_name="warfarin",
                section="drug_interactions",
                text="NSAIDs (Ibuprofen, Naproxen, Aspirin): Concomitant use of NSAIDs with warfarin increases serious gastrointestinal bleeding and ulceration risk by 3-fold to 6-fold. Avoid concurrent NSAIDs; consider acetaminophen as a safer counterfactual analgesic while monitoring INR.",
                source_id="FDA-SPL:warfarin-2025-09#drug_interactions",
                authority="US FDA Official Label (SPL)",
                authority_rank=10,
                effective_date="2025-09-14",
                numeric_thresholds=["3-fold", "6-fold"],
            ),
            ProvenanceChunk(
                chunk_id="fda-warfarin-interactions-cyp2c9",
                drug_name="warfarin",
                section="drug_interactions",
                text="CYP2C9 Inhibitors (Amiodarone, Fluconazole, Metronidazole): Potent inhibition of CYP2C9 markedly increases warfarin exposure; reduce warfarin maintenance dose by 30% to 50% and check INR within 3 to 5 days.",
                source_id="FDA-SPL:warfarin-2025-09#drug_interactions_cyp2c9",
                authority="US FDA Official Label (SPL)",
                authority_rank=10,
                effective_date="2025-09-14",
                numeric_thresholds=["30%", "50%"],
            ),
            ProvenanceChunk(
                chunk_id="fda-metformin-renal-2025",
                drug_name="metformin",
                section="contraindications",
                text="CONTRAINDICATION (Renal Impairment): Metformin is strictly contraindicated in patients with severe renal impairment defined as eGFR below 30 mL/min/1.73 m2 due to fatal lactic acidosis risk. Initiation is not recommended for eGFR between 30 and 45 mL/min.",
                source_id="FDA-SPL:metformin-2025-08#contraindications",
                authority="US FDA Official Label (SPL)",
                authority_rank=10,
                effective_date="2025-08-19",
                numeric_thresholds=["egfr below 30", "egfr between 30 and 45"],
            ),
            # Older lower-authority source included to test provenance conflict resolution
            ProvenanceChunk(
                chunk_id="legacy-note-metformin-2019",
                drug_name="metformin",
                section="renal_dosing_note",
                text="LEGACY CLINIC PROTOCOL (2019): Metformin should be strictly contraindicated whenever eGFR falls below 60 mL/min/1.73 m2 regardless of stability.",
                source_id="INTERNAL-NOTE:clinic-draft-2019-04#renal",
                authority="Legacy Internal Clinic Draft",
                authority_rank=2,
                effective_date="2019-04-10",
                numeric_thresholds=["egfr below 60"],
            ),
            ProvenanceChunk(
                chunk_id="fda-ibuprofen-renal-cv",
                drug_name="ibuprofen",
                section="warnings_and_cautions",
                text="Ibuprofen (NSAID) carries Boxed Warnings for cardiovascular thrombotic events (myocardial infarction, stroke) and serious gastrointestinal bleeding. Avoid NSAIDs in advanced kidney disease (eGFR below 30 mL/min) or when combined with ACE inhibitors (Lisinopril) and diuretics.",
                source_id="FDA-SPL:ibuprofen-2025-11#warnings",
                authority="US FDA Official Label (SPL)",
                authority_rank=10,
                effective_date="2025-11-02",
                numeric_thresholds=["egfr below 30"],
            ),
        ]
        self.chunks.extend(initial_chunks)
        self._rebuild_indexes()

    def _rebuild_indexes(self) -> None:
        raw_texts = [f"{c.drug_name} {c.section} {c.text}" for c in self.chunks]
        self.bm25.fit(raw_texts)

        expanded_texts = [self._expand_semantic_text(t) for t in raw_texts]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.doc_vectors = self.vectorizer.fit_transform(expanded_texts)

    def ingest_fda_label(self, drug_name: str, label_data: Dict[str, Any]) -> int:
        """
        Structure-aware chunking: converts a trimmed FDA label from Phase 1 MCP
        into section-tagged ProvenanceChunks and rebuilds BM25 + Vector indexes.
        """
        set_id = label_data.get("set_id", f"live-{drug_name}")
        eff_raw = str(label_data.get("effective_time", "20250101"))
        eff_date = (
            f"{eff_raw[:4]}-{eff_raw[4:6]}-{eff_raw[6:8]}"
            if len(eff_raw) >= 8 and eff_raw[:8].isdigit()
            else "2025-01-01"
        )
        sections = [
            "boxed_warning",
            "contraindications",
            "drug_interactions",
            "warnings_and_cautions",
            "dosage_and_administration",
        ]
        added = 0
        existing_ids = {c.chunk_id for c in self.chunks}

        for sec in sections:
            val = label_data.get(sec)
            if not val:
                continue
            text_block = " ".join(val) if isinstance(val, list) else str(val)
            text_block = re.sub(r"\s+", " ", text_block).strip()
            if not text_block:
                continue

            chunk_id = f"live-fda-{drug_name.lower()}-{sec}"
            if chunk_id in existing_ids:
                continue

            self.chunks.append(
                ProvenanceChunk(
                    chunk_id=chunk_id,
                    drug_name=drug_name.lower(),
                    section=sec,
                    text=text_block[:700],
                    source_id=f"LIVE-FDA-SPL:{set_id}#{sec}",
                    authority="US FDA Live OpenFDA Label (SPL)",
                    authority_rank=10,
                    effective_date=eff_date,
                    numeric_thresholds=_extract_numeric_thresholds(text_block),
                )
            )
            added += 1

        if added > 0:
            self._rebuild_indexes()
        return added

    def _detect_and_resolve_conflicts(
        self,
        top_chunks: List[ProvenanceChunk],
        policy: Literal["prefer_authoritative", "prefer_newer", "escalate_to_human"] = "prefer_authoritative",
    ) -> List[Dict[str, Any]]:
        """
        Provenance Conflict Detection & Resolution:
        Inspects retrieved chunks for the same medication to detect disagreeing
        numeric clinical thresholds (e.g., eGFR < 30 vs eGFR < 60).
        Applies an explicit resolution rule rather than allowing an LLM to average
        contradictory thresholds, and records every conflict in `logs/conflict_audit.jsonl`.
        """
        conflicts: List[Dict[str, Any]] = []
        by_drug: Dict[str, List[ProvenanceChunk]] = {}
        for c in top_chunks:
            by_drug.setdefault(c.drug_name, []).append(c)

        for drug, group in by_drug.items():
            if len(group) < 2:
                continue
            # Check for differing eGFR thresholds across distinct authorities/dates
            egfr_chunks = [c for c in group if any("egfr" in t for t in c.numeric_thresholds)]
            if len(egfr_chunks) >= 2:
                thresh_sets = [tuple(t for t in c.numeric_thresholds if "egfr" in t) for c in egfr_chunks]
                if len(set(thresh_sets)) > 1:
                    c1, c2 = egfr_chunks[0], egfr_chunks[1]
                    if policy == "prefer_authoritative":
                        winner = c1 if c1.authority_rank >= c2.authority_rank else c2
                        loser = c2 if winner is c1 else c1
                        resolution = f"Selected '{winner.source_id}' ({winner.authority}, rank={winner.authority_rank}) over '{loser.source_id}' (rank={loser.authority_rank})."
                    elif policy == "prefer_newer":
                        winner = c1 if c1.effective_date >= c2.effective_date else c2
                        loser = c2 if winner is c1 else c1
                        resolution = f"Selected newer source '{winner.source_id}' ({winner.effective_date}) over '{loser.source_id}' ({loser.effective_date})."
                    else:
                        winner = None
                        resolution = "ESCALATE_TO_HUMAN: Conflicting clinical eGFR thresholds require pharmacist review."

                    conflict_record = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "drug_name": drug,
                        "conflict_type": "NUMERIC_THRESHOLD_DISAGREEMENT",
                        "policy_applied": policy,
                        "sources_in_conflict": [
                            {"source_id": c1.source_id, "authority": c1.authority, "date": c1.effective_date, "thresholds": c1.numeric_thresholds},
                            {"source_id": c2.source_id, "authority": c2.authority, "date": c2.effective_date, "thresholds": c2.numeric_thresholds},
                        ],
                        "winning_source_id": winner.source_id if winner else None,
                        "resolution_summary": resolution,
                    }
                    conflicts.append(conflict_record)

                    # Persist conflict audit record even after resolution for clinical traceability
                    with open(CONFLICT_AUDIT_LOG, "a", encoding="utf-8") as f:
                        f.write(json.dumps(conflict_record) + "\n")

        return conflicts

    def search(
        self,
        query: str,
        top_k: int = 3,
        conflict_policy: Literal["prefer_authoritative", "prefer_newer", "escalate_to_human"] = "prefer_authoritative",
    ) -> Dict[str, Any]:
        """
        Runs BM25, Vector Semantic, and Hybrid (RRF) side-by-side so you can
        inspect exact scores, rankings, provenance citations, and conflicts.
        """
        # 1. BM25 Lexical Scores
        bm25_scores = self.bm25.score_all(query)
        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)
        bm25_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}

        # 2. Vector Semantic Scores
        assert self.vectorizer is not None and self.doc_vectors is not None
        expanded_q = self._expand_semantic_text(query)
        q_vec = self.vectorizer.transform([expanded_q])
        vec_scores = cosine_similarity(q_vec, self.doc_vectors)[0].tolist()
        vec_order = sorted(range(len(self.chunks)), key=lambda i: vec_scores[i], reverse=True)
        vec_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(vec_order)}

        # 3. Hybrid Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[int, float] = {}
        for idx in range(len(self.chunks)):
            # Only reward retrievers that actually matched (> 0 score)
            b_contrib = (1.0 / (self.rrf_k + bm25_ranks[idx])) if bm25_scores[idx] > 0 else 0.0
            v_contrib = (1.0 / (self.rrf_k + vec_ranks[idx])) if vec_scores[idx] > 0 else 0.0
            rrf_scores[idx] = round(b_contrib + v_contrib, 5)

        hybrid_order = sorted(range(len(self.chunks)), key=lambda i: rrf_scores[i], reverse=True)

        def _format_results(indices: List[int], score_list: List[float] | Dict[int, float]) -> List[Dict[str, Any]]:
            out = []
            for rank, idx in enumerate(indices[:top_k], start=1):
                c = self.chunks[idx]
                sc = score_list[idx]
                out.append({
                    "rank": rank,
                    "score": round(float(sc), 4),
                    "chunk_id": c.chunk_id,
                    "drug_name": c.drug_name,
                    "section": c.section,
                    "source_id": c.source_id,
                    "authority": c.authority,
                    "effective_date": c.effective_date,
                    "inline_citation": f"[{c.source_id} | {c.effective_date}]",
                    "text": c.text,
                })
            return out

        top_hybrid_chunks = [self.chunks[i] for i in hybrid_order[:top_k] if rrf_scores[i] > 0]
        conflicts = self._detect_and_resolve_conflicts(top_hybrid_chunks, policy=conflict_policy)

        return {
            "query": query,
            "total_indexed_chunks": len(self.chunks),
            "bm25_top": _format_results(bm25_order, bm25_scores),
            "vector_top": _format_results(vec_order, vec_scores),
            "hybrid_rrf_top": _format_results(hybrid_order, rrf_scores),
            "conflicts_detected": conflicts,
        }


if __name__ == "__main__":
    rag = HybridClinicalRAG()
    print("=" * 78)
    print("PHASE 2 LAB: HYBRID RAG (BM25 + VECTOR + RRF + PROVENANCE CONFLICT CHECK)")
    print("=" * 78)

    test_queries = [
        ("Exact Identifier Test (BM25 Shines)", "CYP2C9 warfarin dose reduction 30%"),
        ("Paraphrased Intent Test (Vector Shines)", "stomach bleed from painkiller with blood thinner"),
        ("Conflict Resolution Test (Authority Precedence)", "metformin kidney eGFR contraindication threshold"),
    ]

    for label, q in test_queries:
        print(f"\n>>> {label}: '{q}'")
        res = rag.search(q, top_k=3)
        print(f"  BM25 #1:   {res['bm25_top'][0]['source_id']} (score={res['bm25_top'][0]['score']})")
        print(f"  Vector #1: {res['vector_top'][0]['source_id']} (score={res['vector_top'][0]['score']})")
        print(f"  Hybrid #1: {res['hybrid_rrf_top'][0]['source_id']} (RRF={res['hybrid_rrf_top'][0]['score']})")
        if res["conflicts_detected"]:
            c = res["conflicts_detected"][0]
            print(f"  [CONFLICT DETECTED & LOGGED] {c['resolution_summary']}")
