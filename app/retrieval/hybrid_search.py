import json
from rank_bm25 import BM25Okapi
from app.config import settings
from app.db import get_all_chunks
from app.ingestion.pipeline import get_embeddings, get_pinecone_client

def hybrid_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Performs hybrid search by combining Pinecone semantic search and SQLite BM25 search.
    Results are merged and reranked using Reciprocal Rank Fusion (RRF).
    """
    semantic_results = []
    keyword_results = []
    
    # 1. Try Semantic Search
    try:
        if settings.PINECONE_API_KEY and "YOUR_PINECONE" not in settings.PINECONE_API_KEY:
            embeddings_model = get_embeddings()
            query_vector = embeddings_model.embed_query(query)
            
            pc = get_pinecone_client()
            index = pc.Index(settings.PINECONE_INDEX_NAME)
            
            response = index.query(
                vector=query_vector,
                top_k=20,
                include_metadata=True
            )
            
            for rank, match in enumerate(response.get("matches", [])):
                semantic_results.append({
                    "chunk_id": match.id,
                    "text": match.metadata.get("text", ""),
                    "source": match.metadata.get("source", "unknown"),
                    "page": match.metadata.get("page", 1),
                    "doc_type": match.metadata.get("doc_type", ""),
                    "score": match.score,
                    "rank": rank
                })
    except Exception as e:
        print(f"Semantic search failed/skipped: {e}")
        
    # 2. Try BM25 Keyword Search
    try:
        all_chunks = get_all_chunks()
        if all_chunks:
            # Tokenize corpus for BM25
            corpus = [chunk["text"] for chunk in all_chunks]
            tokenized_corpus = [doc.lower().split() for doc in corpus]
            bm25 = BM25Okapi(tokenized_corpus)
            
            # Tokenize query
            tokenized_query = query.lower().split()
            scores = bm25.get_scores(tokenized_query)
            
            # Rank documents
            ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
            
            rank = 0
            for doc_idx in ranked_indices:
                score = scores[doc_idx]
                if score <= 0:  # Skip non-matching documents
                    continue
                
                chunk = all_chunks[doc_idx]
                keyword_results.append({
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "source": chunk["document_name"],
                    "page": chunk["metadata"].get("page", 1),
                    "doc_type": chunk["metadata"].get("doc_type", ""),
                    "score": score,
                    "rank": rank
                })
                rank += 1
                if rank >= 20:
                    break
    except Exception as e:
        print(f"BM25 search failed/skipped: {e}")
        
    # 3. Reciprocal Rank Fusion (RRF) Reranking
    # RRF Score = 1 / (60 + rank_semantic) + 1 / (60 + rank_keyword)
    k = 60
    rrf_map = {}
    
    # Merge semantic rankings
    for s_res in semantic_results:
        cid = s_res["chunk_id"]
        if cid not in rrf_map:
            rrf_map[cid] = {
                "chunk_id": cid,
                "text": s_res["text"],
                "source": s_res["source"],
                "page": s_res["page"],
                "doc_type": s_res["doc_type"],
                "rrf_score": 0.0,
                "semantic_rank": s_res["rank"],
                "bm25_rank": None
            }
        rrf_map[cid]["rrf_score"] += 1.0 / (k + s_res["rank"])
        
    # Merge BM25 rankings
    for k_res in keyword_results:
        cid = k_res["chunk_id"]
        if cid not in rrf_map:
            rrf_map[cid] = {
                "chunk_id": cid,
                "text": k_res["text"],
                "source": k_res["source"],
                "page": k_res["page"],
                "doc_type": k_res["doc_type"],
                "rrf_score": 0.0,
                "semantic_rank": None,
                "bm25_rank": k_res["rank"]
            }
        rrf_map[cid]["rrf_score"] += 1.0 / (k + k_res["rank"])
        rrf_map[cid]["bm25_rank"] = k_res["rank"]
        
    # Sort candidates by RRF score descending
    fused_candidates = list(rrf_map.values())
    fused_candidates.sort(key=lambda x: x["rrf_score"], reverse=True)
    
    # Return top K
    return fused_candidates[:top_k]
