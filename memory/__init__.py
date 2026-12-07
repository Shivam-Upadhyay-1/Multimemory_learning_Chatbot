"""Cognitive Memory RAG with a typed attention block.

Layout follows the PRD/TRD file map (Part VII.2):
    schemas, store_sqlite, embedder, vector_index, llm, service
    write/  — extraction, normalisation, write gate, writer, outbox worker
    read/   — query understanding, router, retrievers, fusion, composer, trace
    attention/ — heuristic (Stage A); learned block comes in Phase 4
"""
