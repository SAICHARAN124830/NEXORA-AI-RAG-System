from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from backend.embeddings.embedder import Embedder
from backend.generation.llm_generator import (
    INSUFFICIENT_EVIDENCE,
    GenerationResult,
    LLMGenerator,
)
from backend.ingestion.chunker import TokenChunker
from backend.ingestion.pdf_extractor import (
    PageContent,
    PDFExtractionError,
    PDFExtractor,
)
from backend.ingestion.service import DocumentIngestionService
from backend.rag_pipeline import RAGPipeline
from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.vector_store import ChromaVectorStore
from database.sqlite_manager import SQLiteManager


def _make_pdf(pages: list[str], *, title: str = "Test document") -> bytes:
    document = pymupdf.open()
    document.set_metadata({"title": title, "author": "NEXORA test"})
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    payload = document.tobytes()
    document.close()
    return payload


def test_pdf_extractor_preserves_metadata_page_numbers_and_scan_diagnostics() -> None:
    payload = _make_pdf(["First page has searchable text.", "", "Third page is searchable."])

    result = PDFExtractor().extract(payload, filename="research.pdf")

    assert result.filename == "research.pdf"
    assert result.sha256_hash
    assert result.page_count == 3
    assert [page.page_number for page in result.pages] == [1, 2, 3]
    assert result.pages[0].text == "First page has searchable text."
    assert result.metadata["title"] == "Test document"
    assert result.scanned_pages == [2]
    assert result.pages[1].is_low_text


def test_pdf_extractor_rejects_empty_and_invalid_files(tmp_path: Path) -> None:
    with pytest.raises(PDFExtractionError, match="empty"):
        PDFExtractor().extract(b"", filename="empty.pdf")

    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_bytes(b"not a PDF")
    with pytest.raises(PDFExtractionError, match="Unable to parse"):
        PDFExtractor().extract(invalid_pdf)


def test_chunker_targets_500_tokens_and_overlaps_with_page_provenance() -> None:
    page_text = ("Research evidence supports reliable retrieval. " * 260).strip()
    pages = [
        PageContent(
            page_number=1,
            text=page_text,
            char_count=len(page_text),
            word_count=len(page_text.split()),
        ),
        PageContent(
            page_number=2,
            text="Second page source text.",
            char_count=len("Second page source text."),
            word_count=4,
        ),
    ]
    chunker = TokenChunker()

    chunks = chunker.chunk_pages(doc_id="doc-1", filename="research.pdf", pages=pages)

    assert len(chunks) > 1
    assert all(chunk.doc_id == "doc-1" for chunk in chunks)
    assert all(chunk.filename == "research.pdf" for chunk in chunks)
    assert all(chunk.page_start <= chunk.page_end for chunk in chunks)
    assert all(chunk.token_count <= 800 for chunk in chunks)
    assert chunks[0].token_count == 500
    assert set(page for chunk in chunks for page in chunk.page_numbers) == {1, 2}
    assert chunks[0].text[-80:] in chunks[1].text
    assert chunks == chunker.chunk_pages(
        doc_id="doc-1",
        filename="research.pdf",
        pages=pages,
    )


def test_chunker_returns_no_chunks_for_scanned_pages() -> None:
    pages = PDFExtractor().extract(_make_pdf([""])).pages

    assert (
        TokenChunker().chunk_pages(
            doc_id="scanned",
            filename="scanned.pdf",
            pages=pages,
        )
        == []
    )


class _DeterministicEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(len(text))] for text in texts]


def _ingestion_service(tmp_path: Path) -> DocumentIngestionService:
    return DocumentIngestionService(
        documents_dir=tmp_path / "documents",
        extractor=PDFExtractor(),
        chunker=TokenChunker(),
        embedder=_DeterministicEmbedder(),  # type: ignore[arg-type]
        vector_store=ChromaVectorStore(tmp_path / "chroma", "test_chunks"),
        database=SQLiteManager(tmp_path / "nexora.db"),
    )


def test_embedding_wrapper_uses_normalized_sentence_transformer_vectors() -> None:
    class FakeModel:
        def encode(self, texts: list[str], **kwargs: object) -> list[list[float]]:
            assert kwargs["normalize_embeddings"] is True
            return [[0.6, 0.8] for _ in texts]

    embedder = Embedder()
    embedder._model = FakeModel()

    assert embedder.embed_texts(["evidence", "source"]) == [[0.6, 0.8], [0.6, 0.8]]
    assert embedder.embed_query("question") == [0.6, 0.8]
    with pytest.raises(ValueError, match="empty"):
        embedder.embed_query(" ")


def test_multiple_pdf_ingestion_persists_metadata_vectors_and_deduplicates(
    tmp_path: Path,
) -> None:
    service = _ingestion_service(tmp_path)
    first_pdf = _make_pdf(["The first document supports retrieval."])
    second_pdf = _make_pdf(["A separate document provides evidence."])

    results = service.ingest_documents([("first.pdf", first_pdf), ("second.pdf", second_pdf)])

    assert [result.status for result in results] == ["indexed", "indexed"]
    documents = service.database.list_documents()
    assert len(documents) == 2
    assert all(document["status"] == "indexed" for document in documents)
    assert len(service.database.get_chunks()) == 2
    assert len(service.vector_store.get_all_chunks()) == 2
    assert all(Path(document["file_path"]).is_file() for document in documents)

    duplicate = service.ingest_documents([("renamed.pdf", first_pdf)])[0]
    assert duplicate.duplicate
    assert duplicate.doc_id == results[0].doc_id
    assert len(service.database.list_documents()) == 2

    assert service.delete_document(results[0].doc_id)
    assert service.database.get_document_by_id(results[0].doc_id) is None
    assert [chunk.doc_id for chunk in service.vector_store.get_all_chunks()] == [results[1].doc_id]


def test_chroma_semantic_query_is_persistent_and_filters_documents(tmp_path: Path) -> None:
    chunks = [
        TokenChunker().chunk_pages(
            doc_id=doc_id,
            filename=f"{doc_id}.pdf",
            pages=[
                PageContent(
                    page_number=1,
                    text=f"Vector evidence for {doc_id}.",
                    char_count=25,
                    word_count=4,
                )
            ],
        )[0]
        for doc_id in ("semantic-a", "semantic-b")
    ]
    store = ChromaVectorStore(tmp_path / "persistent-chroma", "semantic_test")
    store.add_chunks(chunks, [[1.0, 0.0], [0.0, 1.0]])

    results = store.query([1.0, 0.0], top_k=2)
    scoped = ChromaVectorStore(
        tmp_path / "persistent-chroma",
        "semantic_test",
    ).query([0.0, 1.0], top_k=2, doc_ids=["semantic-b"])

    assert results[0]["chunk"].doc_id == "semantic-a"
    assert results[0]["score"] == pytest.approx(1.0)
    assert [item["chunk"].doc_id for item in scoped] == ["semantic-b"]


def test_scanned_only_pdf_is_recorded_as_failed_not_searchable(tmp_path: Path) -> None:
    service = _ingestion_service(tmp_path)
    scanned_pdf = _make_pdf([""])

    result = service.ingest_documents([("scanned.pdf", scanned_pdf)])[0]

    assert result.status == "failed"
    assert "OCR is not enabled" in (result.error_message or "")
    stored = service.database.get_document_by_id(result.doc_id)
    assert stored is not None
    assert stored["status"] == "failed"
    assert stored["chunk_count"] == 0


def test_concurrent_duplicate_upload_is_not_claimed_twice(tmp_path: Path) -> None:
    service = _ingestion_service(tmp_path)
    payload = _make_pdf(["A document still being processed."])
    extraction = PDFExtractor().extract(payload)
    doc_id = "processing-doc"
    path = tmp_path / "documents" / f"{doc_id}.pdf"
    service.database.start_document(
        doc_id=doc_id,
        filename="processing.pdf",
        file_path=str(path),
        sha256_hash=extraction.sha256_hash,
        file_size_bytes=len(payload),
    )

    duplicate = service.ingest_documents([("processing.pdf", payload)])[0]

    assert duplicate.status == "processing"
    assert duplicate.duplicate
    assert len(service.database.list_documents()) == 1


def test_bm25_retrieval_prioritizes_matching_terms_and_respects_document_scope() -> None:
    chunks = [
        TokenChunker().chunk_pages(
            doc_id="doc-a",
            filename="a.pdf",
            pages=[
                PageContent(
                    page_number=1,
                    text="The system uses neural search for the architecture.",
                    char_count=51,
                    word_count=8,
                )
            ],
        )[0],
        TokenChunker().chunk_pages(
            doc_id="doc-b",
            filename="b.pdf",
            pages=[
                PageContent(
                    page_number=2,
                    text="The xylophone appears in the source specification.",
                    char_count=49,
                    word_count=7,
                )
            ],
        )[0],
    ]
    retriever = BM25Retriever()
    retriever.rebuild(chunks)

    results = retriever.search("xylophone")

    assert [result["chunk"].doc_id for result in results] == ["doc-b"]
    assert retriever.search("xylophone", doc_ids=["doc-a"]) == []
    assert retriever.search("unmatched-term") == []


def test_hybrid_rrf_and_cross_encoder_order_results_by_relevance() -> None:
    chunks = [
        TokenChunker().chunk_pages(
            doc_id=f"doc-{index}",
            filename=f"{index}.pdf",
            pages=[
                PageContent(
                    page_number=index + 1,
                    text=text,
                    char_count=len(text),
                    word_count=len(text.split()),
                )
            ],
        )[0]
        for index, text in enumerate(
            ["Neural architecture design.", "Xylophone source specification."]
        )
    ]
    bm25 = BM25Retriever()
    bm25.rebuild(chunks)

    class FakeEmbedder:
        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0]

    class FakeVectorStore:
        def query(
            self,
            embedding: list[float],
            *,
            top_k: int,
            doc_ids: list[str] | None,
        ) -> list[dict[str, object]]:
            return [
                {"chunk": chunks[0], "score": 0.95},
                {"chunk": chunks[1], "score": 0.4},
            ][:top_k]

    retriever = HybridRetriever(
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        vector_store=FakeVectorStore(),  # type: ignore[arg-type]
        bm25_retriever=bm25,
    )
    fused = retriever.retrieve("xylophone", top_n=2)

    assert {item.chunk.doc_id for item in fused} == {"doc-0", "doc-1"}
    assert fused[0].bm25_rank == 1
    assert fused[0].rrf_score is not None
    assert fused[1].dense_rank == 1
    diagnosed, counts = retriever.retrieve_with_diagnostics("xylophone", top_n=2)
    assert diagnosed == fused
    assert counts == {
        "dense_result_count": 2,
        "bm25_result_count": 1,
        "hybrid_result_count": 2,
    }

    class FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
            assert len(pairs) == 2
            return [0.9 if "Xylophone" in text else 0.1 for _, text in pairs]

    reranked = CrossEncoderReranker(model=FakeCrossEncoder()).rerank(
        "xylophone",
        fused,
        top_k=1,
    )
    assert reranked[0].chunk.doc_id == "doc-1"
    assert reranked[0].rerank_score == 0.9
    assert reranked[0].used_in_context


def _retrieved_chunk(*, score: float = 1.0) -> RetrievedChunk:
    chunk = TokenChunker().chunk_pages(
        doc_id="source-doc",
        filename="specification.pdf",
        pages=[
            PageContent(
                page_number=7,
                text="The system stores source citations with page numbers.",
                char_count=53,
                word_count=9,
            )
        ],
    )[0]
    return RetrievedChunk(chunk=chunk, rerank_score=score)


def test_grounded_generation_includes_only_retrieved_page_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, *, json: dict[str, object], timeout: int) -> object:
        assert url.endswith("/api/chat")
        assert json["model"] == "llama3.2:3b"
        assert json["format"] == "json"
        prompt = json["messages"][1]["content"]  # type: ignore[index]
        assert "specification.pdf" in prompt
        assert '"pages": [7]' in prompt
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": (
                        '{"answer":"The system records citations [S1].",'
                        '"followup_questions":["Which page contains the citation details?"]}'
                    )
                }
            },
            request=httpx.Request("POST", url),
        )

    import httpx

    monkeypatch.setattr("backend.generation.llm_generator.httpx.post", fake_post)
    result = LLMGenerator().generate_grounded_answer(
        "How are citations recorded?",
        [_retrieved_chunk()],
    )

    assert result.evidence_found
    assert result.answer == "The system records citations [S1]."
    assert result.followup_questions == ["Which page contains the citation details?"]
    assert len(result.citations) == 1
    assert result.citations[0].filename == "specification.pdf"
    assert result.citations[0].page_start == 7


def test_rag_question_to_ollama_answer_workflow_uses_retrieved_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved = _retrieved_chunk()

    class FakeRetriever:
        bm25_retriever = None

        def retrieve(self, query: str, **kwargs: object) -> list[RetrievedChunk]:
            assert query == "How does the system cite sources?"
            return [retrieved]

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            return [candidate.model_copy(update={"rerank_score": 2.4}) for candidate in candidates]

    def fake_post(url: str, *, json: dict[str, object], timeout: int) -> object:
        messages = json["messages"]
        user_prompt = messages[1]["content"]  # type: ignore[index]
        assert "The system stores source citations with page numbers." in user_prompt
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": (
                        '{"answer":"Citations retain page numbers [S1].",'
                        '"followup_questions":["Which source page is cited?"]}'
                    )
                }
            },
            request=httpx.Request("POST", url),
        )

    import httpx

    monkeypatch.setattr("backend.generation.llm_generator.httpx.post", fake_post)
    result = RAGPipeline(
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        generator=LLMGenerator(),
    ).answer("How does the system cite sources?")

    assert result.evidence_found
    assert result.answer == "Citations retain page numbers [S1]."
    assert result.citations[0].filename == "specification.pdf"
    assert result.citations[0].page_start == 7
    assert result.followup_questions == ["Which source page is cited?"]


def test_generation_refuses_unsupported_questions_without_calling_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*args: object, **kwargs: object) -> object:
        raise AssertionError("Ollama must not be called without retrieved evidence.")

    monkeypatch.setattr("backend.generation.llm_generator.httpx.post", unexpected_call)
    result = LLMGenerator().generate_grounded_answer("Unsupported question", [])

    assert result.answer == INSUFFICIENT_EVIDENCE
    assert not result.evidence_found
    assert result.citations == []


def test_rag_pipeline_filters_weak_evidence_before_generation() -> None:
    class FakeRetriever:
        bm25_retriever = None

        def retrieve(self, query: str, **kwargs: object) -> list[RetrievedChunk]:
            return [_retrieved_chunk()]

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            return [candidate.model_copy(update={"rerank_score": -3.0}) for candidate in candidates]

    class FakeGenerator:
        def generate_grounded_answer(
            self,
            query: str,
            evidence: list[RetrievedChunk],
        ) -> GenerationResult:
            assert evidence == []
            return GenerationResult(answer=INSUFFICIENT_EVIDENCE, evidence_found=False)

    result = RAGPipeline(
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        generator=FakeGenerator(),  # type: ignore[arg-type]
        min_rerank_score=-2.5,
    ).answer("Question")

    assert not result.evidence_found
    assert result.answer == INSUFFICIENT_EVIDENCE


def test_rag_pipeline_exposes_retrieval_and_evidence_gate_diagnostics() -> None:
    retrieved = _retrieved_chunk()

    class FakeRetriever:
        bm25_retriever = None

        def retrieve_with_diagnostics(
            self,
            query: str,
            **kwargs: object,
        ) -> tuple[list[RetrievedChunk], dict[str, int]]:
            return [retrieved], {
                "dense_result_count": 1,
                "bm25_result_count": 2,
                "hybrid_result_count": 1,
            }

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            return [candidate.model_copy(update={"rerank_score": -3.0}) for candidate in candidates]

    class FakeGenerator:
        def generate_grounded_answer(
            self,
            query: str,
            evidence: list[RetrievedChunk],
        ) -> GenerationResult:
            assert evidence == []
            return GenerationResult(answer=INSUFFICIENT_EVIDENCE, evidence_found=False)

    result = RAGPipeline(
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        generator=FakeGenerator(),  # type: ignore[arg-type]
        min_rerank_score=-2.5,
    ).answer("Question", doc_ids=["source-doc"], include_retrieval_debug=True)

    assert not result.evidence_found
    assert result.retrieval_debug == {
        "query": "Question",
        "selected_document_ids": ["source-doc"],
        "dense_result_count": 1,
        "bm25_result_count": 2,
        "hybrid_result_count": 1,
        "reranked_result_count": 1,
        "evidence_threshold": -2.5,
        "evidence_validation_passed_count": 0,
        "evidence_validation_result": False,
        "generation_evidence_found": False,
        "results": [
            {
                "chunk_id": retrieved.chunk.chunk_id,
                "doc_id": "source-doc",
                "filename": "specification.pdf",
                "page_start": 7,
                "page_end": 7,
                "page_numbers": [7],
                "dense_score": None,
                "dense_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
                "rrf_score": None,
                "rerank_score": -3.0,
                "passes_evidence_validation": False,
                "text": "The system stores source citations with page numbers.",
            }
        ],
    }
