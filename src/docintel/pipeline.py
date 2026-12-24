"""End-to-end document intelligence pipeline orchestration."""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from docintel.config import Settings
from docintel.extractor import DocumentExtractor
from docintel.ingestion import (
    IMAGE_EXTENSIONS,
    TEXT_EXTENSIONS,
    IngestedDocument,
    ingest_bytes,
    ingest_file,
    ingest_text,
)
from docintel.review_store import ReviewStore
from docintel.schemas import (
    BatchExtractResponse,
    DocTypeRequest,
    ExtractionResult,
    ReviewSubmission,
    get_document_number,
    schema_for_doc_type,
    utc_now_iso,
)
from docintel.validator import validate_extraction

SUPPORTED_BATCH_EXTENSIONS = {".pdf"} | IMAGE_EXTENSIONS | TEXT_EXTENSIONS


def summarize_batch(results: list[ExtractionResult]) -> BatchExtractResponse:
    """Build a BatchExtractResponse with reconciliation & duplicate summary telemetry."""
    approved = sum(1 for r in results if r.status == "APPROVED")
    needs_review = sum(1 for r in results if r.status == "NEEDS_REVIEW")
    discrepancy_counts: Counter[str] = Counter()
    duplicate_ids: list[str] = []
    seen_dup: set[str] = set()

    for res in results:
        for flag in res.discrepancy_flags:
            discrepancy_counts[flag.code] += 1
            if flag.code == "DUPLICATE_INVOICE_ID" and flag.actual is not None:
                dup_id = str(flag.actual)
                if dup_id not in seen_dup:
                    seen_dup.add(dup_id)
                    duplicate_ids.append(dup_id)

    return BatchExtractResponse(
        total=len(results),
        approved=approved,
        needs_review=needs_review,
        duplicate_ids=duplicate_ids,
        discrepancy_summary=dict(sorted(discrepancy_counts.items())),
        results=results,
    )


class DocumentIntelligencePipeline:
    """Coordinates ingestion, hybrid extraction, validation/reconciliation, and HITL persistence."""

    def __init__(self, settings: Settings, store: ReviewStore | None = None) -> None:
        self.settings = settings
        self.extractor = DocumentExtractor(settings)
        self.store = store or ReviewStore(settings.db_path)

    def _run_on_ingested(
        self,
        doc: IngestedDocument,
        doc_type: DocTypeRequest = "auto",
        provider_override: str | None = None,
        persist: bool = True,
        started_at: float | None = None,
        seen_document_ids: set[str] | None = None,
    ) -> ExtractionResult:
        t0 = started_at if started_at is not None else time.perf_counter()
        raw = self.extractor.extract(doc, doc_type=doc_type, provider_override=provider_override)

        effective_seen: set[str] | None = None
        if self.settings.detect_duplicates:
            effective_seen = set(seen_document_ids) if seen_document_ids is not None else set()
            if persist:
                effective_seen |= self.store.get_existing_document_ids()

        validation = validate_extraction(
            doc_type=raw.doc_type,
            data=raw.data,
            field_sources=raw.field_sources,
            review_confidence_threshold=self.settings.review_confidence_threshold,
            tolerance=self.settings.reconciliation_tolerance,
            seen_document_ids=effective_seen,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        result = ExtractionResult(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            filename=doc.filename,
            doc_type=raw.doc_type,
            status=validation.status,
            provider=raw.provider,
            overall_confidence=validation.overall_confidence,
            reconciliation_passed=validation.reconciliation_passed,
            reconciliation_notes=validation.reconciliation_notes,
            discrepancy_flags=validation.discrepancy_flags,
            data=raw.data,
            field_confidences=validation.field_confidences,
            latency_ms=latency_ms,
            created_at=utc_now_iso(),
        )
        if persist:
            self.store.save_job(result)
        return result

    def process_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
        doc_type: DocTypeRequest = "auto",
        provider_override: str | None = None,
        persist: bool = True,
    ) -> ExtractionResult:
        """Ingest raw file bytes (PDF, image, or text), extract, validate, and optionally store."""
        t0 = time.perf_counter()
        provider = (provider_override or self.settings.provider).lower()
        render_images = provider in {"ollama", "gemini", "openai"}
        doc = ingest_bytes(content, filename=filename, content_type=content_type, render_images=render_images)
        return self._run_on_ingested(
            doc,
            doc_type=doc_type,
            provider_override=provider_override,
            persist=persist,
            started_at=t0,
        )

    def process_text(
        self,
        text: str,
        filename: str = "document.txt",
        doc_type: DocTypeRequest = "auto",
        provider_override: str | None = None,
        persist: bool = True,
    ) -> ExtractionResult:
        """Ingest plain text, extract, validate, and optionally store."""
        t0 = time.perf_counter()
        doc = ingest_text(text, filename=filename)
        return self._run_on_ingested(
            doc,
            doc_type=doc_type,
            provider_override=provider_override,
            persist=persist,
            started_at=t0,
        )

    def process_file(
        self,
        path: Path,
        doc_type: DocTypeRequest = "auto",
        provider_override: str | None = None,
        persist: bool = True,
        seen_document_ids: set[str] | None = None,
    ) -> ExtractionResult:
        """Ingest a file from disk, extract, validate, and optionally store."""
        t0 = time.perf_counter()
        provider = (provider_override or self.settings.provider).lower()
        render_images = provider in {"ollama", "gemini", "openai"}
        doc = ingest_file(path, render_images=render_images)
        return self._run_on_ingested(
            doc,
            doc_type=doc_type,
            provider_override=provider_override,
            persist=persist,
            started_at=t0,
            seen_document_ids=seen_document_ids,
        )

    def process_directory(
        self,
        directory: Path,
        recursive: bool = False,
        doc_type: DocTypeRequest = "auto",
        provider_override: str | None = None,
        persist: bool = True,
        export_json: Path | None = None,
        export_csv: Path | None = None,
        summary_path: Path | None = None,
    ) -> BatchExtractResponse:
        """Batch-process all supported documents in a directory with duplicate detection and optional export."""
        root = Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"Input directory not found: {root}")

        candidates = sorted(root.rglob("*") if recursive else root.iterdir())
        files = [
            p
            for p in candidates
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_BATCH_EXTENSIONS
            and p.name.lower() != "ground_truth.json"
        ]

        results: list[ExtractionResult] = []
        batch_seen_ids: set[str] = set()

        for file_path in files:
            res = self.process_file(
                file_path,
                doc_type=doc_type,
                provider_override=provider_override,
                persist=persist,
                seen_document_ids=batch_seen_ids,
            )
            results.append(res)
            doc_num = get_document_number(res.data)
            if doc_num:
                batch_seen_ids.add(doc_num.strip().upper())

        batch = summarize_batch(results)

        if export_json is not None:
            export_json.parent.mkdir(parents=True, exist_ok=True)
            json_text, _ = ReviewStore.serialize_results(results, fmt="json")
            export_json.write_text(json_text, encoding="utf-8")

        if export_csv is not None:
            export_csv.parent.mkdir(parents=True, exist_ok=True)
            csv_text, _ = ReviewStore.serialize_results(results, fmt="csv")
            export_csv.write_text(csv_text, encoding="utf-8")

        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_payload = {
                "directory": str(root),
                "total": batch.total,
                "approved": batch.approved,
                "needs_review": batch.needs_review,
                "reconciliation_pass_rate": round(
                    sum(1 for r in results if r.reconciliation_passed) / batch.total, 4
                )
                if batch.total
                else 1.0,
                "duplicate_ids": batch.duplicate_ids,
                "discrepancy_summary": batch.discrepancy_summary,
                "documents": [
                    {
                        "filename": r.filename,
                        "doc_type": r.doc_type,
                        "document_number": get_document_number(r.data),
                        "status": r.status,
                        "overall_confidence": r.overall_confidence,
                        "reconciliation_passed": r.reconciliation_passed,
                        "discrepancy_codes": [f.code for f in r.discrepancy_flags],
                    }
                    for r in results
                ],
            }
            summary_path.write_text(
                json.dumps(summary_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return batch

    def submit_review(self, job_id: str, submission: ReviewSubmission) -> ExtractionResult:
        """Apply human corrections, re-run arithmetic validation, and update HITL job status."""
        existing = self.store.get_job(job_id)
        if existing is None:
            raise KeyError(f"Extraction job '{job_id}' not found.")

        schema_cls = schema_for_doc_type(existing.doc_type)
        # Merge existing fields with submitted patch so partial or full edits both work cleanly
        merged_payload: dict[str, Any] = existing.data.model_dump()
        merged_payload.update(submission.data)
        updated_data = schema_cls.model_validate(merged_payload)

        # Mark human-submitted/verified fields with provenance='human'
        prev_sources = {fc.field_name: fc.source for fc in existing.field_confidences}
        for key in submission.data:
            prev_sources[key] = "human"
        if submission.approve:
            for key in schema_cls.model_fields:
                if getattr(updated_data, key) not in (None, "", []):
                    prev_sources[key] = "human"

        seen_ids = (
            self.store.get_existing_document_ids(exclude_job_id=job_id)
            if self.settings.detect_duplicates
            else None
        )
        validation = validate_extraction(
            doc_type=existing.doc_type,
            data=updated_data,
            field_sources=prev_sources,
            review_confidence_threshold=self.settings.review_confidence_threshold,
            tolerance=self.settings.reconciliation_tolerance,
            seen_document_ids=seen_ids,
        )

        # If reviewer explicitly approves AND reconciliation passes (or overrides with notes), mark REVIEWED
        if submission.approve and (validation.reconciliation_passed or submission.reviewer_notes):
            new_status = "REVIEWED"
        else:
            new_status = "NEEDS_REVIEW"

        updated_result = existing.model_copy(
            update={
                "status": new_status,
                "overall_confidence": validation.overall_confidence,
                "reconciliation_passed": validation.reconciliation_passed,
                "reconciliation_notes": validation.reconciliation_notes,
                "discrepancy_flags": validation.discrepancy_flags,
                "data": updated_data,
                "field_confidences": validation.field_confidences,
                "updated_at": utc_now_iso(),
                "reviewer_notes": submission.reviewer_notes,
            }
        )
        return self.store.update_job(updated_result)
