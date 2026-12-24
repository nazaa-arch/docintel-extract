"""SQLite persistence layer for the HITL review queue and batch JSON/CSV export."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from docintel.schemas import (
    AdReportData,
    DiscrepancyFlag,
    DocType,
    ExtractionResult,
    FieldConfidence,
    InvoiceData,
    PurchaseOrderData,
    ReceiptData,
    get_document_number,
    schema_for_doc_type,
)

ExportFormat = Literal["json", "csv"]
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (OWASP CSV/DDE injection) on text cells."""
    if isinstance(value, str):
        stripped = value.lstrip(" ")
        if stripped and stripped[0] in _CSV_FORMULA_PREFIXES:
            return f"'{value}"
    return value


class ReviewStore:
    """Thread-safe SQLite store for extraction jobs and Human-in-the-Loop review workflows."""

    def __init__(self, db_path: Path, auto_init: bool = True) -> None:
        self.db_path = Path(db_path)
        self._initialized = False
        if auto_init:
            self.init_schema()

    def init_schema(self) -> None:
        """Create parent directories, enable WAL mode, and initialize SQLite schema once."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect(ensure_init=False) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS extraction_jobs (
                    job_id TEXT PRIMARY KEY,
                    filename TEXT,
                    doc_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    overall_confidence REAL NOT NULL,
                    reconciliation_passed INTEGER NOT NULL,
                    reconciliation_notes_json TEXT NOT NULL,
                    discrepancy_flags_json TEXT NOT NULL DEFAULT '[]',
                    document_number TEXT,
                    data_json TEXT NOT NULL,
                    field_confidences_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    reviewer_notes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                )
                """
            )
            # Safe schema migration for pre-v1.1 databases
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(extraction_jobs)").fetchall()
            }
            if "discrepancy_flags_json" not in existing_cols:
                conn.execute(
                    "ALTER TABLE extraction_jobs ADD COLUMN discrepancy_flags_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "document_number" not in existing_cols:
                conn.execute("ALTER TABLE extraction_jobs ADD COLUMN document_number TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON extraction_jobs(status, created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_document_number ON extraction_jobs(document_number)"
            )
        self._initialized = True

    @contextmanager
    def _connect(self, ensure_init: bool = True) -> Iterator[sqlite3.Connection]:
        if ensure_init and not self._initialized:
            self.init_schema()
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=15000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _row_to_result(self, row: sqlite3.Row) -> ExtractionResult:
        doc_type: DocType = row["doc_type"]
        schema_cls = schema_for_doc_type(doc_type)
        data = schema_cls.model_validate_json(row["data_json"])
        field_confidences = [
            FieldConfidence.model_validate(item) for item in json.loads(row["field_confidences_json"])
        ]
        reconciliation_notes = json.loads(row["reconciliation_notes_json"])
        raw_flags = row["discrepancy_flags_json"] if "discrepancy_flags_json" in set(row.keys()) else "[]"
        discrepancy_flags = [
            DiscrepancyFlag.model_validate(item) for item in json.loads(raw_flags or "[]")
        ]
        return ExtractionResult(
            job_id=row["job_id"],
            filename=row["filename"],
            doc_type=doc_type,
            status=row["status"],
            provider=row["provider"],
            overall_confidence=float(row["overall_confidence"]),
            reconciliation_passed=bool(row["reconciliation_passed"]),
            reconciliation_notes=reconciliation_notes,
            discrepancy_flags=discrepancy_flags,
            data=data,
            field_confidences=field_confidences,
            latency_ms=float(row["latency_ms"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            reviewer_notes=row["reviewer_notes"],
        )

    def save_job(self, result: ExtractionResult) -> ExtractionResult:
        """Insert or replace an extraction job in SQLite."""
        doc_num = get_document_number(result.data)
        normalized_doc_num = doc_num.strip().upper() if doc_num else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO extraction_jobs (
                    job_id, filename, doc_type, status, provider,
                    overall_confidence, reconciliation_passed, reconciliation_notes_json,
                    discrepancy_flags_json, document_number,
                    data_json, field_confidences_json, latency_ms,
                    reviewer_notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.job_id,
                    result.filename,
                    result.doc_type,
                    result.status,
                    result.provider,
                    result.overall_confidence,
                    1 if result.reconciliation_passed else 0,
                    json.dumps(result.reconciliation_notes, ensure_ascii=False),
                    json.dumps([f.model_dump() for f in result.discrepancy_flags], ensure_ascii=False),
                    normalized_doc_num,
                    result.data.model_dump_json(),
                    json.dumps([fc.model_dump() for fc in result.field_confidences], ensure_ascii=False),
                    result.latency_ms,
                    result.reviewer_notes,
                    result.created_at,
                    result.updated_at,
                ),
            )
        return result

    def get_existing_document_ids(self, exclude_job_id: str | None = None) -> set[str]:
        """Return all normalized non-empty document IDs currently persisted in SQLite."""
        with self._connect() as conn:
            if exclude_job_id:
                rows = conn.execute(
                    "SELECT document_number FROM extraction_jobs WHERE document_number IS NOT NULL AND job_id != ?",
                    (exclude_job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT document_number FROM extraction_jobs WHERE document_number IS NOT NULL"
                ).fetchall()
        return {str(r["document_number"]).strip().upper() for r in rows if r["document_number"]}

    def update_job(self, result: ExtractionResult) -> ExtractionResult:
        """Persist an updated extraction job after HITL review."""
        return self.save_job(result)

    def get_job(self, job_id: str) -> ExtractionResult | None:
        """Retrieve a single job by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM extraction_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_result(row) if row else None

    def list_jobs(
        self,
        status: str | None = None,
        doc_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ExtractionResult]:
        """List extraction jobs optionally filtered by status and/or doc_type."""
        clauses: list[str] = []
        params: list[object] = []

        if status:
            clauses.append("status = ?")
            params.append(status.upper())
        if doc_type:
            clauses.append("doc_type = ?")
            params.append(doc_type.lower())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM extraction_jobs {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_result(row) for row in rows]

    def delete_job(self, job_id: str) -> bool:
        """Delete a job by ID."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM extraction_jobs WHERE job_id = ?", (job_id,))
        return cur.rowcount > 0

    def get_status_counts(self) -> dict[str, int]:
        """Return queue counts grouped by job status."""
        counts = {"APPROVED": 0, "NEEDS_REVIEW": 0, "REVIEWED": 0, "TOTAL": 0}
        with self._connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM extraction_jobs GROUP BY status").fetchall()
        for row in rows:
            status = row["status"]
            cnt = int(row["cnt"])
            counts[status] = cnt
            counts["TOTAL"] += cnt
        return counts

    @staticmethod
    def serialize_results(
        results: list[ExtractionResult],
        fmt: ExportFormat = "json",
    ) -> tuple[str, str]:
        """Serialize a list of ExtractionResults to JSON or ERP-ready flattened CSV."""
        if fmt == "json":
            payload = [res.model_dump() for res in results]
            return json.dumps(payload, indent=2, ensure_ascii=False), "application/json"

        fieldnames = [
            "job_id",
            "filename",
            "doc_type",
            "status",
            "overall_confidence",
            "reconciliation_passed",
            "discrepancy_codes",
            "document_number",
            "document_date",
            "due_date",
            "counterparty_vendor",
            "vendor_npwp",
            "buyer_name",
            "delivery_address",
            "payment_method",
            "currency",
            "line_item_count",
            "line_items_summary",
            "subtotal",
            "discount",
            "tax_rate",
            "tax_amount",
            "withholding_tax_amount",
            "total_amount",
            "reviewer_notes",
            "created_at",
            "updated_at",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()

        for res in results:
            d = res.data
            doc_number = ""
            doc_date = ""
            due_date = ""
            vendor = ""
            npwp = ""
            buyer = ""
            address = ""
            payment = ""
            subtotal: float | str = ""
            discount: float | str = ""
            tax_rate: float | str = ""
            tax: float | str = ""
            pph: float | str = ""
            total: float | str = ""

            if isinstance(d, InvoiceData):
                doc_number = d.invoice_number or ""
                doc_date = d.issue_date or ""
                due_date = d.due_date or ""
                vendor = d.vendor_name or ""
                npwp = d.vendor_npwp or ""
                buyer = d.buyer_name or ""
                subtotal = d.subtotal if d.subtotal is not None else ""
                discount = d.discount if d.discount is not None else ""
                tax_rate = d.tax_rate if d.tax_rate is not None else ""
                tax = d.tax_amount if d.tax_amount is not None else ""
                pph = d.withholding_tax_amount if d.withholding_tax_amount is not None else ""
                total = d.total_amount if d.total_amount is not None else ""
            elif isinstance(d, AdReportData):
                doc_number = d.report_number or ""
                doc_date = d.issue_date or ""
                due_date = d.due_date or ""
                vendor = d.vendor_name or ""
                npwp = d.vendor_npwp or ""
                buyer = d.client_name or ""
                subtotal = d.subtotal if d.subtotal is not None else ""
                discount = d.discount if d.discount is not None else ""
                tax_rate = d.tax_rate if d.tax_rate is not None else ""
                tax = d.tax_amount if d.tax_amount is not None else ""
                pph = d.withholding_tax_amount if d.withholding_tax_amount is not None else ""
                total = d.total_amount if d.total_amount is not None else ""
            elif isinstance(d, PurchaseOrderData):
                doc_number = d.po_number or ""
                doc_date = d.order_date or ""
                vendor = d.supplier_name or ""
                buyer = d.buyer_name or ""
                address = d.delivery_address or ""
                total = d.total_amount if d.total_amount is not None else ""
            elif isinstance(d, ReceiptData):
                doc_number = d.receipt_number or ""
                doc_date = d.transaction_date or ""
                vendor = d.merchant_name or ""
                payment = d.payment_method or ""
                tax = d.tax_amount if d.tax_amount is not None else ""
                total = d.total_amount if d.total_amount is not None else ""

            items_summary = "; ".join(
                f"{item.description} ({item.quantity:g}x{item.unit_price:g}={item.line_total:g})"
                for item in d.line_items
            )
            discrepancy_codes = "; ".join(f.code for f in res.discrepancy_flags)
            row_dict = {
                "job_id": res.job_id,
                "filename": res.filename or "",
                "doc_type": res.doc_type,
                "status": res.status,
                "overall_confidence": res.overall_confidence,
                "reconciliation_passed": res.reconciliation_passed,
                "discrepancy_codes": discrepancy_codes,
                "document_number": doc_number,
                "document_date": doc_date,
                "due_date": due_date,
                "counterparty_vendor": vendor,
                "vendor_npwp": npwp,
                "buyer_name": buyer,
                "delivery_address": address,
                "payment_method": payment,
                "currency": d.currency,
                "line_item_count": len(d.line_items),
                "line_items_summary": items_summary,
                "subtotal": subtotal,
                "discount": discount,
                "tax_rate": tax_rate,
                "tax_amount": tax,
                "withholding_tax_amount": pph,
                "total_amount": total,
                "reviewer_notes": res.reviewer_notes or "",
                "created_at": res.created_at,
                "updated_at": res.updated_at or "",
            }
            writer.writerow({k: _sanitize_csv_cell(v) for k, v in row_dict.items()})

        return buf.getvalue(), "text/csv; charset=utf-8"

    def export_records(
        self,
        fmt: ExportFormat = "json",
        statuses: list[str] | None = None,
    ) -> tuple[str, str]:
        """Export approved/reviewed (or specified) extraction jobs as JSON or flattened CSV."""
        allowed = [s.upper() for s in (["APPROVED", "REVIEWED"] if statuses is None else statuses)]
        if not allowed:
            results: list[ExtractionResult] = []
        else:
            placeholders = ", ".join("?" for _ in allowed)
            sql = f"SELECT * FROM extraction_jobs WHERE status IN ({placeholders}) ORDER BY created_at DESC"
            with self._connect() as conn:
                rows = conn.execute(sql, allowed).fetchall()
            results = [self._row_to_result(row) for row in rows]

        return self.serialize_results(results, fmt=fmt)
