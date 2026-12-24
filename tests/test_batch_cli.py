"""Unit & integration tests for batch directory processing and the `docintel` CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from docintel.cli import main as cli_main
from docintel.pipeline import DocumentIntelligencePipeline

VALID_INVOICE_MD = (
    "TAX INVOICE\n"
    "Invoice No: INV-2026-B001\n"
    "Issue Date: 2026-06-01\n"
    "Due Date: 2026-06-30\n"
    "Vendor: PT Nusantara Cloud\n"
    "NPWP: 01.234.567.8-012.000\n"
    "Bill To: PT Klien Jaya\n"
    "| Description | Qty | Unit Price | Line Total |\n"
    "| Cloud Cluster | 2 | Rp 1.250.000,50 | Rp 2.500.001,00 |\n"
    "Subtotal: Rp 2.500.001,00\n"
    "PPN 12%: Rp 300.000,12\n"
    "Grand Total: Rp 2.800.001,12\n"
)

TAX_MISMATCH_INVOICE_MD = (
    "TAX INVOICE\n"
    "Invoice No: INV-2026-B002\n"
    "Issue Date: 2026-06-01\n"
    "Due Date: 2026-06-30\n"
    "Vendor: PT Nusantara Cloud\n"
    "NPWP: 01.234.567.8-012.000\n"
    "Bill To: PT Klien Jaya\n"
    "| Description | Qty | Unit Price | Line Total |\n"
    "| Cloud Cluster | 1 | Rp 10.000.000 | Rp 10.000.000 |\n"
    "Subtotal: Rp 10.000.000\n"
    "PPN 12%: Rp 1.100.000\n"
    "Grand Total: Rp 11.100.000\n"
)


def test_process_directory_exports_json_csv_summary_and_flags_duplicates(
    tmp_path: Path, pipeline: DocumentIntelligencePipeline
) -> None:
    in_dir = tmp_path / "docs"
    in_dir.mkdir()
    (in_dir / "01_valid.md").write_text(VALID_INVOICE_MD, encoding="utf-8")
    (in_dir / "02_duplicate.md").write_text(VALID_INVOICE_MD, encoding="utf-8")
    (in_dir / "03_tax_err.md").write_text(TAX_MISMATCH_INVOICE_MD, encoding="utf-8")

    out_json = tmp_path / "out" / "batch.json"
    out_csv = tmp_path / "out" / "batch.csv"
    out_summary = tmp_path / "out" / "summary.json"

    batch = pipeline.process_directory(
        in_dir,
        export_json=out_json,
        export_csv=out_csv,
        summary_path=out_summary,
    )

    assert batch.total == 3
    assert batch.approved == 1
    assert batch.needs_review == 2
    assert batch.duplicate_ids == ["INV-2026-B001"]
    assert batch.discrepancy_summary["DUPLICATE_INVOICE_ID"] == 1
    assert batch.discrepancy_summary["TAX_MISMATCH"] == 1

    # Verify exported artifacts
    exported_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(exported_json) == 3

    with out_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert any("DUPLICATE_INVOICE_ID" in r["discrepancy_codes"] for r in rows)
    assert any("TAX_MISMATCH" in r["discrepancy_codes"] for r in rows)

    summary = json.loads(out_summary.read_text(encoding="utf-8"))
    assert summary["total"] == 3
    assert summary["duplicate_ids"] == ["INV-2026-B001"]


def test_cli_extract_and_batch_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc_dir = tmp_path / "inputs"
    doc_dir.mkdir()
    sample_file = doc_dir / "invoice.md"
    sample_file.write_text(VALID_INVOICE_MD, encoding="utf-8")

    db_path = tmp_path / "cli.db"
    single_out = tmp_path / "single.json"

    rc = cli_main(
        ["extract", str(sample_file), "--db", str(db_path), "--output", str(single_out)]
    )
    assert rc == 0
    single_data = json.loads(single_out.read_text(encoding="utf-8"))
    assert single_data["status"] == "APPROVED"
    assert single_data["data"]["invoice_number"] == "INV-2026-B001"
    assert single_data["data"]["tax_rate"] == 0.12

    # Run batch CLI (using --no-persist so previous extract DB entry doesn't trigger duplicate)
    batch_csv = tmp_path / "batch.csv"
    rc_batch = cli_main(
        [
            "batch",
            str(doc_dir),
            "--no-persist",
            "--export-csv",
            str(batch_csv),
        ]
    )
    assert rc_batch == 0
    stdout_summary = json.loads(capsys.readouterr().out)
    assert stdout_summary["total"] == 1
    assert stdout_summary["approved"] == 1
    assert batch_csv.is_file()
