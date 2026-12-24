"""Command-line interface for DocIntel Extract (single-file, batch directory, and API server)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docintel import __version__
from docintel.config import Settings
from docintel.pipeline import DocumentIntelligencePipeline
from docintel.schemas import DocTypeRequest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docintel",
        description="DocIntel Extract — Multimodal Document Intelligence & Financial Reconciliation CLI",
    )
    parser.add_argument("--version", action="version", version=f"docintel-extract {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Single-file extraction
    extract_p = subparsers.add_parser("extract", help="Extract & reconcile a single document file.")
    extract_p.add_argument("path", type=Path, help="Path to PDF, image, TXT, MD, or CSV document.")
    extract_p.add_argument(
        "--doc-type",
        choices=["auto", "invoice", "purchase_order", "receipt", "ad_report"],
        default="auto",
        help="Document schema type (default: auto).",
    )
    extract_p.add_argument(
        "--provider",
        choices=["local", "ollama", "gemini", "openai"],
        default=None,
        help="Extraction provider override (default: from DOCINTEL_PROVIDER).",
    )
    extract_p.add_argument("--db", type=Path, default=None, help="SQLite review queue DB path.")
    extract_p.add_argument("--no-persist", action="store_true", help="Do not persist job to SQLite.")
    extract_p.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Write JSON result to file instead of stdout.",
    )

    # 2. Batch directory processor
    batch_p = subparsers.add_parser(
        "batch",
        help="Batch-process a directory of documents with duplicate ID detection and JSON/CSV export.",
    )
    batch_p.add_argument("directory", type=Path, help="Directory containing documents to extract.")
    batch_p.add_argument("--recursive", "-r", action="store_true", help="Scan subdirectories recursively.")
    batch_p.add_argument(
        "--doc-type",
        choices=["auto", "invoice", "purchase_order", "receipt", "ad_report"],
        default="auto",
        help="Document schema type (default: auto).",
    )
    batch_p.add_argument(
        "--provider",
        choices=["local", "ollama", "gemini", "openai"],
        default=None,
        help="Extraction provider override.",
    )
    batch_p.add_argument("--db", type=Path, default=None, help="SQLite review queue DB path.")
    batch_p.add_argument("--no-persist", action="store_true", help="Do not persist jobs to SQLite.")
    batch_p.add_argument("--export-json", type=Path, default=None, help="Export batch results as JSON.")
    batch_p.add_argument("--export-csv", type=Path, default=None, help="Export batch results as flattened CSV.")
    batch_p.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Write reconciliation & discrepancy summary JSON.",
    )

    # 3. Serve FastAPI app
    serve_p = subparsers.add_parser("serve", help="Start the FastAPI extraction API & HITL Studio UI.")
    serve_p.add_argument("--host", default=None, help="Bind host (default: DOCINTEL_HOST or 0.0.0.0).")
    serve_p.add_argument("--port", type=int, default=None, help="Bind port (default: DOCINTEL_PORT or 8000).")
    serve_p.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "serve":
        import uvicorn

        host = args.host or settings.host
        port = args.port or settings.port
        uvicorn.run("docintel.api:app", host=host, port=port, reload=args.reload)
        return 0

    if getattr(args, "db", None) is not None:
        settings = settings.model_copy(update={"db_path": args.db})

    pipeline = DocumentIntelligencePipeline(settings)

    if args.command == "extract":
        doc_type: DocTypeRequest = args.doc_type
        result = pipeline.process_file(
            args.path,
            doc_type=doc_type,
            provider_override=args.provider,
            persist=not args.no_persist,
        )
        rendered = json.dumps(result.model_dump(), indent=2, ensure_ascii=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered)
        return 0

    if args.command == "batch":
        doc_type = args.doc_type
        batch = pipeline.process_directory(
            args.directory,
            recursive=args.recursive,
            doc_type=doc_type,
            provider_override=args.provider,
            persist=not args.no_persist,
            export_json=args.export_json,
            export_csv=args.export_csv,
            summary_path=args.summary,
        )
        summary_out = {
            "total": batch.total,
            "approved": batch.approved,
            "needs_review": batch.needs_review,
            "duplicate_ids": batch.duplicate_ids,
            "discrepancy_summary": batch.discrepancy_summary,
        }
        print(json.dumps(summary_out, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
