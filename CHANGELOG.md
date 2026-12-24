# Changelog

All notable changes to `docintel-extract` are documented in this file.

## [1.1.0] - 2026-12-24

### Added
- **Vendor / Ad Billing Report (`ad_report`) Schema & Extractor**: Added `AdReportData` schema, document auto-classification, and deterministic table/label extraction for Markdown, CSV, TSV, PDF, and plain-text ad/vendor billing statements.
- **Strict `Decimal` Arithmetic & Indonesian/Global Tax Reconciliation**:
  - Upgraded `validator.py` to exact `Decimal` arithmetic (`ROUND_HALF_UP`) with configurable `DOCINTEL_RECONCILIATION_TOLERANCE`.
  - Added discount reconciliation (`sum(line_items) - discount == subtotal`), PPN 11%/12% & VAT rate verification (`subtotal * tax_rate == tax_amount`), Indonesian PPh withholding tax verification (`subtotal * withholding_tax_rate == withholding_tax_amount`), and `net_payable` validation.
  - Added structured `DiscrepancyFlag` codes (`ARITHMETIC_MISMATCH`, `TAX_MISMATCH`, `DUPLICATE_INVOICE_ID`, `MISSING_REQUIRED_FIELD`, `DATE_ORDER_MISMATCH`, `INVALID_NPWP`, `NEGATIVE_AMOUNT`) persisted in SQLite and returned in API/batch responses.
- **Duplicate Document ID Detection**: Cross-batch and SQLite-backed duplicate ID detection (`DOCINTEL_DETECT_DUPLICATES=true`) with `duplicate_ids` and `discrepancy_summary` telemetry on `BatchExtractResponse`.
- **Batch Directory Processor & `docintel` CLI**: Added `DocumentIntelligencePipeline.process_directory()`, `docintel` CLI (`extract`, `batch`, `serve`), and `python -m docintel` entry point with JSON/CSV export and reconciliation summary generation.
- **Graceful Optional PDF Backends & CSV Ingestion**: Added optional `pypdf` fallback alongside `PyMuPDF` and `pdfplumber`, plus automatic CSV table parsing in `ingest_text()`.
- **Custom OpenAI-Compatible Endpoint Model Support**: Preserves custom `DOCINTEL_MODEL` names when `DOCINTEL_OPENAI_BASE_URL` points to an OpenAI-compatible provider.

## [1.0.0] - 2026-03-15

### Added
- Initial production release of DocIntel Extract with deterministic PyMuPDF + `pdfplumber` layout/table extraction, pluggable Vision-LLM adapters (Ollama, Gemini, OpenAI), FastAPI REST API, Dark-Mode HITL Review Studio UI, SQLite WAL persistence, and 15-PDF benchmark suite.
