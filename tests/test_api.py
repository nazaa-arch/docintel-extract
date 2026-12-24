"""API integration tests using FastAPI TestClient."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from fastapi.testclient import TestClient

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_ui_and_health_endpoints(client: TestClient) -> None:
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "DocIntel Extract" in ui_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["provider"] == "local"
    assert body["review_confidence_threshold"] == 0.80


def test_multipart_pdf_upload_and_hitl_review_flow(client: TestClient) -> None:
    pdf_bytes = (SAMPLES_DIR / "invoice_id_mismatch_01.pdf").read_bytes()
    resp = client.post(
        "/v1/extract",
        files={"file": ("invoice_id_mismatch_01.pdf", pdf_bytes, "application/pdf")},
        data={"doc_type": "auto"},
    )
    assert resp.status_code == 200
    extracted = resp.json()
    assert extracted["doc_type"] == "invoice"
    assert extracted["status"] == "NEEDS_REVIEW"
    assert extracted["reconciliation_passed"] is False
    job_id = extracted["job_id"]

    # Inspect job via GET /v1/jobs/{job_id}
    get_resp = client.get(f"/v1/jobs/{job_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["job_id"] == job_id

    # Human corrects the mismatched total_amount and approves
    rev_resp = client.post(
        f"/v1/jobs/{job_id}/review",
        json={
            "data": {"total_amount": 13875000.0},
            "reviewer_notes": "Verified true sum against PDF line items",
            "approve": True,
        },
    )
    assert rev_resp.status_code == 200
    reviewed = rev_resp.json()
    assert reviewed["status"] == "REVIEWED"
    assert reviewed["reconciliation_passed"] is True
    assert reviewed["overall_confidence"] >= 0.90


def test_json_text_extract_and_batch_and_export(client: TestClient) -> None:
    text_payload = {
        "filename": "quick_po.txt",
        "doc_type": "auto",
        "text": (
            "PURCHASE ORDER\n"
            "PO Number: PO-2026-777\n"
            "Order Date: 2026-05-10\n"
            "Supplier: PT Sumber Jaya\n"
            "Buyer: PT Inovasi AI\n"
            "Delivery Address: Jl. Gatot Subroto No. 12, Jakarta\n"
            "| Description | Qty | Unit Price | Amount |\n"
            "| Server Rack | 2 | Rp 5.000.000 | Rp 10.000.000 |\n"
            "Total Order: Rp 10.000.000\n"
        ),
    }
    resp = client.post("/v1/extract", json=text_payload)
    assert resp.status_code == 200
    po = resp.json()
    assert po["doc_type"] == "purchase_order"
    assert po["status"] == "APPROVED"
    assert po["reconciliation_passed"] is True

    # Batch multipart upload of 2 real PDFs
    inv_bytes = (SAMPLES_DIR / "invoice_en_01.pdf").read_bytes()
    rcpt_bytes = (SAMPLES_DIR / "receipt_en_mismatch_01.pdf").read_bytes()
    batch_resp = client.post(
        "/v1/extract/batch",
        files=[
            ("files", ("invoice_en_01.pdf", inv_bytes, "application/pdf")),
            ("files", ("receipt_en_mismatch_01.pdf", rcpt_bytes, "application/pdf")),
        ],
    )
    assert batch_resp.status_code == 200
    batch = batch_resp.json()
    assert batch["total"] == 2
    assert batch["approved"] == 1
    assert batch["needs_review"] == 1

    # Queue listing & filtering
    all_jobs = client.get("/v1/jobs").json()
    assert len(all_jobs) == 3
    flagged = client.get("/v1/jobs?status=NEEDS_REVIEW").json()
    assert len(flagged) == 1

    # Export JSON (only APPROVED/REVIEWED by default -> 2 records)
    exp_json = client.get("/v1/export?format=json")
    assert exp_json.status_code == 200
    assert len(exp_json.json()) == 2

    # Export CSV
    exp_csv = client.get("/v1/export?format=csv")
    assert exp_csv.status_code == 200
    rows = list(csv.DictReader(io.StringIO(exp_csv.text)))
    assert len(rows) == 2


def test_samples_endpoints(client: TestClient) -> None:
    list_resp = client.get("/v1/samples")
    assert list_resp.status_code == 200
    samples = list_resp.json()["samples"]
    assert len(samples) == 15

    ext_resp = client.post("/v1/samples/invoice_id_01.pdf/extract")
    assert ext_resp.status_code == 200
    assert ext_resp.json()["status"] == "APPROVED"

    missing_resp = client.post("/v1/samples/nonexistent.pdf/extract")
    assert missing_resp.status_code == 404

    traversal_resp = client.post("/v1/samples/..%2F..%2Fpyproject.toml/extract")
    assert traversal_resp.status_code == 404


def test_upload_security_corrupt_files_sanitization_and_size_limit(tmp_path: Path) -> None:
    from docintel.api import create_app
    from docintel.config import Settings

    small_settings = Settings(
        provider="local",
        db_path=tmp_path / "sec.db",
        upload_dir=tmp_path / "uploads",
        samples_dir=SAMPLES_DIR,
        max_upload_bytes=128,
    )
    app = create_app(small_settings)
    with TestClient(app) as sec_client:
        # 1. Oversized upload rejected with 413
        big_resp = sec_client.post(
            "/v1/extract",
            files={"file": ("big.txt", b"A" * 512, "text/plain")},
        )
        assert big_resp.status_code == 413

        # 2. Corrupted PDF returns clean 400 (not 500)
        corrupt_pdf = sec_client.post(
            "/v1/extract",
            files={"file": ("broken.pdf", b"not-a-real-pdf", "application/pdf")},
        )
        assert corrupt_pdf.status_code == 400
        assert "Invalid or corrupted PDF" in corrupt_pdf.json()["detail"]

        # 3. Corrupted image returns clean 400 (not 500)
        corrupt_img = sec_client.post(
            "/v1/extract",
            files={"file": ("broken.png", b"not-a-real-png", "image/png")},
        )
        assert corrupt_img.status_code == 400
        assert "Invalid or corrupted image" in corrupt_img.json()["detail"]

        # 4. Path traversal filename is stripped to safe leaf basename
        ok_resp = sec_client.post(
            "/v1/extract",
            json={"filename": "../../evil\\path\\receipt.txt", "text": "RECEIPT\nMerchant: Safe Cafe"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["filename"] == "receipt.txt"


def test_ad_report_and_duplicate_invoice_detection_via_api(client: TestClient) -> None:
    ad_text = (
        "AD BILLING REPORT\n"
        "Report No: ADR-2026-API1\n"
        "Issue Date: 2026-06-01\n"
        "Due Date: 2026-06-15\n"
        "Vendor: PT Media Digital\n"
        "NPWP: 01.234.567.8-012.000\n"
        "Client: PT Brand Lokal\n"
        "| Campaign | Units | Rate | Spend |\n"
        "| Brand Launch | 2 | Rp 2.500.000 | Rp 5.000.000 |\n"
        "Subtotal: Rp 5.000.000\n"
        "PPN 12%: Rp 600.000\n"
        "Grand Total: Rp 5.600.000\n"
    )
    resp = client.post("/v1/extract", json={"filename": "ad.md", "doc_type": "auto", "text": ad_text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["doc_type"] == "ad_report"
    assert body["status"] == "APPROVED"
    assert body["reconciliation_passed"] is True

    # Filter queue by ad_report
    ad_jobs = client.get("/v1/jobs?doc_type=ad_report").json()
    assert len(ad_jobs) == 1

    # Batch extract with duplicate invoice ID
    dup_inv = (
        "COMMERCIAL INVOICE\n"
        "Invoice No: INV-2026-DUP99\n"
        "Issue Date: 2026-06-01\n"
        "Due Date: 2026-06-30\n"
        "Vendor: Acme Corp\n"
        "Bill To: Client Corp\n"
        "| Description | Qty | Unit Price | Line Total |\n"
        "| Support | 1 | $1,000.00 | $1,000.00 |\n"
        "Subtotal: $1,000.00\n"
        "VAT 10%: $100.00\n"
        "Grand Total: $1,100.00\n"
    )
    batch_resp = client.post(
        "/v1/extract/batch",
        json={
            "documents": [
                {"filename": "inv1.txt", "doc_type": "invoice", "text": dup_inv},
                {"filename": "inv2.txt", "doc_type": "invoice", "text": dup_inv},
            ]
        },
    )
    assert batch_resp.status_code == 200
    batch = batch_resp.json()
    assert batch["total"] == 2
    assert batch["approved"] == 1
    assert batch["needs_review"] == 1
    assert batch["duplicate_ids"] == ["INV-2026-DUP99"]
    assert batch["discrepancy_summary"].get("DUPLICATE_INVOICE_ID") == 1
