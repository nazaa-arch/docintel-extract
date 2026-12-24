"""Per-field confidence scoring, strict Decimal arithmetic & Indonesian tax reconciliation, and HITL triage."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from docintel.schemas import (
    AdReportData,
    DiscrepancyFlag,
    DocType,
    DocumentData,
    FieldConfidence,
    InvoiceData,
    JobStatus,
    LineItem,
    PurchaseOrderData,
    ReceiptData,
    get_document_number,
    get_document_number_field,
)

VALID_CURRENCIES = {"IDR", "USD", "EUR", "SGD", "GBP", "JPY", "MYR", "AUD"}
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NPWP_VALID_PATTERN = re.compile(
    r"^(?:\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}|\d{4}\.\d{4}\.\d{4}\.\d{4}|\d{16})$"
)
TWO_PLACES = Decimal("0.01")

REQUIRED_FIELDS: dict[DocType, set[str]] = {
    "invoice": {
        "invoice_number",
        "issue_date",
        "vendor_name",
        "buyer_name",
        "currency",
        "line_items",
        "subtotal",
        "total_amount",
    },
    "purchase_order": {
        "po_number",
        "order_date",
        "supplier_name",
        "buyer_name",
        "delivery_address",
        "currency",
        "line_items",
        "total_amount",
    },
    "receipt": {
        "merchant_name",
        "transaction_date",
        "receipt_number",
        "payment_method",
        "currency",
        "line_items",
        "total_amount",
    },
    "ad_report": {
        "report_number",
        "issue_date",
        "vendor_name",
        "client_name",
        "currency",
        "line_items",
        "subtotal",
        "total_amount",
    },
}

SOURCE_BONUS: dict[str, float] = {
    "human": 0.08,
    "table": 0.03,
    "layout_table": 0.02,
    "label": 0.02,
    "summary": 0.02,
    "regex": 0.01,
    "header": -0.01,
    "label_next_line": 0.0,
    "llm:ollama": 0.0,
    "llm:gemini": 0.01,
    "llm:openai": 0.01,
}


@dataclass
class ValidationOutcome:
    """Validation & triage summary returned by validate_extraction."""

    status: JobStatus
    overall_confidence: float
    reconciliation_passed: bool
    reconciliation_notes: list[str]
    field_confidences: list[FieldConfidence]
    discrepancy_flags: list[DiscrepancyFlag] = field(default_factory=list)


def _to_decimal(value: float | int | Decimal | str) -> Decimal:
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return Decimal("0")


def _q2(value: Decimal) -> Decimal:
    return value.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def _currency_tolerance(currency: str, override: Decimal | float | None = None) -> Decimal:
    if override is not None:
        return _to_decimal(override)
    return Decimal("1.00") if currency.upper() in {"IDR", "JPY", "KRW"} else Decimal("0.02")


def _is_valid_iso_date(value: str | None) -> bool:
    if not value or not ISO_DATE_PATTERN.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _clamp(score: float) -> float:
    return round(max(0.0, min(1.0, score)), 4)


def _reconcile_invoice_or_ad_report(
    data: InvoiceData | AdReportData,
    items: list[LineItem],
    items_sum: Decimal,
    tol: Decimal,
    notes: list[str],
    failed_fields: set[str],
    flags: list[DiscrepancyFlag],
) -> bool:
    passed = True
    doc_label = "Invoice" if isinstance(data, InvoiceData) else "Ad report"
    discount = _q2(_to_decimal(data.discount)) if data.discount is not None else Decimal("0.00")

    # 1. sum(line_totals) - discount == subtotal
    if data.subtotal is None:
        passed = False
        failed_fields.add("subtotal")
        notes.append(f"FAIL: {doc_label} subtotal is missing.")
        flags.append(
            DiscrepancyFlag(
                code="MISSING_REQUIRED_FIELD",
                field="subtotal",
                message=f"{doc_label} subtotal is missing.",
            )
        )
    elif items:
        subtotal_dec = _q2(_to_decimal(data.subtotal))
        expected_subtotal = _q2(items_sum - discount)
        sub_diff = abs(expected_subtotal - subtotal_dec)
        if sub_diff > tol:
            passed = False
            failed_fields.update({"subtotal", "line_items"})
            if discount > 0:
                failed_fields.add("discount")
            msg = (
                f"Sum of line items ({items_sum:,.2f}) - discount ({discount:,.2f}) = "
                f"{expected_subtotal:,.2f} != subtotal ({subtotal_dec:,.2f}); delta = {sub_diff:,.2f}."
                if discount > 0
                else f"Sum of line items ({items_sum:,.2f}) != subtotal ({subtotal_dec:,.2f}); "
                f"delta = {sub_diff:,.2f}."
            )
            notes.append(f"FAIL: {msg}")
            flags.append(
                DiscrepancyFlag(
                    code="ARITHMETIC_MISMATCH",
                    field="subtotal",
                    message=msg,
                    expected=float(expected_subtotal),
                    actual=float(subtotal_dec),
                )
            )
        else:
            if discount > 0:
                notes.append(
                    f"PASS: Sum of line items ({items_sum:,.2f}) - discount ({discount:,.2f}) "
                    f"matches subtotal ({subtotal_dec:,.2f})."
                )
            else:
                notes.append(
                    f"PASS: Sum of line items ({items_sum:,.2f}) matches subtotal ({subtotal_dec:,.2f})."
                )

    # 2. Tax rate verification: subtotal * tax_rate == tax_amount (PPN 11%/12%, VAT, PB1)
    if data.subtotal is not None and data.tax_rate is not None and data.tax_amount is not None:
        subtotal_dec = _q2(_to_decimal(data.subtotal))
        tax_rate_dec = _to_decimal(data.tax_rate)
        tax_amount_dec = _q2(_to_decimal(data.tax_amount))
        expected_tax = _q2(subtotal_dec * tax_rate_dec)
        tax_diff = abs(expected_tax - tax_amount_dec)
        if tax_diff > tol:
            passed = False
            failed_fields.update({"tax_amount", "tax_rate"})
            rate_pct = tax_rate_dec * Decimal("100")
            msg = (
                f"Tax mismatch: subtotal ({subtotal_dec:,.2f}) * {rate_pct:g}% = "
                f"{expected_tax:,.2f} != tax_amount ({tax_amount_dec:,.2f}); delta = {tax_diff:,.2f}."
            )
            notes.append(f"FAIL: {msg}")
            flags.append(
                DiscrepancyFlag(
                    code="TAX_MISMATCH",
                    field="tax_amount",
                    message=msg,
                    expected=float(expected_tax),
                    actual=float(tax_amount_dec),
                )
            )
        else:
            rate_pct = tax_rate_dec * Decimal("100")
            notes.append(
                f"PASS: subtotal ({subtotal_dec:,.2f}) * {rate_pct:g}% == tax_amount ({tax_amount_dec:,.2f})."
            )

    # 3. Indonesian PPh withholding tax verification: subtotal * withholding_tax_rate == withholding_tax_amount
    if (
        data.subtotal is not None
        and data.withholding_tax_rate is not None
        and data.withholding_tax_amount is not None
    ):
        subtotal_dec = _q2(_to_decimal(data.subtotal))
        pph_rate_dec = _to_decimal(data.withholding_tax_rate)
        pph_amount_dec = _q2(_to_decimal(data.withholding_tax_amount))
        expected_pph = _q2(subtotal_dec * pph_rate_dec)
        pph_diff = abs(expected_pph - pph_amount_dec)
        if pph_diff > tol:
            passed = False
            failed_fields.update({"withholding_tax_amount", "withholding_tax_rate"})
            pph_pct = pph_rate_dec * Decimal("100")
            msg = (
                f"PPh withholding tax mismatch: subtotal ({subtotal_dec:,.2f}) * {pph_pct:g}% = "
                f"{expected_pph:,.2f} != withholding_tax_amount ({pph_amount_dec:,.2f}); delta = {pph_diff:,.2f}."
            )
            notes.append(f"FAIL: {msg}")
            flags.append(
                DiscrepancyFlag(
                    code="TAX_MISMATCH",
                    field="withholding_tax_amount",
                    message=msg,
                    expected=float(expected_pph),
                    actual=float(pph_amount_dec),
                )
            )
        else:
            pph_pct = pph_rate_dec * Decimal("100")
            notes.append(
                f"PASS: PPh withholding subtotal ({subtotal_dec:,.2f}) * {pph_pct:g}% "
                f"== withholding_tax_amount ({pph_amount_dec:,.2f})."
            )

    # 4. Grand total check: subtotal + tax_amount == total_amount (or net of PPh if withholding deducted)
    if data.total_amount is None:
        passed = False
        failed_fields.add("total_amount")
        notes.append(f"FAIL: {doc_label} total_amount is missing.")
        flags.append(
            DiscrepancyFlag(
                code="MISSING_REQUIRED_FIELD",
                field="total_amount",
                message=f"{doc_label} total_amount is missing.",
            )
        )
    elif data.subtotal is not None:
        subtotal_dec = _q2(_to_decimal(data.subtotal))
        tax_dec = _q2(_to_decimal(data.tax_amount)) if data.tax_amount is not None else Decimal("0.00")
        pph_dec = (
            _q2(_to_decimal(data.withholding_tax_amount))
            if data.withholding_tax_amount is not None
            else Decimal("0.00")
        )
        total_dec = _q2(_to_decimal(data.total_amount))

        expected_gross_total = _q2(subtotal_dec + tax_dec)
        expected_net_total = _q2(subtotal_dec + tax_dec - pph_dec)

        gross_diff = abs(expected_gross_total - total_dec)
        net_diff = abs(expected_net_total - total_dec)

        if gross_diff <= tol:
            notes.append(
                f"PASS: subtotal ({subtotal_dec:,.2f}) + tax ({tax_dec:,.2f}) == total_amount ({total_dec:,.2f})."
            )
        elif pph_dec > 0 and net_diff <= tol:
            notes.append(
                f"PASS: subtotal ({subtotal_dec:,.2f}) + tax ({tax_dec:,.2f}) - PPh ({pph_dec:,.2f}) "
                f"== total_amount ({total_dec:,.2f})."
            )
        else:
            passed = False
            failed_fields.update({"total_amount", "subtotal"})
            if data.tax_amount is not None:
                failed_fields.add("tax_amount")
            msg = (
                f"subtotal ({subtotal_dec:,.2f}) + tax ({tax_dec:,.2f}) = {expected_gross_total:,.2f} "
                f"!= total_amount ({total_dec:,.2f}); delta = {gross_diff:,.2f}."
            )
            notes.append(f"FAIL: {msg}")
            flags.append(
                DiscrepancyFlag(
                    code="ARITHMETIC_MISMATCH",
                    field="total_amount",
                    message=msg,
                    expected=float(expected_gross_total),
                    actual=float(total_dec),
                )
            )

        # Optional net_payable check on InvoiceData when both PPh and net_payable are present
        if isinstance(data, InvoiceData) and data.net_payable is not None:
            net_payable_dec = _q2(_to_decimal(data.net_payable))
            net_payable_diff = abs(expected_net_total - net_payable_dec)
            if net_payable_diff > tol:
                passed = False
                failed_fields.add("net_payable")
                msg = (
                    f"Net payable mismatch: subtotal ({subtotal_dec:,.2f}) + tax ({tax_dec:,.2f}) "
                    f"- PPh ({pph_dec:,.2f}) = {expected_net_total:,.2f} != net_payable ({net_payable_dec:,.2f})."
                )
                notes.append(f"FAIL: {msg}")
                flags.append(
                    DiscrepancyFlag(
                        code="ARITHMETIC_MISMATCH",
                        field="net_payable",
                        message=msg,
                        expected=float(expected_net_total),
                        actual=float(net_payable_dec),
                    )
                )
            else:
                notes.append(
                    f"PASS: subtotal + tax - PPh == net_payable ({net_payable_dec:,.2f})."
                )

    # 5. Date chronology check
    if _is_valid_iso_date(data.issue_date) and _is_valid_iso_date(data.due_date):
        if str(data.due_date) < str(data.issue_date):
            passed = False
            failed_fields.add("due_date")
            msg = f"due_date ({data.due_date}) precedes issue_date ({data.issue_date})."
            notes.append(f"FAIL: {msg}")
            flags.append(
                DiscrepancyFlag(
                    code="DATE_ORDER_MISMATCH",
                    field="due_date",
                    message=msg,
                    expected=f">= {data.issue_date}",
                    actual=data.due_date,
                )
            )
        else:
            notes.append(f"PASS: due_date ({data.due_date}) is on or after issue_date ({data.issue_date}).")

    return passed


def reconcile_arithmetic(
    doc_type: DocType,
    data: DocumentData,
    tolerance: Decimal | float | None = None,
) -> tuple[bool, list[str], set[str], list[DiscrepancyFlag]]:
    """Verify line-item multiplication, discount/subtotal summation, tax/PPh rates, grand total, and date order.

    Uses exact Decimal arithmetic with configurable tolerance.

    Returns:
        (reconciliation_passed, reconciliation_notes, failed_fields, discrepancy_flags)
    """
    notes: list[str] = []
    failed_fields: set[str] = set()
    flags: list[DiscrepancyFlag] = []
    passed = True

    tol = _currency_tolerance(data.currency, override=tolerance)
    items: list[LineItem] = list(data.line_items)

    if not items:
        passed = False
        failed_fields.add("line_items")
        notes.append("FAIL: No line items extracted; cannot reconcile line totals.")
        flags.append(
            DiscrepancyFlag(
                code="MISSING_REQUIRED_FIELD",
                field="line_items",
                message="No line items extracted; cannot reconcile line totals.",
            )
        )
    else:
        line_errors = 0
        for idx, item in enumerate(items, start=1):
            qty_dec = _to_decimal(item.quantity)
            price_dec = _to_decimal(item.unit_price)
            total_dec = _q2(_to_decimal(item.line_total))
            expected_line = _q2(qty_dec * price_dec)
            diff = abs(expected_line - total_dec)
            if diff > tol:
                passed = False
                line_errors += 1
                failed_fields.add("line_items")
                msg = (
                    f"Line item #{idx} ('{item.description}') mismatch: "
                    f"{item.quantity:g} * {price_dec:,.2f} = {expected_line:,.2f} != {total_dec:,.2f}"
                )
                notes.append(f"FAIL: {msg}")
                flags.append(
                    DiscrepancyFlag(
                        code="ARITHMETIC_MISMATCH",
                        field="line_items",
                        message=msg,
                        expected=float(expected_line),
                        actual=float(total_dec),
                    )
                )
        if line_errors == 0:
            notes.append(f"PASS: All {len(items)} line item(s) satisfy qty * unit_price == line_total.")

    items_sum = _q2(sum((_to_decimal(item.line_total) for item in items), Decimal("0.00")))

    if isinstance(data, InvoiceData | AdReportData):
        sub_passed = _reconcile_invoice_or_ad_report(
            data=data,
            items=items,
            items_sum=items_sum,
            tol=tol,
            notes=notes,
            failed_fields=failed_fields,
            flags=flags,
        )
        passed = passed and sub_passed

    elif isinstance(data, PurchaseOrderData):
        if data.total_amount is None:
            passed = False
            failed_fields.add("total_amount")
            notes.append("FAIL: Purchase order total_amount is missing.")
            flags.append(
                DiscrepancyFlag(
                    code="MISSING_REQUIRED_FIELD",
                    field="total_amount",
                    message="Purchase order total_amount is missing.",
                )
            )
        elif items:
            total_dec = _q2(_to_decimal(data.total_amount))
            po_diff = abs(items_sum - total_dec)
            if po_diff > tol:
                passed = False
                failed_fields.update({"total_amount", "line_items"})
                msg = (
                    f"Sum of PO line items ({items_sum:,.2f}) != total_amount ({total_dec:,.2f}); "
                    f"delta = {po_diff:,.2f}."
                )
                notes.append(f"FAIL: {msg}")
                flags.append(
                    DiscrepancyFlag(
                        code="ARITHMETIC_MISMATCH",
                        field="total_amount",
                        message=msg,
                        expected=float(items_sum),
                        actual=float(total_dec),
                    )
                )
            else:
                notes.append(
                    f"PASS: Sum of PO line items ({items_sum:,.2f}) matches total_amount ({total_dec:,.2f})."
                )

    elif isinstance(data, ReceiptData):
        if data.total_amount is None:
            passed = False
            failed_fields.add("total_amount")
            notes.append("FAIL: Receipt total_amount is missing.")
            flags.append(
                DiscrepancyFlag(
                    code="MISSING_REQUIRED_FIELD",
                    field="total_amount",
                    message="Receipt total_amount is missing.",
                )
            )
        elif items:
            tax_dec = _q2(_to_decimal(data.tax_amount)) if data.tax_amount is not None else Decimal("0.00")
            total_dec = _q2(_to_decimal(data.total_amount))
            expected_total = _q2(items_sum + tax_dec)
            rcpt_diff = abs(expected_total - total_dec)
            if rcpt_diff > tol:
                passed = False
                failed_fields.update({"total_amount", "line_items"})
                if data.tax_amount is not None:
                    failed_fields.add("tax_amount")
                msg = (
                    f"Sum of receipt items ({items_sum:,.2f}) + tax ({tax_dec:,.2f}) = {expected_total:,.2f} "
                    f"!= total_amount ({total_dec:,.2f}); delta = {rcpt_diff:,.2f}."
                )
                notes.append(f"FAIL: {msg}")
                flags.append(
                    DiscrepancyFlag(
                        code="ARITHMETIC_MISMATCH",
                        field="total_amount",
                        message=msg,
                        expected=float(expected_total),
                        actual=float(total_dec),
                    )
                )
            else:
                notes.append(
                    f"PASS: Sum of receipt items ({items_sum:,.2f}) + tax ({tax_dec:,.2f}) "
                    f"== total_amount ({total_dec:,.2f})."
                )

    return passed, notes, failed_fields, flags


def _score_field(
    field_name: str,
    value: Any,
    doc_type: DocType,
    currency: str,
    source: str,
    reconciliation_passed: bool,
    failed_fields: set[str],
) -> FieldConfidence:
    """Compute calibrated confidence score [0.0, 1.0] for an individual extracted field."""
    required = field_name in REQUIRED_FIELDS[doc_type]
    bonus = SOURCE_BONUS.get(source, 0.0)

    # Human-verified non-empty fields with no reconciliation failure get near-perfect confidence
    if source == "human" and field_name not in failed_fields and value not in (None, "", []):
        return FieldConfidence(
            field_name=field_name,
            value=value if field_name != "line_items" else f"{len(value)} item(s)",
            confidence=0.99,
            source="human",
            needs_review=False,
            reason=None,
        )

    # Missing value handling
    if value is None or value == "" or (isinstance(value, list) and len(value) == 0):
        if required:
            return FieldConfidence(
                field_name=field_name,
                value=None,
                confidence=0.10,
                source=source or "missing",
                needs_review=True,
                reason=f"Missing required field '{field_name}'",
            )
        if field_name == "vendor_npwp" and currency != "IDR":
            return FieldConfidence(
                field_name=field_name,
                value=None,
                confidence=0.90,
                source="optional",
                needs_review=False,
                reason=None,
            )
        if field_name in {
            "tax_amount",
            "discount",
            "tax_rate",
            "withholding_tax_rate",
            "withholding_tax_amount",
            "net_payable",
        }:
            return FieldConfidence(
                field_name=field_name,
                value=0.0 if field_name == "tax_amount" else None,
                confidence=0.88,
                source="optional",
                needs_review=False,
                reason=None,
            )
        return FieldConfidence(
            field_name=field_name,
            value=None,
            confidence=0.78,
            source=source or "missing",
            needs_review=False,
            reason=f"Optional field '{field_name}' not present",
        )

    # Type-specific semantic validation
    if field_name == "line_items":
        item_count = len(value)
        if field_name in failed_fields:
            return FieldConfidence(
                field_name=field_name,
                value=f"{item_count} item(s)",
                confidence=0.42,
                source=source,
                needs_review=True,
                reason="Arithmetic mismatch in line items or subtotal",
            )
        base = 0.93 + bonus
        return FieldConfidence(
            field_name=field_name,
            value=f"{item_count} item(s)",
            confidence=_clamp(base),
            source=source,
            needs_review=False,
            reason=None,
        )

    if field_name.endswith("_date"):
        if _is_valid_iso_date(str(value)):
            if field_name in failed_fields:
                return FieldConfidence(
                    field_name=field_name,
                    value=value,
                    confidence=0.45,
                    source=source,
                    needs_review=True,
                    reason="Date chronology error (due_date precedes issue_date)",
                )
            return FieldConfidence(
                field_name=field_name,
                value=value,
                confidence=_clamp(0.94 + bonus),
                source=source,
                needs_review=False,
                reason=None,
            )
        return FieldConfidence(
            field_name=field_name,
            value=value,
            confidence=0.45,
            source=source,
            needs_review=True,
            reason=f"Unparseable date format: '{value}'",
        )

    if field_name == "vendor_npwp":
        if NPWP_VALID_PATTERN.fullmatch(str(value).strip()):
            return FieldConfidence(
                field_name=field_name,
                value=value,
                confidence=_clamp(0.95 + bonus),
                source=source,
                needs_review=False,
                reason=None,
            )
        return FieldConfidence(
            field_name=field_name,
            value=value,
            confidence=0.48,
            source=source,
            needs_review=True,
            reason=f"Invalid Indonesian NPWP format: '{value}'",
        )

    if field_name == "currency":
        if str(value).upper() in VALID_CURRENCIES:
            return FieldConfidence(
                field_name=field_name,
                value=str(value).upper(),
                confidence=0.97,
                source=source,
                needs_review=False,
                reason=None,
            )
        return FieldConfidence(
            field_name=field_name,
            value=value,
            confidence=0.55,
            source=source,
            needs_review=True,
            reason=f"Unrecognized currency code: '{value}'",
        )

    if field_name in {"tax_rate", "withholding_tax_rate"}:
        rate = float(value)
        if rate < 0 or rate > 1.0:
            return FieldConfidence(
                field_name=field_name,
                value=rate,
                confidence=0.35,
                source=source,
                needs_review=True,
                reason=f"Tax rate out of valid range [0.0, 1.0]: {rate}",
            )
        if field_name in failed_fields:
            return FieldConfidence(
                field_name=field_name,
                value=rate,
                confidence=0.40,
                source=source,
                needs_review=True,
                reason="Tax rate disagrees with extracted tax amount",
            )
        return FieldConfidence(
            field_name=field_name,
            value=rate,
            confidence=_clamp(0.94 + bonus),
            source=source,
            needs_review=False,
            reason=None,
        )

    if field_name in {
        "subtotal",
        "discount",
        "tax_amount",
        "withholding_tax_amount",
        "total_amount",
        "net_payable",
    }:
        num = float(value)
        if num < 0:
            return FieldConfidence(
                field_name=field_name,
                value=num,
                confidence=0.35,
                source=source,
                needs_review=True,
                reason="Negative monetary amount",
            )
        if field_name in failed_fields:
            return FieldConfidence(
                field_name=field_name,
                value=num,
                confidence=0.38,
                source=source,
                needs_review=True,
                reason="Failed cross-field arithmetic or tax reconciliation",
            )
        base = 0.95 if reconciliation_passed else 0.84
        return FieldConfidence(
            field_name=field_name,
            value=num,
            confidence=_clamp(base + bonus),
            source=source,
            needs_review=False,
            reason=None,
        )

    if field_name in {"invoice_number", "po_number", "receipt_number", "report_number"}:
        val_s = str(value).strip()
        if field_name in failed_fields:
            return FieldConfidence(
                field_name=field_name,
                value=val_s,
                confidence=0.35,
                source=source,
                needs_review=True,
                reason=f"Duplicate document identifier '{val_s}' detected",
            )
        if len(val_s) >= 4 and re.search(r"\d", val_s):
            return FieldConfidence(
                field_name=field_name,
                value=val_s,
                confidence=_clamp(0.93 + bonus),
                source=source,
                needs_review=False,
                reason=None,
            )
        return FieldConfidence(
            field_name=field_name,
            value=val_s,
            confidence=0.52,
            source=source,
            needs_review=True,
            reason="Document identifier looks incomplete or malformed",
        )

    # Generic text fields
    val_s = str(value).strip()
    if len(val_s) >= 3 and re.search(r"[A-Za-z0-9]", val_s):
        return FieldConfidence(
            field_name=field_name,
            value=val_s,
            confidence=_clamp(0.91 + bonus),
            source=source,
            needs_review=False,
            reason=None,
        )
    return FieldConfidence(
        field_name=field_name,
        value=val_s,
        confidence=0.55,
        source=source,
        needs_review=True,
        reason=f"Extracted text for '{field_name}' is suspiciously short",
    )


def validate_extraction(
    doc_type: DocType,
    data: DocumentData,
    field_sources: dict[str, str] | None = None,
    review_confidence_threshold: float = 0.80,
    tolerance: Decimal | float | None = None,
    seen_document_ids: set[str] | None = None,
) -> ValidationOutcome:
    """Run Decimal arithmetic & tax reconciliation, duplicate ID checks, confidence scoring, and HITL triage."""
    sources = field_sources or {}
    reconciliation_passed, reconciliation_notes, failed_fields, discrepancy_flags = reconcile_arithmetic(
        doc_type,
        data,
        tolerance=tolerance,
    )

    # Duplicate invoice / document ID detection
    doc_num = get_document_number(data)
    if doc_num and seen_document_ids is not None:
        normalized_id = doc_num.strip().upper()
        if normalized_id in {d.strip().upper() for d in seen_document_ids if d}:
            doc_id_field = get_document_number_field(doc_type)
            reconciliation_passed = False
            failed_fields.add(doc_id_field)
            msg = f"Duplicate document ID '{doc_num}' already processed."
            reconciliation_notes.append(f"FAIL: {msg}")
            discrepancy_flags.append(
                DiscrepancyFlag(
                    code="DUPLICATE_INVOICE_ID",
                    field=doc_id_field,
                    message=msg,
                    actual=doc_num,
                )
            )

    field_confidences: list[FieldConfidence] = []
    weighted_sum = 0.0
    total_weight = 0.0
    any_flagged = False
    existing_flag_keys = {(f.code, f.field) for f in discrepancy_flags}

    for field_name in type(data).model_fields:
        value = getattr(data, field_name)
        src = sources.get(field_name, "layout")
        fc = _score_field(
            field_name=field_name,
            value=value,
            doc_type=doc_type,
            currency=data.currency,
            source=src,
            reconciliation_passed=reconciliation_passed,
            failed_fields=failed_fields,
        )
        field_confidences.append(fc)

        # Record structured field-level compliance flags if not already present
        if fc.needs_review and fc.reason:
            if fc.reason.startswith("Missing required field") and ("MISSING_REQUIRED_FIELD", field_name) not in existing_flag_keys:
                discrepancy_flags.append(
                    DiscrepancyFlag(code="MISSING_REQUIRED_FIELD", field=field_name, message=fc.reason)
                )
                existing_flag_keys.add(("MISSING_REQUIRED_FIELD", field_name))
            elif fc.reason.startswith("Invalid Indonesian NPWP") and ("INVALID_NPWP", field_name) not in existing_flag_keys:
                discrepancy_flags.append(
                    DiscrepancyFlag(code="INVALID_NPWP", field=field_name, message=fc.reason, actual=str(value))
                )
                existing_flag_keys.add(("INVALID_NPWP", field_name))
            elif fc.reason == "Negative monetary amount" and ("NEGATIVE_AMOUNT", field_name) not in existing_flag_keys:
                discrepancy_flags.append(
                    DiscrepancyFlag(code="NEGATIVE_AMOUNT", field=field_name, message=fc.reason, actual=float(value))
                )
                existing_flag_keys.add(("NEGATIVE_AMOUNT", field_name))

        is_required = field_name in REQUIRED_FIELDS[doc_type]
        weight = 2.0 if field_name in {"total_amount", "line_items", "subtotal"} else (1.4 if is_required else 0.6)
        weighted_sum += fc.confidence * weight
        total_weight += weight
        if fc.needs_review:
            any_flagged = True

    overall_confidence = _clamp(weighted_sum / total_weight) if total_weight > 0 else 0.0

    # Apply reconciliation penalty to overall score if cross-field math or duplicate check failed
    if not reconciliation_passed:
        overall_confidence = _clamp(min(overall_confidence, 0.72))

    needs_review = (
        overall_confidence < review_confidence_threshold
        or not reconciliation_passed
        or any_flagged
    )
    status: JobStatus = "NEEDS_REVIEW" if needs_review else "APPROVED"

    return ValidationOutcome(
        status=status,
        overall_confidence=overall_confidence,
        reconciliation_passed=reconciliation_passed,
        reconciliation_notes=reconciliation_notes,
        field_confidences=field_confidences,
        discrepancy_flags=discrepancy_flags,
    )
