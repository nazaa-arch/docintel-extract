"""DocIntel Extract: Multimodal Document Intelligence Pipeline."""

__version__ = "1.1.0"

from docintel.config import Settings, get_settings
from docintel.pipeline import DocumentIntelligencePipeline, summarize_batch
from docintel.schemas import (
    AdReportData,
    BatchExtractResponse,
    DiscrepancyFlag,
    DocType,
    ExtractionResult,
    FieldConfidence,
    InvoiceData,
    JobStatus,
    LineItem,
    PurchaseOrderData,
    ReceiptData,
)

__all__ = [
    "__version__",
    "AdReportData",
    "BatchExtractResponse",
    "DiscrepancyFlag",
    "DocType",
    "DocumentIntelligencePipeline",
    "ExtractionResult",
    "FieldConfidence",
    "InvoiceData",
    "JobStatus",
    "LineItem",
    "PurchaseOrderData",
    "ReceiptData",
    "Settings",
    "get_settings",
    "summarize_batch",
]
