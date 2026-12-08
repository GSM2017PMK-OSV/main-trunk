"""Правовой контур защиты модели Death Star."""

from .audit import AuditLog
from .consent import MutualConsent
from .guardian import LicenseGuardian
from .license import License, LicenseManager
from .payments import PaymentSplitter
from .registry import CopyrightRegistry
from .watermark import Watermarker

__all__ = [
    "CopyrightRegistry",
    "LicenseManager",
    "License",
    "MutualConsent",
    "PaymentSplitter",
    "AuditLog",
    "Watermarker",
    "LicenseGuardian",
]
