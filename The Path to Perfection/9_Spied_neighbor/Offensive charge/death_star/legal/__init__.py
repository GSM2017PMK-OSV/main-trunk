"""Правовой контур защиты модели Death Star."""
from .registry import CopyrightRegistry
from .license import LicenseManager, License
from .consent import MutualConsent
from .payments import PaymentSplitter
from .audit import AuditLog
from .watermark import Watermarker
from .guardian import LicenseGuardian

__all__ = [
    "CopyrightRegistry", "LicenseManager", "License",
    "MutualConsent", "PaymentSplitter", "AuditLog",
    "Watermarker", "LicenseGuardian",
]
