from .core import farkas_certificate
from .certificates import verify_certificate
from .explain import extract_and_explain
from .duality import solve_primal_dual, minimax_value
from .projections import (
    random_orthonormal_basis, coordinate_basis,
    plot_projection, plot_all_coordinate_projections,
)
from .attention import attention_report, attention_from_payload, AttentionReport
from .schema import FARKAS_RESPONSE_SCHEMA, validate_response

from .erosion import erode_certificate, ErosionResult, ErosionStep

__all__ = [
    "farkas_certificate",
    "verify_certificate",
    "extract_and_explain",
    "solve_primal_dual",
    "minimax_value",
    "random_orthonormal_basis",
    "coordinate_basis",
    "plot_projection",
    "plot_all_coordinate_projections",
    "attention_report",
    "attention_from_payload",
    "AttentionReport",
    "FARKAS_RESPONSE_SCHEMA",
    "validate_response",
]
