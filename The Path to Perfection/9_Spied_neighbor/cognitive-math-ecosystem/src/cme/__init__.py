"""Cognitive Math Ecosystem (CME)."""

from .agent_loop import LoopConfig, LoopResult
from .agent_loop import run as run_agent
from .agents import AgentAction, CMEClient, Observation
from .analysis import equilibrium, health_conditions, lyapunov_trace
from .model import Params, State, gradient, potential, simulate, step
from .optimizer import OptimizerConfig
from .optimizer import solve as solve_control
from .report import generate_report, generate_report_from_loop
from .report_html import generate_html_from_loop, generate_html_report
from .report_pdf import generate_pdf_from_loop, generate_pdf_report
from .self_improve import SelfImproveConfig, SelfImproveResult
from .self_improve import run as self_improve_run
from .singularity import SingularityConfig, SingularityResult
from .singularity import run as singularity_run

__all__ = [
    "Params",
    "State",
    "step",
    "simulate",
    "gradient",
    "potential",
    "equilibrium",
    "health_conditions",
    "lyapunov_trace",
    "CMEClient",
    "AgentAction",
    "Observation",
    "OptimizerConfig",
    "solve_control",
    "LoopConfig",
    "LoopResult",
    "run_agent",
    "generate_report",
    "generate_report_from_loop",
    "generate_html_report",
    "generate_html_from_loop",
    "generate_pdf_report",
    "generate_pdf_from_loop",
    "SingularityConfig",
    "SingularityResult",
    "singularity_run",
    "SelfImproveConfig",
    "SelfImproveResult",
    "self_improve_run",
]
