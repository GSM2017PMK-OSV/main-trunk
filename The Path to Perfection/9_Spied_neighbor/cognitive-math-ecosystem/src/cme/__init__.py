"""Cognitive Math Ecosystem (CME)."""
from .model import Params, State, step, simulate, gradient, potential
from .analysis import equilibrium, health_conditions, lyapunov_trace
from .agents import CMEClient, AgentAction, Observation
from .optimizer import OptimizerConfig, solve as solve_control
from .agent_loop import LoopConfig, LoopResult, run as run_agent
from .report import generate_report, generate_report_from_loop
from .report_html import generate_html_report, generate_html_from_loop
from .report_pdf import generate_pdf_report, generate_pdf_from_loop
from .singularity import (SingularityConfig, SingularityResult,
                          run as singularity_run)
from .self_improve import (SelfImproveConfig, SelfImproveResult,
                           run as self_improve_run)

__all__ = [
    "Params", "State", "step", "simulate", "gradient", "potential",
    "equilibrium", "health_conditions", "lyapunov_trace",
    "CMEClient", "AgentAction", "Observation",
    "OptimizerConfig", "solve_control",
    "LoopConfig", "LoopResult", "run_agent",
    "generate_report", "generate_report_from_loop",
    "generate_html_report", "generate_html_from_loop",
    "generate_pdf_report", "generate_pdf_from_loop",
    "SingularityConfig", "SingularityResult", "singularity_run",
    "SelfImproveConfig", "SelfImproveResult", "self_improve_run",
]
