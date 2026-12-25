"""Prototype: features for one task, written by an AI model and scored by TSFEL."""

from .comparison import Report
from .designer import FeatureDesigner, Round
from .prompt import Task
from .sandbox import CodeError, DockerSandbox, ProcessSandbox, SandboxError
from .setup_check import check_setup

__all__ = [
    "CodeError",
    "DockerSandbox",
    "FeatureDesigner",
    "ProcessSandbox",
    "Report",
    "Round",
    "SandboxError",
    "Task",
    "check_setup",
]
