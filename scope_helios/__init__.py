"""Helios Distilled real-time video generation plugin for Daydream Scope."""

import scope.core

from .pipeline import HeliosPipeline
from .schema import HeliosConfig


@scope.core.hookimpl
def register_pipelines(register):
    """Register the Helios pipeline with Scope."""
    register(HeliosPipeline)


__all__ = ["HeliosPipeline", "HeliosConfig"]
