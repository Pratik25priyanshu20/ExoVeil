"""EXOVEIL: Detecting Single-Transit Exoplanets Through Learned Stellar Behaviour.

A world-model-based transit detection system that learns what stars should
look like and flags when reality disagrees. Detects single-transit events
that phase-folding-dependent systems cannot find.

Quick start:
    from exoveil import ExoVeil
    model = ExoVeil.from_pretrained()
    results = model.detect("KIC 11812062")
"""

__version__ = "0.1.1"
__author__ = "Pratik Priyanshu"

from exoveil.core import ExoVeil

__all__ = ["ExoVeil"]
