"""Offline disaster & rural clinic triage router and shared system prompt templates.

Assigns incoming prompts to C++20 scheduler priority tiers:
- CRITICAL: Acute medical emergencies (hemorrhage, airway, cardiac, anaphylaxis, trauma)
- URGENT:   Disaster logistics (shelter capacity, water purification, generator/fuel routing, comms)
- ROUTINE:  General rural clinic reference, supply inventory, follow-up care

Shared system prompt prefixes are intentionally aligned to 16-token KV-cache block
boundaries to maximize PagedAttention prefix-cache hit rates across concurrent responders.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import HAS_CPP_EXT

if HAS_CPP_EXT:
    from . import RequestPriority
else:  # pragma: no cover
    class RequestPriority:  # type: ignore[no-redef]
        ROUTINE = 0
        URGENT = 1
        CRITICAL = 2


SYSTEM_PREFIX_MEDICAL = (
    "[RESCUESERVE-OFFLINE-MEDICAL-TRIAGE] "
    "Provide concise, structured START/SALT field triage steps. "
    "Always flag life-threatening ABC (Airway, Breathing, Circulation) risks first. "
    "Note: Offline clinical decision support only; defer to licensed medical personnel when reachable.\n"
)

SYSTEM_PREFIX_LOGISTICS = (
    "[RESCUESERVE-OFFLINE-DISASTER-LOGISTICS] "
    "Provide structured shelter, water, power, and supply-routing checklists "
    "for disconnected rural and post-disaster zones.\n"
)

_CRITICAL_PATTERNS = re.compile(
    r"\b(hemorrhag|bleed|tourniquet|airway|unconscious|cardiac|cpr|anaphyla|seizure|"
    r"stroke|hypotherm|crush injur|chest pain|not breathing|pulse|triage|shock|burn)\w*\b",
    re.IGNORECASE,
)

_URGENT_PATTERNS = re.compile(
    r"\b(hurricane|earthquake|flood|wildfire|shelter|generator|water purif|evacuat|"
    r"insulin|cold chain|oxygen tank|blackout|bridge out|road blocked|supply route|diesel)\w*\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TriageDecision:
    priority: object
    priority_label: str
    domain: str
    formatted_prompt: str


def classify_and_format_prompt(user_prompt: str) -> TriageDecision:
    """Classify an offline field query and prepend the matching shared system prefix."""
    if _CRITICAL_PATTERNS.search(user_prompt):
        return TriageDecision(
            priority=RequestPriority.CRITICAL,
            priority_label="CRITICAL",
            domain="medical_triage",
            formatted_prompt=f"{SYSTEM_PREFIX_MEDICAL}QUERY: {user_prompt}\nRESPONSE:",
        )
    if _URGENT_PATTERNS.search(user_prompt):
        return TriageDecision(
            priority=RequestPriority.URGENT,
            priority_label="URGENT",
            domain="disaster_logistics",
            formatted_prompt=f"{SYSTEM_PREFIX_LOGISTICS}QUERY: {user_prompt}\nRESPONSE:",
        )
    return TriageDecision(
        priority=RequestPriority.ROUTINE,
        priority_label="ROUTINE",
        domain="rural_reference",
        formatted_prompt=f"{SYSTEM_PREFIX_LOGISTICS}QUERY: {user_prompt}\nRESPONSE:",
    )
