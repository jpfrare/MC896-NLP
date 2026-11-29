"""Internal, format-agnostic data structures for the Virtual Patient Simulator.

Only (id, type, text) on nodes and (source, target, relation) on edges are
assumed to exist across all upstream graph formats. Any extra fields (such as
evidence, value, unit, cui, norm, polarity, or score) are stored in `attrs`.
"""

from dataclasses import dataclass, field
from typing import Any

NODE_TYPES = (
    "PATIENT",
    "SYMPTOM",
    "DIAGNOSIS",
    "FINDING",
    "PROCEDURE",
    "MEDICATION",
    "VALUE",
    "TREATMENT",
    "HISTORY",
    "CONTEXT",
)

RELATION_TYPES = (
    "HAS_SYMPTOM",
    "UNDERWENT_PROCEDURE",
    "SUPPORTS",
    "TREATED_BY",
    "HAS_VALUE",
    "MODIFY",
    "SUB_PROCEDURE",
    "OVERLAP",
    "BEFORE",
    "AFTER",
    "IDENTICAL",
    "CAUSE",
)


_TREND_LABELS = {
    "INCREASE": "increasing",
    "INC": "increasing",
    "DECREASE": "decreasing",
    "DEC": "decreasing",
    "STAY": "stable",
}


@dataclass
class KGNode:
    """Single node in a clinical case graph."""

    id: str
    type: str
    text: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def display_text(self) -> str:
        """Return text enriched with folded duration, modifiers, values, or trend."""
        out = self.text
        duration = str(self.attrs.get("duration") or "").strip()
        if duration and duration.lower() not in out.lower():
            out = f"{duration} {out}"

        details: list[str] = []
        for m in self.attrs.get("modifiers") or []:
            if str(m).lower() not in out.lower():
                details.append(str(m))
        for v in self.attrs.get("values") or []:
            if str(v).lower() not in out.lower():
                details.append(str(v))

        val = self.attrs.get("value")
        unit = self.attrs.get("unit")
        if val is not None and unit and str(val) not in out:
            details.append(f"{val} {unit}")

        trend = str(self.attrs.get("trend") or "").strip().upper()
        if trend:
            details.append(_TREND_LABELS.get(trend, trend.lower()))

        if details:
            out = f"{out} ({', '.join(details)})"
        return out


@dataclass
class KGEdge:
    """Directed typed edge between two nodes in a clinical case graph."""

    source: str
    target: str
    relation: str
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source, self.target, self.relation)


@dataclass
class CaseGraph:
    """Complete clinical graph and optional MultiCaRe metadata for one case."""

    case_id: str
    nodes: dict[str, KGNode] = field(default_factory=dict)
    edges: list[KGEdge] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def nodes_of_type(self, node_type: str) -> list[KGNode]:
        return [n for n in self.nodes.values() if n.type == node_type]

    def outgoing(self, node_id: str, relation: str | None = None) -> list[KGEdge]:
        return [
            e
            for e in self.edges
            if e.source == node_id and (relation is None or e.relation == relation)
        ]

    def incoming(self, node_id: str, relation: str | None = None) -> list[KGEdge]:
        return [
            e
            for e in self.edges
            if e.target == node_id and (relation is None or e.relation == relation)
        ]

    def is_playable(self) -> bool:
      """A case is playable if it has positive symptoms, procedures, and a positive diagnosis."""
      def _pos(nodes: list[KGNode]) -> bool:
          return any(
              str(n.attrs.get("polarity", "")).strip().upper() not in {"NEG", "NEGATIVE", "ABSENT", "DENIED"}
              for n in nodes
          )
      return bool(
          _pos(self.nodes_of_type("SYMPTOM"))
          and self.nodes_of_type("PROCEDURE")
          and _pos(self.nodes_of_type("DIAGNOSIS"))
      )

    def summary_stats(self) -> dict[str, int]:
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "symptoms": len(self.nodes_of_type("SYMPTOM")),
            "procedures": len(self.nodes_of_type("PROCEDURE")),
            "findings": len(self.nodes_of_type("FINDING")),
            "diagnoses": len(self.nodes_of_type("DIAGNOSIS")),
        }
