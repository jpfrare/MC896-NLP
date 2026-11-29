"""Deterministic Virtual Patient state machine driven purely by node/edge types."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import random
import re
from typing import Any

try:
    from .models import CaseGraph, KGNode
except ImportError:
    from models import CaseGraph, KGNode

_FALLBACK_DECOYS = [
    "Complete blood count (CBC)",
    "Chest X-ray",
    "Electrocardiogram (ECG)",
    "Abdominal ultrasound",
    "Comprehensive metabolic panel",
    "Urinalysis",
    "Lumbar puncture",
    "Brain MRI",
    "Echocardiogram",
    "Thyroid function panel",
]

# Acronyms / abbreviations that should stay uppercase inside a title-cased label
_KEEP_UPPER = {
    "CBC", "ECG", "EKG", "MRI", "CT", "PET", "SPECT", "EEG", "EMG",
    "EUS", "FNA", "PCR", "ELISA", "ABG", "ABCs", "INR", "PTT", "TSH",
    "T3", "T4", "FSH", "LH", "AFP", "PSA", "CEA", "CA", "HIV", "HCV",
    "HBV", "CSF", "BMP", "CMP", "LFT", "CRP", "ESR", "ANA", "ANCA",
    "AST", "ALT", "GGT", "LDH", "BNP", "ABI", "EUS-FNA",
}


def _normalize_procedure_label(text: str) -> str:
    """Title-case a procedure label while preserving known acronyms."""
    # title() lowercases everything then upcases after word boundaries —
    # we need a smarter approach to keep acronyms intact.
    words = text.strip().split()
    result = []
    for i, word in enumerate(words):
        # Strip surrounding punctuation to check the core token
        core = word.strip("(),;:")
        if core.upper() in _KEEP_UPPER:
            # Keep the acronym uppercase, preserve surrounding punctuation
            result.append(word.upper() if core == word else word.replace(core, core.upper()))
        elif i == 0 or word[0].isalpha():
            result.append(word.capitalize())
        else:
            result.append(word)
    return " ".join(result)

_STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "with", "in", "on", "to", "for", "by", "is", "was"
}


@dataclass
class ProcedureEntry:
    """One actionable clinical procedure/exam and the subgraph it unlocks."""

    node_id: str
    label: str
    finding_ids: list[str] = field(default_factory=list)
    value_ids: list[str] = field(default_factory=list)
    edge_keys: list[tuple[str, str, str]] = field(default_factory=list)
    evidences: list[str] = field(default_factory=list)


@dataclass
class CaseBundle:
    """Prepared simulation scenario derived from a single CaseGraph."""

    graph: CaseGraph
    patient_label: str
    initial_node_ids: set[str]
    initial_edge_keys: set[tuple[str, str, str]]
    hidden_symptom_ids: list[str]
    denied_items: list[str]
    procedures_by_label: dict[str, ProcedureEntry]
    decoy_procedures: list[str]
    order_menu: list[str]
    diagnoses: list[KGNode]
    treatments: list[dict[str, Any]]
    key_finding_ids: set[str]


@dataclass
class SimulationState:
    """Mutable session state for an active Virtual Patient playthrough."""

    case_id: str
    unlocked_nodes: set[str]
    unlocked_edges: set[tuple[str, str, str]]
    ordered_real: list[str] = field(default_factory=list)
    ordered_decoys: list[str] = field(default_factory=list)
    discovered_symptoms: list[str] = field(default_factory=list)
    workup_log: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    submitted: bool = False
    assessment: dict[str, Any] | None = None
    node_statuses: dict[str, str] = field(default_factory=dict)


def _is_negated(node: KGNode) -> bool:
    pol = str(node.attrs.get("polarity", "")).strip().upper()
    return pol in {"NEG", "NEGATIVE", "ABSENT", "DENIED"}


def _seed_for_case(case_id: str) -> int:
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


_PATIENT_PART_ORDER = {
    "AGE": 0,
    "SEX": 1,
    "SUBJECT": 2,
    "PATIENT": 3,
    "PERSONAL_BACKGROUND": 4,
    "OCCUPATION": 5,
}


_PATIENT_STOPWORDS = {
    "he", "she", "they", "the patient", "patient", "the man", "the woman",
    "the child", "the boy", "the girl", "him", "her", "his", "their",
    "our patient", "a patient", "this patient",
}


def _format_patient_label(graph: CaseGraph) -> str:
    patients = graph.nodes_of_type("PATIENT")
    if patients:
        ordered = sorted(
            patients,
            key=lambda n: _PATIENT_PART_ORDER.get(str(n.attrs.get("raw_type", n.type)).upper(), 9),
        )
        seen: list[str] = []
        for p in ordered:
            t = p.text.strip()
            # Skip pronouns and generic nouns — prefer descriptive mentions (age, sex, etc.)
            if t and t.lower() not in _PATIENT_STOPWORDS and t.lower() not in {x.lower() for x in seen}:
                seen.append(t)
        if seen:
            return " ".join(seen)
        # All nodes were stopwords — fall back to the longest one
        best = max(patients, key=lambda n: len(n.text))
        return best.text.strip()
    age = str(graph.metadata.get("age", "")).strip()
    gender = str(graph.metadata.get("gender", "")).strip()
    parts = []
    if age and age.lower() != "nan":
        try:
            age_num = float(age)
            parts.append(f"{int(age_num)}-year-old" if age_num.is_integer() else f"{age}yo")
        except ValueError:
            parts.append(age)
    if gender and gender.lower() not in {"unknown", "nan"}:
        parts.append(gender.lower())
    return " ".join(parts) if parts else f"Patient ({graph.case_id})"


def _attached_modifiers(
    graph: CaseGraph,
    node_id: str,
    allowed_types: set[str] | None = None,
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Collect attached values/modifiers from both outgoing HAS_VALUE and incoming MODIFY."""
    mod_ids: list[str] = []
    edge_keys: list[tuple[str, str, str]] = []
    allowed = allowed_types or {"VALUE", "CONTEXT", "FINDING"}

    for edge in graph.outgoing(node_id, "HAS_VALUE"):
        tgt = graph.nodes.get(edge.target)
        if tgt and tgt.type in allowed:
            mod_ids.append(tgt.id)
            edge_keys.append(edge.key)

    for edge in graph.incoming(node_id, "MODIFY"):
        src = graph.nodes.get(edge.source)
        if src and src.type in allowed:
            mod_ids.append(src.id)
            edge_keys.append(edge.key)

    return list(dict.fromkeys(mod_ids)), list(dict.fromkeys(edge_keys))


def _collect_treatments(graph: CaseGraph) -> list[dict[str, Any]]:
    treatments: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_target(target: KGNode, evidence: str = "") -> None:
        if target.id in seen:
            return
        seen.add(target.id)
        mod_ids, _ = _attached_modifiers(graph, target.id, allowed_types={"VALUE", "CONTEXT"})
        doses = [str(v) for v in (target.attrs.get("values") or [])]
        doses.extend(graph.nodes[mid].display_text() for mid in mod_ids if mid in graph.nodes)
        doses = list(dict.fromkeys(doses))
        treatments.append({
            "node_id": target.id,
            "text": target.text,
            "type": target.type,
            "doses": doses,
            "evidence": evidence,
        })

    for edge in graph.edges:
        if edge.relation != "TREATED_BY":
            continue
        target = graph.nodes.get(edge.target)
        if target:
            add_target(target, evidence=str(edge.attrs.get("evidence", "")))

    # MACCROBAT-style fallback: MEDICATION and TREATMENT nodes without explicit TREATED_BY edges
    for ntype in ("MEDICATION", "TREATMENT"):
        for node in graph.nodes_of_type(ntype):
            if not _is_negated(node):
                add_target(node)
    return treatments


def build_case_bundle(
    graph: CaseGraph,
    all_graphs: dict[str, CaseGraph] | None = None,
    num_decoys: int = 4,
) -> CaseBundle:
    """Extract initial presentation, unlockable workups, decoys, and targets."""
    rng = random.Random(_seed_for_case(graph.case_id))

    patient_ids = {n.id for n in graph.nodes_of_type("PATIENT")}
    diagnosis_ids = {n.id for n in graph.nodes_of_type("DIAGNOSIS")}
    treatment_only_ids = {
        e.target
        for e in graph.edges
        if e.relation == "TREATED_BY"
        and not graph.outgoing(e.target, "SUPPORTS")
        and not any(ie.relation == "UNDERWENT_PROCEDURE" for ie in graph.incoming(e.target))
    }

    # Initial reveal: PATIENT + presentation CONTEXT + first non-negated SYMPTOM;
    # secondary SYMPTOMs and HISTORY stay locked until uncovered in patient chat.
    initial_nodes: set[str] = set(patient_ids)
    initial_edges: set[tuple[str, str, str]] = set()
    hidden_symptom_ids: list[str] = []
    denied_items: list[str] = []

    # Unlock non-diagnostic presentation context (e.g., Clinical_event, Nonbiological_location)
    secret_types = {"DIAGNOSIS", "PROCEDURE", "FINDING", "MEDICATION", "TREATMENT"}
    for cnode in graph.nodes_of_type("CONTEXT"):
        raw_t = str(cnode.attrs.get("raw_type", "")).upper()
        touches_secret = any(
            (e.target in graph.nodes and graph.nodes[e.target].type in secret_types and e.relation == "MODIFY")
            for e in graph.outgoing(cnode.id)
        )
        if not touches_secret and raw_t in {"CLINICAL_EVENT", "NONBIOLOGICAL_LOCATION", "DATE", "TIME", "CONTEXT", ""}:
            initial_nodes.add(cnode.id)

    positive_symptoms = []
    for node in graph.nodes_of_type("SYMPTOM"):
        if _is_negated(node):
            denied_items.append(node.text)
        else:
            positive_symptoms.append(node)

    for idx, node in enumerate(positive_symptoms):
        if idx == 0:
            initial_nodes.add(node.id)
            mod_ids, mod_edges = _attached_modifiers(graph, node.id, allowed_types={"VALUE", "CONTEXT"})
            initial_nodes.update(mod_ids)
            initial_edges.update(mod_edges)
        else:
            hidden_symptom_ids.append(node.id)

    for hnode in graph.nodes_of_type("HISTORY"):
        if _is_negated(hnode):
            denied_items.append(hnode.text)
        else:
            hidden_symptom_ids.append(hnode.id)

    for edge in graph.edges:
        if edge.source in initial_nodes and edge.target in initial_nodes:
            initial_edges.add(edge.key)

    # Workup procedures: every PROCEDURE except pure TREATED_BY targets (unless no others exist)
    all_procs = graph.nodes_of_type("PROCEDURE")
    workup_procs = [p for p in all_procs if p.id not in treatment_only_ids] or all_procs

    procedures_by_label: dict[str, ProcedureEntry] = {}
    used_labels: dict[str, int] = {}
    key_finding_ids: set[str] = set()

    for proc in workup_procs:
        count = used_labels.get(proc.text.lower(), 0) + 1
        used_labels[proc.text.lower()] = count
        label = _normalize_procedure_label(proc.text) if count == 1 else f"{_normalize_procedure_label(proc.text)} (#{count})"

        finding_ids: list[str] = []
        value_ids: list[str] = []
        edge_keys: list[tuple[str, str, str]] = []
        evidences: list[str] = []

        for edge in graph.incoming(proc.id, "UNDERWENT_PROCEDURE"):
            if edge.source in patient_ids:
                edge_keys.append(edge.key)

        # Outgoing links (schema.py SUPPORTS/HAS_VALUE or timeline context edges)
        for edge in graph.outgoing(proc.id):
            tgt = graph.nodes.get(edge.target)
            if not tgt or tgt.id in diagnosis_ids:
                continue
            if tgt.type == "FINDING":
                if _is_negated(tgt):
                    denied_items.append(f"{proc.text}: no {tgt.text}")
                    continue
                finding_ids.append(tgt.id)
                key_finding_ids.add(tgt.id)
                edge_keys.append(edge.key)
                if ev := edge.attrs.get("evidence"):
                    evidences.append(str(ev))
                mod_ids, mod_edges = _attached_modifiers(graph, tgt.id, allowed_types={"VALUE", "CONTEXT"})
                value_ids.extend(mod_ids)
                edge_keys.extend(mod_edges)
            elif tgt.type == "VALUE" or edge.relation == "HAS_VALUE":
                value_ids.append(tgt.id)
                edge_keys.append(edge.key)
                if ev := edge.attrs.get("evidence"):
                    evidences.append(str(ev))
            elif tgt.id in initial_nodes and edge.relation in {"BEFORE", "AFTER", "OVERLAP"}:
                edge_keys.append(edge.key)

        # Incoming MACCROBAT modifiers (Lab_value/Detailed_description --MODIFY--> Procedure)
        # and sub-procedures (Child_proc --SUB_PROCEDURE--> Parent_proc)
        mod_ids, mod_edges = _attached_modifiers(
            graph, proc.id, allowed_types={"VALUE", "CONTEXT", "FINDING"}
        )
        for mid in mod_ids:
            mnode = graph.nodes[mid]
            if mnode.type == "FINDING":
                finding_ids.append(mid)
                key_finding_ids.add(mid)
            else:
                value_ids.append(mid)
        edge_keys.extend(mod_edges)

        for sub_edge in graph.incoming(proc.id, "SUB_PROCEDURE"):
            sub_node = graph.nodes.get(sub_edge.source)
            if not sub_node or sub_node.id in diagnosis_ids:
                continue
            edge_keys.append(sub_edge.key)
            if sub_node.type == "PROCEDURE":
                finding_ids.append(sub_node.id)
            else:
                value_ids.append(sub_node.id)
            sub_mods, sub_mod_edges = _attached_modifiers(graph, sub_node.id, allowed_types={"VALUE", "CONTEXT", "FINDING"})
            value_ids.extend(sub_mods)
            edge_keys.extend(sub_mod_edges)

        procedures_by_label[label] = ProcedureEntry(
            node_id=proc.id,
            label=label,
            finding_ids=list(dict.fromkeys(finding_ids)),
            value_ids=list(dict.fromkeys(value_ids)),
            edge_keys=list(dict.fromkeys(edge_keys)),
            evidences=list(dict.fromkeys(evidences)),
        )

    # Sample decoy procedures from other cases (with fallback bank)
    real_lower = {p.text.lower() for p in all_procs} | {k.lower() for k in procedures_by_label}
    candidate_decoys: list[str] = []
    if all_graphs:
        for cid, other in sorted(all_graphs.items()):
            if cid == graph.case_id:
                continue
            for p in other.nodes_of_type("PROCEDURE"):
                normed = _normalize_procedure_label(p.text)
                if p.text.lower() not in real_lower and normed not in candidate_decoys:
                    candidate_decoys.append(normed)

    rng.shuffle(candidate_decoys)
    decoys = candidate_decoys[:num_decoys]
    if len(decoys) < num_decoys:
        normed_fallbacks = [_normalize_procedure_label(d) for d in _FALLBACK_DECOYS]
        extras = [d for d in normed_fallbacks if d.lower() not in real_lower and d not in decoys]
        rng.shuffle(extras)
        decoys.extend(extras[: num_decoys - len(decoys)])

    order_menu = list(procedures_by_label.keys()) + decoys
    rng.shuffle(order_menu)

    return CaseBundle(
        graph=graph,
        patient_label=_format_patient_label(graph),
        initial_node_ids=initial_nodes,
        initial_edge_keys=initial_edges,
        hidden_symptom_ids=hidden_symptom_ids,
        denied_items=list(dict.fromkeys(denied_items)),
        procedures_by_label=procedures_by_label,
        decoy_procedures=decoys,
        order_menu=order_menu,
        diagnoses=[d for d in graph.nodes_of_type("DIAGNOSIS") if not _is_negated(d)],
        treatments=_collect_treatments(graph),
        key_finding_ids=key_finding_ids,
    )


def start_simulation(bundle: CaseBundle) -> SimulationState:
    """Create initial SimulationState with only patient + initial symptoms unlocked."""
    symptoms = [
        bundle.graph.nodes[nid].display_text()
        for nid in sorted(bundle.initial_node_ids)
        if bundle.graph.nodes[nid].type == "SYMPTOM"
    ]
    intro = (
        f"Hello doctor, I'm a **{bundle.patient_label}**. "
        + (f"I came in because of: {', '.join(symptoms)}." if symptoms else "How can I help you today?")
    )
    return SimulationState(
        case_id=bundle.graph.case_id,
        unlocked_nodes=set(bundle.initial_node_ids),
        unlocked_edges=set(bundle.initial_edge_keys),
        messages=[{"role": "assistant", "content": intro}],
    )


def order_procedure(state: SimulationState, bundle: CaseBundle, selected_label: str) -> dict[str, Any]:
    """Order a real or decoy procedure, updating unlocked graph state."""
    if state.submitted:
        return {"status": "closed", "label": selected_label, "findings": [], "values": [], "evidences": []}

    if selected_label in bundle.procedures_by_label:
        entry = bundle.procedures_by_label[selected_label]
        already_ordered = selected_label in state.ordered_real
        if not already_ordered:
            state.ordered_real.append(selected_label)

        state.unlocked_nodes.add(entry.node_id)
        state.unlocked_nodes.update(entry.finding_ids)
        state.unlocked_nodes.update(entry.value_ids)
        state.unlocked_edges.update(entry.edge_keys)

        findings_out = []
        for fid in entry.finding_ids:
            fnode = bundle.graph.nodes[fid]
            mod_ids, _ = _attached_modifiers(bundle.graph, fid, allowed_types={"VALUE", "CONTEXT"})
            attached_vals = [
                bundle.graph.nodes[mid].display_text()
                for mid in mod_ids
                if mid in bundle.graph.nodes
            ]
            label = fnode.display_text() if not attached_vals else f"{fnode.display_text()} ({', '.join(attached_vals)})"
            findings_out.append(label)

        direct_vals = [
            bundle.graph.nodes[vid].display_text()
            for vid in entry.value_ids
            if not any(
                (e.source in entry.finding_ids and e.target == vid)
                or (e.target in entry.finding_ids and e.source == vid)
                for e in bundle.graph.edges
            )
        ]
        proc_node = bundle.graph.nodes[entry.node_id]
        folded_vals = [str(v) for v in (proc_node.attrs.get("values") or [])]
        direct_vals = list(dict.fromkeys(folded_vals + direct_vals))

        result = {
            "status": "found",
            "already_ordered": already_ordered,
            "label": selected_label,
            "findings": findings_out,
            "values": direct_vals,
            "evidences": entry.evidences,
        }
        if not already_ordered:
            state.workup_log.append(result)
        return result

    already_decoy = selected_label in state.ordered_decoys
    if not already_decoy:
        state.ordered_decoys.append(selected_label)
    result = {
        "status": "decoy",
        "already_ordered": already_decoy,
        "label": selected_label,
        "findings": [],
        "values": [],
        "evidences": [],
    }
    if not already_decoy:
        state.workup_log.append(result)
    return result


_INTERVIEW_SYNONYMS: dict[str, set[str]] = {
    "pale": {"pallor", "conjunctival"},
    "pallor": {"pale", "conjunctival"},
    "bleed": {"bleeding", "menorrhagia", "blood", "period", "periods"},
    "period": {"menorrhagia", "bleeding"},
    "periods": {"menorrhagia", "bleeding"},
    "pain": {"ache", "headache", "headaches", "tender", "tenderness"},
    "head": {"headache", "headaches", "parietal", "skull"},
    "headache": {"headaches", "pain"},
    "headaches": {"headache", "pain"},
    "breath": {"breathing", "respiratory", "tachypnea", "shortness"},
    "breathing": {"respiratory", "tachypnea", "rate"},
    "vitals": {"pressure", "respiratory", "hypotension", "tachypnea", "temperature", "pulse"},
    "vital": {"pressure", "respiratory", "hypotension", "tachypnea", "temperature", "pulse"},
    "pressure": {"bp", "hypotension", "blood"},
    "bp": {"pressure", "hypotension"},
}

_BROAD_HISTORY_PHRASES = (
    "other symptom",
    "any symptom",
    "anything else",
    "what else",
    "more symptom",
    "associated symptom",
    "physical exam",
    "examination",
    "tell me more",
    "how do you feel",
    "complain",
    "history",
)


def get_locked_symptoms(state: SimulationState, bundle: CaseBundle) -> list[dict[str, str]]:
    """Return remaining hidden symptoms that can still be uncovered by interviewing."""
    patient_ids = {n.id for n in bundle.graph.nodes_of_type("PATIENT")}
    locked: list[dict[str, str]] = []
    for sid in bundle.hidden_symptom_ids:
        if sid in state.unlocked_nodes:
            continue
        node = bundle.graph.nodes.get(sid)
        if not node:
            continue
        evidences = [
            str(e.attrs["evidence"])
            for e in bundle.graph.incoming(sid, "HAS_SYMPTOM")
            if e.source in patient_ids and e.attrs.get("evidence")
        ]
        locked.append({
            "id": sid,
            "text": node.display_text(),
            "evidence": evidences[0] if evidences else "",
        })
    return locked


def match_symptom_candidates(question: str, locked: list[dict[str, str]]) -> list[str]:
    """Match an interview question against locked symptom dicts [{id, text, evidence}]."""
    if not locked:
        return []

    q_low = question.lower()
    q_toks = _tokens(question)
    expanded_q = set(q_toks)
    for tok in q_toks:
        expanded_q.update(_INTERVIEW_SYNONYMS.get(tok, ()))

    matched = [
        item["id"]
        for item in locked
        if expanded_q & (_tokens(item["text"]) | _tokens(item.get("evidence", "")))
    ]
    if matched:
        return matched

    if any(phrase in q_low for phrase in _BROAD_HISTORY_PHRASES):
        return [locked[0]["id"]]
    return []


def match_hidden_symptoms(
    question: str,
    state: SimulationState,
    bundle: CaseBundle,
) -> list[str]:
    """Deterministically match a student's interview question to locked symptoms."""
    return match_symptom_candidates(question, get_locked_symptoms(state, bundle))


def unlock_symptoms(
    state: SimulationState,
    bundle: CaseBundle,
    symptom_ids: list[str],
) -> list[str]:
    """Unlock specific symptom/history nodes (and attached edges/modifiers) in the KG."""
    if state.submitted:
        return []
    allowed = set(bundle.hidden_symptom_ids)
    newly_unlocked: list[str] = []

    for sid in symptom_ids:
        if sid not in allowed or sid in state.unlocked_nodes:
            continue
        node = bundle.graph.nodes.get(sid)
        if not node:
            continue
        state.unlocked_nodes.add(sid)
        mod_ids, mod_edges = _attached_modifiers(bundle.graph, sid, allowed_types={"VALUE", "CONTEXT"})
        state.unlocked_nodes.update(mod_ids)
        state.unlocked_edges.update(mod_edges)
        for edge in bundle.graph.edges:
            if edge.source in state.unlocked_nodes and edge.target in state.unlocked_nodes:
                if edge.source == sid or edge.target == sid:
                    state.unlocked_edges.add(edge.key)

        label = node.display_text()
        if label not in state.discovered_symptoms:
            state.discovered_symptoms.append(label)
        newly_unlocked.append(label)
    return newly_unlocked


def get_unlocked_context(state: SimulationState, bundle: CaseBundle) -> dict[str, Any]:
    """Return spoiler-free unlocked facts for the grounded Patient Chat LLM."""
    symptoms: list[str] = []
    history: list[str] = []
    context_items: list[str] = []
    procedures: list[str] = []
    findings: list[str] = []
    values: list[str] = []

    for nid in sorted(state.unlocked_nodes):
        node = bundle.graph.nodes.get(nid)
        if not node or node.type in {"DIAGNOSIS", "MEDICATION", "TREATMENT"}:
            continue
        if node.type == "SYMPTOM":
            symptoms.append(node.display_text())
        elif node.type == "HISTORY":
            history.append(node.display_text())
        elif node.type == "CONTEXT":
            context_items.append(node.display_text())
        elif node.type == "PROCEDURE":
            procedures.append(node.text)
        elif node.type == "FINDING":
            findings.append(node.display_text())
        elif node.type == "VALUE":
            values.append(node.display_text())

    evidences = [
        e.attrs["evidence"]
        for e in bundle.graph.edges
        if e.key in state.unlocked_edges
        and e.attrs.get("evidence")
        and bundle.graph.nodes[e.target].type not in {"DIAGNOSIS", "MEDICATION", "TREATMENT"}
    ]

    return {
        "patient": bundle.patient_label,
        "clinical_setting": context_items,
        "symptoms": symptoms,
        "history": history,
        "denied_or_negative": bundle.denied_items,
        "procedures_done": procedures,
        "findings": findings,
        "values": values,
        "evidences": list(dict.fromkeys(evidences)),
        "unremarkable_orders": list(state.ordered_decoys),
    }


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


def _best_match_score(guess: str, references: list[str]) -> float:
    g_toks = _tokens(guess)
    if not g_toks or not references:
        return 0.0
    best = 0.0
    g_low = guess.strip().lower()
    expanded_refs: list[str] = []
    for ref in references:
        expanded_refs.append(ref)
        stripped = re.sub(r"\([^)]*\)", "", ref).strip()
        if stripped and stripped != ref:
            expanded_refs.append(stripped)
    for ref in expanded_refs:
        r_low = ref.strip().lower()
        if not r_low:
            continue
        if r_low in g_low or g_low in r_low:
            best = max(best, 1.0)
            continue
        r_toks = _tokens(ref)
        if not r_toks:
            continue
        recall = len(g_toks & r_toks) / len(r_toks)
        jaccard = len(g_toks & r_toks) / len(g_toks | r_toks)
        best = max(best, 0.6 * recall + 0.4 * jaccard)
    return round(best, 3)


def submit_assessment(
    state: SimulationState,
    bundle: CaseBundle,
    diagnosis_guess: str,
    treatment_guess: str = "",
) -> dict[str, Any]:
    """Finalize the case, reveal the full graph, and compute evaluation metrics."""
    discovered_before = set(state.unlocked_nodes)

    dx_refs = [d.text for d in bundle.diagnoses]
    tx_refs = [t["text"] for t in bundle.treatments]

    dx_score = _best_match_score(diagnosis_guess, dx_refs)
    tx_score = _best_match_score(treatment_guess, tx_refs) if tx_refs else None

    if bundle.key_finding_ids:
        found_findings = len(discovered_before & bundle.key_finding_ids)
        findings_coverage = round(found_findings / len(bundle.key_finding_ids), 3)
    else:
        found_findings = 0
        findings_coverage = 1.0

    # Tag nodes for debrief visualization before unlocking everything
    dx_ids = {d.id for d in bundle.diagnoses}
    tx_ids = {t["node_id"] for t in bundle.treatments}
    statuses: dict[str, str] = {}
    for nid in bundle.graph.nodes:
        if nid in dx_ids:
            statuses[nid] = "target_diagnosis"
        elif nid in tx_ids:
            statuses[nid] = "target_treatment"
        elif nid in discovered_before:
            statuses[nid] = "discovered"
        else:
            statuses[nid] = "missed"

    state.node_statuses = statuses
    state.unlocked_nodes = set(bundle.graph.nodes.keys())
    state.unlocked_edges = {e.key for e in bundle.graph.edges}
    state.submitted = True

    assessment = {
        "diagnosis_guess": diagnosis_guess,
        "treatment_guess": treatment_guess,
        "diagnosis_refs": dx_refs,
        "treatment_refs": [
            f"{t['text']} ({', '.join(t['doses'])})" if t["doses"] else t["text"]
            for t in bundle.treatments
        ],
        "diagnosis_score": dx_score,
        "treatment_score": tx_score,
        "findings_discovered": found_findings,
        "findings_total": len(bundle.key_finding_ids),
        "findings_coverage": findings_coverage,
        "real_orders_count": len(state.ordered_real),
        "decoy_orders_count": len(state.ordered_decoys),
    }
    state.assessment = assessment
    return assessment
