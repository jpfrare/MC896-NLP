"""Consolidate fine-grained MACCROBAT extractions into compact clinical KGs.

Only runs when a graph contains MACCROBAT raw types/relations; mock_cases.json
and gold_v2 graphs pass through untouched.
"""

from __future__ import annotations

from collections import defaultdict
import re

try:
    from .models import CaseGraph, KGEdge, KGNode
except ImportError:
    from models import CaseGraph, KGEdge, KGNode

_MACCROBAT_RAW_TYPES = {
    "SIGN_SYMPTOM",
    "DIAGNOSTIC_PROCEDURE",
    "THERAPEUTIC_PROCEDURE",
    "DISEASE_DISORDER",
    "BIOLOGICAL_STRUCTURE",
    "DETAILED_DESCRIPTION",
    "CLINICAL_EVENT",
    "LAB_VALUE",
    "COREFERENCE",
}

_FOLDABLE_RAW_TYPES = {
    "BIOLOGICAL_STRUCTURE",
    "DETAILED_DESCRIPTION",
    "LAB_VALUE",
    "DOSAGE",
    "SEVERITY",
    "DURATION",
    "FREQUENCY",
    "QUANTITATIVE_CONCEPT",
    "QUALITATIVE_CONCEPT",
    "DISTANCE",
    "VOLUME",
    "MASS",
    "HEIGHT",
    "WEIGHT",
    "AREA",
    "ADMINISTRATION",
    "SHAPE",
    "COLOR",
    "TEXTURE",
    "DATE",
    "TIME",
    "LENS_POWER",
}

_DURATION_RAW_TYPES = {"DURATION", "FREQUENCY"}
_VALUE_RAW_TYPES = {
    "LAB_VALUE", "DOSAGE", "DISTANCE", "VOLUME", "MASS",
    "HEIGHT", "WEIGHT", "AREA", "QUANTITATIVE_CONCEPT", "LENS_POWER",
}

_STOP_CONTEXT_RAW_TYPES = {
    "CLINICAL_EVENT",
    "NONBIOLOGICAL_LOCATION",
    "DATE",
    "TIME",
    "ACTIVITY",
    "OUTCOME",
    "OTHER_EVENT",
    "OTHER_ENTITY",
    "NONBIOLOGICAL_SUBJECT",
    "FAMILY",
    "COREFERENCE",
}

_TYPE_PRIORITY = {
    "PATIENT": 9,
    "DIAGNOSIS": 8,
    "TREATMENT": 7,
    "MEDICATION": 6,
    "PROCEDURE": 5,
    "FINDING": 4,
    "SYMPTOM": 3,
    "HISTORY": 2,
    "VALUE": 1,
    "CONTEXT": 0,
}

_PATIENT_PART_ORDER = {
    "AGE": 0,
    "SEX": 1,
    "PERSONAL_BACKGROUND": 2,
    "OCCUPATION": 3,
    "SUBJECT": 4,
    "PATIENT": 5,
}

_PATIENT_STOPWORDS = {
    "patient", "the patient", "he", "she", "they", "parents", "mother",
    "husband", "sister", "next of kin", "family member", "younger siblings",
    "children", "outside surgeon", "assigned staff nurse", "control",
}

# Signs/findings that belong under FINDING (exam/imaging/lab/intraop), not patient SYMPTOM
_FINDING_PATTERNS = re.compile(
    r"\b("
    r"lesion|lesions|mass|masses|cyst|nodule|tumor|pseudomass|polyp|"
    r"compressing|compression|narrowing|stricture|dilatation|dilation|"
    r"thickening|opacit|infiltrate|effusion|calcif|abscess|granuloma|"
    r"necrosis|mucin|staple line|abnormalit|echotexture|vegetation|"
    r"hypertrophy|repolarization|enlargement|enlarged|fibrotic|adherent|"
    r"shunt|hemorrhage|bleeding|leak|permeability|fluid|distension|"
    r"air|shadow|diverticulum|lines|bifurcation|rupture|myofilaments|"
    r"mitochondria|eosinophils|mitosis|atypia|sinus rhythm|block|"
    r"microocclusion|hypermetabolic|hypercellular|bruit|pulsating|"
    r"organomegaly|murmur|rhonchial|crepitus|sclerosed|melanotic|"
    r"barrier dysfunction|conduction block|area reduction|antibodies|"
    r"leucocytosis|hypocomplementemia|anemia|tachycardia|hypotension"
    r")\b",
    re.I,
)

# Post-treatment / follow-up phrases that MACCROBAT labels as Sign_symptom
_OUTCOME_NOISE = re.compile(
    r"\b("
    r"doing well|complete resolution|resolution|return to regular|"
    r"well-tolerated|improvement|clinically significant improvement|"
    r"recurrence|no symptoms|asymptomatic|healthy|recovery|complications|"
    r"could take feeds|sedated|awake|sedation"
    r")\b",
    re.I,
)

# Generic surgical micro-steps to prune when a concrete surgical procedure exists
_GENERIC_TREATMENT_STEPS = {
    "mobilised", "mobilisation", "fully mobilised", "dissected", "removed",
    "closed", "incised", "drained", "excised", "patched", "sewn", "inserted",
    "treated", "management", "intervention", "treatment", "surgery", "procedure",
}


def is_maccrobat_graph(graph: CaseGraph) -> bool:
    """Return True if the graph came from a MACCROBAT-style schema."""
    if any(str(n.attrs.get("raw_type", "")).upper() in _MACCROBAT_RAW_TYPES for n in graph.nodes.values()):
        return True
    if any(e.relation in {"MODIFY", "IDENTICAL"} for e in graph.edges):
        return True
    return False


def _node_order(nid: str) -> int:
    m = re.search(r"(\d+)$", nid)
    return int(m.group(1)) if m else 10**6


def _raw_type(node: KGNode) -> str:
    return str(node.attrs.get("raw_type") or node.type).upper()


def _is_foldable(node: KGNode) -> bool:
    return node.type in {"CONTEXT", "VALUE"} or _raw_type(node) in _FOLDABLE_RAW_TYPES


def _append_unique(lst: list[str], items: list[str]) -> None:
    seen = {x.lower() for x in lst}
    for item in items:
        clean = item.strip()
        if clean and clean.lower() not in seen:
            lst.append(clean)
            seen.add(clean.lower())


def consolidate_maccrobat_graph(graph: CaseGraph) -> CaseGraph:
    """Collapse MACCROBAT linguistic spans into a clean simulator-ready CaseGraph."""
    if not graph.nodes:
        return graph

    nodes: dict[str, KGNode] = {
        nid: KGNode(id=n.id, type=n.type, text=n.text, attrs=dict(n.attrs))
        for nid, n in graph.nodes.items()
    }
    edges: list[KGEdge] = list(graph.edges)

    # 1. Collapse PATIENT nodes into a single canonical node (dropping non-patient subjects)
    patient_nodes = [
        n for n in nodes.values()
        if n.type == "PATIENT" and n.text.strip().lower() not in _PATIENT_STOPWORDS
    ]
    all_patient_ids = {n.id for n in nodes.values() if n.type == "PATIENT"}
    patient_id: str | None = None
    remap: dict[str, str] = {}

    if patient_nodes:
        ordered_p = sorted(
            patient_nodes,
            key=lambda n: (_PATIENT_PART_ORDER.get(_raw_type(n), 9), _node_order(n.id)),
        )
        parts: list[str] = []
        for p in ordered_p:
            if p.text.lower() not in {x.lower() for x in parts}:
                parts.append(p.text)
        patient_id = ordered_p[0].id
        nodes[patient_id] = KGNode(id=patient_id, type="PATIENT", text=" ".join(parts), attrs={})
        for pid in all_patient_ids:
            if pid != patient_id:
                remap[pid] = patient_id
                nodes.pop(pid, None)
    elif all_patient_ids:
        # Only stopword subjects existed; drop them and let metadata format the patient
        for pid in all_patient_ids:
            nodes.pop(pid, None)

    def resolve(nid: str) -> str:
        seen = set()
        while nid in remap and nid not in seen:
            seen.add(nid)
            nid = remap[nid]
        return nid

    # 2. Merge safe IDENTICAL coreferences (never merge across incompatible clinical classes)
    for e in edges:
        if e.relation != "IDENTICAL":
            continue
        s, t = resolve(e.source), resolve(e.target)
        if s == t or s not in nodes or t not in nodes:
            continue
        ns, nt = nodes[s], nodes[t]
        compatible = (ns.type == nt.type) or (
            (_raw_type(ns) == "COREFERENCE" and nt.type != "PROCEDURE")
            or (_raw_type(nt) == "COREFERENCE" and ns.type != "PROCEDURE")
        )
        if not compatible:
            continue
        # Keep higher-priority type, then longer text
        s_score = (_TYPE_PRIORITY.get(ns.type, 0), len(ns.text))
        t_score = (_TYPE_PRIORITY.get(nt.type, 0), len(nt.text))
        canon, victim = (s, t) if s_score >= t_score else (t, s)
        aliases = nodes[canon].attrs.setdefault("aliases", [])
        if nodes[victim].text.lower() != nodes[canon].text.lower():
            _append_unique(aliases, [nodes[victim].text])
        og = nodes[canon].attrs.setdefault("overlap_groups", [])
        for g in nodes[victim].attrs.get("overlap_groups", []):
            if g not in og:
                og.append(g)
        remap[victim] = canon
        nodes.pop(victim, None)

    # Rewire edges after patient + coreference merges
    rewired: list[KGEdge] = []
    for e in edges:
        if e.relation == "IDENTICAL":
            continue
        s, t = resolve(e.source), resolve(e.target)
        if s == t or s not in nodes or t not in nodes:
            continue
        rewired.append(KGEdge(source=s, target=t, relation=e.relation, attrs=dict(e.attrs)))

    # 3. Convert duration AFTER/BEFORE leaks into MODIFY (e.g., "3-day" --AFTER--> "pain")
    modify_edges: list[tuple[str, str]] = []
    other_edges: list[KGEdge] = []
    mod_targets_by_src: dict[str, set[str]] = defaultdict(set)

    for e in rewired:
        if e.relation == "MODIFY":
            modify_edges.append((e.source, e.target))
            mod_targets_by_src[e.source].add(e.target)
        elif (
            e.relation in {"AFTER", "BEFORE"}
            and _raw_type(nodes[e.source]) in _DURATION_RAW_TYPES
            and nodes[e.target].type in {"SYMPTOM", "FINDING", "DIAGNOSIS", "HISTORY", "TREATMENT", "MEDICATION"}
        ):
            modify_edges.append((e.source, e.target))
            mod_targets_by_src[e.source].add(e.target)
        else:
            other_edges.append(e)

    # Break 2-cycles in MODIFY edges (keep higher-priority node as target)
    clean_mod_edges: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for s, t in modify_edges:
        if s == t or (s, t) in seen_pairs:
            continue
        if s in mod_targets_by_src[t]:
            # 2-cycle: break deterministically by (priority, node order)
            s_key = (_TYPE_PRIORITY.get(nodes[s].type, 0), _node_order(s))
            t_key = (_TYPE_PRIORITY.get(nodes[t].type, 0), _node_order(t))
            if s_key > t_key:
                continue
        seen_pairs.add((s, t))
        clean_mod_edges.append((s, t))

    # 4. Iteratively fold leaf MODIFY nodes bottom-up (handles N7->N6->N5->N4->N8 chains)
    absorbed: set[str] = set()
    active_mods = list(clean_mod_edges)

    for _ in range(8):
        in_deg: dict[str, int] = defaultdict(int)
        for s, t in active_mods:
            if s not in absorbed and t not in absorbed:
                in_deg[t] += 1

        folded_any = False
        next_mods: list[tuple[str, str]] = []
        for s, t in active_mods:
            if s in absorbed or t in absorbed:
                continue
            src, tgt = nodes[s], nodes[t]
            if _is_foldable(src) and in_deg[s] == 0:
                src_rt = _raw_type(src)
                # Propagate any already-folded modifiers/values/duration from src to tgt
                if src_rt in _DURATION_RAW_TYPES:
                    if not tgt.attrs.get("duration"):
                        tgt.attrs["duration"] = src.text
                    else:
                        _append_unique(tgt.attrs.setdefault("modifiers", []), [src.text])
                elif src_rt in _VALUE_RAW_TYPES or src.type == "VALUE":
                    _append_unique(tgt.attrs.setdefault("values", []), [src.text])
                else:
                    _append_unique(tgt.attrs.setdefault("modifiers", []), [src.text])

                if src.attrs.get("modifiers"):
                    _append_unique(tgt.attrs.setdefault("modifiers", []), src.attrs["modifiers"])
                if src.attrs.get("values"):
                    _append_unique(tgt.attrs.setdefault("values", []), src.attrs["values"])
                if src.attrs.get("duration") and not tgt.attrs.get("duration"):
                    tgt.attrs["duration"] = src.attrs["duration"]

                absorbed.add(s)
                folded_any = True
            else:
                next_mods.append((s, t))
        active_mods = next_mods
        if not folded_any:
            break

    # Final pass: fold any remaining single-hop foldable MODIFY nodes (breaks remaining multi-cycles)
    for s, t in active_mods:
        if s in absorbed or t in absorbed:
            continue
        src, tgt = nodes[s], nodes[t]
        if _is_foldable(src) and not _is_foldable(tgt):
            bucket = "values" if (src.type == "VALUE" or _raw_type(src) in _VALUE_RAW_TYPES) else "modifiers"
            _append_unique(tgt.attrs.setdefault(bucket, []), [src.text])
            absorbed.add(s)

    for nid in absorbed:
        nodes.pop(nid, None)

    # 5. Drop scaffolding CONTEXT / orphan VALUE nodes and post-op outcome pseudo-symptoms
    for nid in list(nodes.keys()):
        n = nodes[nid]
        rt = _raw_type(n)
        if n.type in {"CONTEXT", "VALUE"} or rt in _STOP_CONTEXT_RAW_TYPES:
            nodes.pop(nid, None)
        elif n.type == "SYMPTOM" and _OUTCOME_NOISE.search(n.text):
            nodes.pop(nid, None)

    # 6. Reclassify exam/imaging/intraop Sign_symptoms into FINDING
    proc_ids = [nid for nid, n in nodes.items() if n.type == "PROCEDURE"]
    first_proc_order = min((_node_order(pid) for pid in proc_ids), default=10**6)

    # Map overlap_group -> list of node ids still present
    groups: dict[int, list[str]] = defaultdict(list)
    for nid, n in nodes.items():
        for g in n.attrs.get("overlap_groups", []):
            groups[g].append(nid)

    proc_overlap_groups = {
        g for g, members in groups.items()
        if any(nodes[m].type in {"PROCEDURE", "TREATMENT"} for m in members)
    }

    for nid, n in nodes.items():
        if n.type != "SYMPTOM":
            continue
        in_proc_group = any(g in proc_overlap_groups for g in n.attrs.get("overlap_groups", []))
        after_first_proc = _node_order(nid) > first_proc_order
        has_measurement = bool(n.attrs.get("values"))
        looks_like_finding = bool(_FINDING_PATTERNS.search(n.text))
        if looks_like_finding or in_proc_group or (after_first_proc and has_measurement) or after_first_proc:
            # Keep negated presentation complaints before first exam as SYMPTOM;
            # post-exam signs/lesions become FINDING.
            if _node_order(nid) < first_proc_order and not looks_like_finding:
                continue
            n.type = "FINDING"

    # 7. Prune generic intraoperative verb TREATMENTs if concrete treatments exist
    treatment_nodes = [n for n in nodes.values() if n.type == "TREATMENT"]
    concrete_treatments = [n for n in treatment_nodes if n.text.lower().strip() not in _GENERIC_TREATMENT_STEPS]
    if concrete_treatments:
        for n in treatment_nodes:
            if n.text.lower().strip() in _GENERIC_TREATMENT_STEPS:
                nodes.pop(n.id, None)

    # 8. Deduplicate repeated nodes (fixes BioMistral repetition loops & repeated mentions)
    dedup_key_to_id: dict[tuple[str, str, str], str] = {}
    dedup_remap: dict[str, str] = {}
    ordered_ids = sorted(nodes.keys(), key=_node_order)
    for nid in ordered_ids:
        n = nodes[nid]
        pol = str(n.attrs.get("polarity", "")).upper()
        key = (n.type, n.text.lower().strip(), pol)
        if key in dedup_key_to_id:
            canon = dedup_key_to_id[key]
            cn = nodes[canon]
            if n.attrs.get("modifiers"):
                _append_unique(cn.attrs.setdefault("modifiers", []), n.attrs["modifiers"])
            if n.attrs.get("values"):
                _append_unique(cn.attrs.setdefault("values", []), n.attrs["values"])
            if n.attrs.get("duration") and not cn.attrs.get("duration"):
                cn.attrs["duration"] = n.attrs["duration"]
            og = cn.attrs.setdefault("overlap_groups", [])
            for g in n.attrs.get("overlap_groups", []):
                if g not in og:
                    og.append(g)
            dedup_remap[nid] = canon
            nodes.pop(nid, None)
        else:
            dedup_key_to_id[key] = nid

    # Rebuild overlap groups after deduplication
    groups.clear()
    for nid, n in nodes.items():
        for g in n.attrs.get("overlap_groups", []):
            groups[g].append(nid)

    # 9. Synthesize clean clinical edges (HAS_SYMPTOM, UNDERWENT_PROCEDURE, SUPPORTS, TREATED_BY)
    final_edges: list[KGEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(src: str, tgt: str, rel: str, attrs: dict | None = None) -> None:
        if src == tgt or src not in nodes or tgt not in nodes:
            return
        k = (src, tgt, rel)
        if k not in seen_edges:
            seen_edges.add(k)
            final_edges.append(KGEdge(source=src, target=tgt, relation=rel, attrs=attrs or {}))

    # Keep SUB_PROCEDURE edges (rewired)
    for e in other_edges:
        if e.relation == "SUB_PROCEDURE":
            s = dedup_remap.get(e.source, e.source)
            t = dedup_remap.get(e.target, e.target)
            add_edge(s, t, "SUB_PROCEDURE", dict(e.attrs))

    # Connect PATIENT -> SYMPTOM / HISTORY / PROCEDURE
    if patient_id and patient_id in nodes:
        for nid in sorted(nodes.keys(), key=_node_order):
            n = nodes[nid]
            if n.type == "SYMPTOM" and str(n.attrs.get("polarity", "")).upper() != "NEG":
                add_edge(patient_id, nid, "HAS_SYMPTOM")
            elif n.type == "HISTORY" and str(n.attrs.get("polarity", "")).upper() != "NEG":
                add_edge(patient_id, nid, "HAS_SYMPTOM")
            elif n.type == "PROCEDURE":
                add_edge(patient_id, nid, "UNDERWENT_PROCEDURE")

    # Link PROCEDURE -> FINDING via overlap_groups first
    linked_findings: set[str] = set()
    for members in groups.values():
        g_procs = [m for m in members if m in nodes and nodes[m].type == "PROCEDURE"]
        g_findings = [m for m in members if m in nodes and nodes[m].type == "FINDING"]
        if g_procs and g_findings:
            primary_proc = min(g_procs, key=_node_order)
            for fid in g_findings:
                add_edge(primary_proc, fid, "SUPPORTS")
                linked_findings.add(fid)

    # Fallback: link remaining unlinked FINDINGs to the nearest preceding PROCEDURE
    sorted_procs = sorted([nid for nid, n in nodes.items() if n.type == "PROCEDURE"], key=_node_order)
    for fid in sorted(nodes.keys(), key=_node_order):
        if nodes[fid].type != "FINDING" or fid in linked_findings:
            continue
        f_ord = _node_order(fid)
        preceding = [pid for pid in sorted_procs if _node_order(pid) < f_ord]
        if preceding:
            add_edge(preceding[-1], fid, "SUPPORTS")
            linked_findings.add(fid)

    # Link FINDING/PROCEDURE -> positive DIAGNOSIS (via overlap_groups or preceding findings)
    pos_diagnoses = [
        nid for nid, n in nodes.items()
        if n.type == "DIAGNOSIS" and str(n.attrs.get("polarity", "")).upper() != "NEG"
    ]
    for dx_id in pos_diagnoses:
        dx_groups = nodes[dx_id].attrs.get("overlap_groups", [])
        linked_dx = False
        for g in dx_groups:
            for m in groups.get(g, []):
                if m in nodes and nodes[m].type in {"FINDING", "PROCEDURE"}:
                    add_edge(m, dx_id, "SUPPORTS")
                    linked_dx = True
        if not linked_dx:
            dx_ord = _node_order(dx_id)
            prev_findings = [
                fid for fid in sorted(linked_findings, key=_node_order)
                if _node_order(fid) < dx_ord
            ]
            if prev_findings:
                add_edge(prev_findings[-1], dx_id, "SUPPORTS")

    # Link primary positive DIAGNOSIS -> TREATMENT / MEDICATION
    if pos_diagnoses:
        primary_dx = max(pos_diagnoses, key=_node_order)
        for nid, n in nodes.items():
            if n.type in {"TREATMENT", "MEDICATION"} and str(n.attrs.get("polarity", "")).upper() != "NEG":
                add_edge(primary_dx, nid, "TREATED_BY")

    return CaseGraph(
        case_id=graph.case_id,
        nodes=nodes,
        edges=final_edges,
        metadata=dict(graph.metadata),
    )