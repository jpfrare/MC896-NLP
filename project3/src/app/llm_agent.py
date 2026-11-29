"""Grounded LLM wrapper with zero external SDKs and deterministic offline fallback.

Supports:
- offline: Deterministic template/keyword responder (safe for offline demos).
- openai: Any OpenAI-compatible Chat Completions endpoint (OpenAI, Ollama, Groq, OpenRouter).
- gemini: Google Gemini generateContent REST API.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

try:
    from .simulator import CaseBundle, match_symptom_candidates
except ImportError:
    from simulator import CaseBundle, match_symptom_candidates


def _extract_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                return f"HTTP {exc.code}: {err['message']}"
            if parsed.get("message"):
                return f"HTTP {exc.code}: {parsed['message']}"
    except Exception:
        pass
    return f"HTTP {exc.code}: {exc.reason}"


def _request_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    method: str = "POST",
    timeout: int = 60,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_extract_http_error(exc)) from exc


def _resolve_credentials(
    provider: str,
    model: str = "",
    api_key: str = "",
    base_url: str = "",
) -> tuple[str, str, str]:
    prov = (provider or "offline").strip().lower()
    if prov == "openai":
        key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        url_base = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
        chosen_model = (model or "gpt-4o-mini").strip()
        return key, url_base, chosen_model
    if prov == "gemini":
        key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        chosen_model = (model or "gemini-2.5-flash").strip()
        if chosen_model.startswith("models/"):
            chosen_model = chosen_model[len("models/"):]
        return key, "https://generativelanguage.googleapis.com/v1beta", chosen_model
    return "", "", "offline"


def list_available_models(
    provider: str,
    api_key: str = "",
    base_url: str = "",
) -> list[str]:
    """Query the provider for available chat/generation model names."""
    prov = (provider or "offline").strip().lower()
    key, url_base, _ = _resolve_credentials(prov, api_key=api_key, base_url=base_url)

    if prov == "gemini":
        if not key:
            raise ValueError("GEMINI_API_KEY is required.")
        qkey = urllib.parse.quote(key, safe="")
        data = _request_json(f"{url_base}/models?key={qkey}", method="GET", timeout=15)
        models = []
        for item in data.get("models", []):
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" in methods:
                name = str(item.get("name", ""))
                models.append(name[len("models/"):] if name.startswith("models/") else name)
        return sorted(dict.fromkeys(m for m in models if m))

    if prov == "openai":
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        data = _request_json(f"{url_base}/models", headers=headers, method="GET", timeout=15)
        return sorted(
            dict.fromkeys(str(item["id"]) for item in data.get("data", []) if item.get("id"))
        )

    return []


def _call_llm(
    system_prompt: str,
    user_prompt: str,
    provider: str,
    model: str = "",
    api_key: str = "",
    base_url: str = "",
    timeout: int = 60,
) -> str:
    prov = (provider or "offline").strip().lower()
    key, url_base, chosen_model = _resolve_credentials(prov, model=model, api_key=api_key, base_url=base_url)

    if prov == "openai":
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        res = _request_json(
            f"{url_base}/chat/completions",
            payload={
                "model": chosen_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            headers=headers,
            method="POST",
            timeout=timeout,
        )
        return res["choices"][0]["message"]["content"].strip()

    if prov == "gemini":
        if not key:
            raise ValueError("GEMINI_API_KEY is required for Gemini provider.")
        qmodel = urllib.parse.quote(chosen_model, safe="-._")
        qkey = urllib.parse.quote(key, safe="")
        url = f"{url_base}/models/{qmodel}:generateContent?key={qkey}"
        res = _request_json(
            url,
            payload={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.2},
            },
            method="POST",
            timeout=timeout,
        )
        return res["candidates"][0]["content"]["parts"][0]["text"].strip()

    raise ValueError(f"Unsupported online provider: {provider}")


def test_connection(
    provider: str,
    model: str = "",
    api_key: str = "",
    base_url: str = "",
) -> dict[str, Any]:
    """Verify API connectivity, credentials, and model availability before chatting."""
    prov = (provider or "offline").strip().lower()
    if prov == "offline":
        return {
            "ok": True,
            "status": "offline",
            "message": "Offline mode active (deterministic rules).",
            "model": "offline",
            "models": [],
        }

    key, url_base, chosen_model = _resolve_credentials(prov, model=model, api_key=api_key, base_url=base_url)
    if prov == "gemini" and not key:
        return {
            "ok": False,
            "status": "error",
            "message": "Missing Gemini API key (paste it or set GEMINI_API_KEY).",
            "model": chosen_model,
            "models": [],
        }
    if prov == "openai" and not key and "localhost" not in url_base and "127.0.0.1" not in url_base:
        return {
            "ok": False,
            "status": "error",
            "message": "Missing OpenAI API key (paste it or set OPENAI_API_KEY).",
            "model": chosen_model,
            "models": [],
        }

    discovered: list[str] = []
    try:
        discovered = list_available_models(prov, api_key=key, base_url=url_base)
    except (RuntimeError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        # Some OpenAI-compatible proxies disable GET /models, so only fail immediately for Gemini
        if prov == "gemini":
            return {
                "ok": False,
                "status": "error",
                "message": str(exc),
                "model": chosen_model,
                "models": [],
            }

    if discovered and chosen_model not in discovered:
        return {
            "ok": False,
            "status": "error",
            "message": f"Model '{chosen_model}' not available for this key. Pick one of the {len(discovered)} discovered models.",
            "model": chosen_model,
            "models": discovered,
        }

    try:
        _call_llm(
            "Reply with exactly: OK",
            "Ping",
            prov,
            model=chosen_model,
            api_key=key,
            base_url=url_base,
            timeout=45,
        )
        return {
            "ok": True,
            "status": "connected",
            "message": f"Connected to {chosen_model}",
            "model": chosen_model,
            "models": discovered,
        }
    except (TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "status": "error",
            "message": f"Timed out waiting for '{chosen_model}' ({exc}). Try again or pick another model from the dropdown.",
            "model": chosen_model,
            "models": discovered,
        }
    except (RuntimeError, urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
        return {
            "ok": False,
            "status": "error",
            "message": str(exc),
            "model": chosen_model,
            "models": discovered,
        }


def _offline_patient_reply(
    question: str,
    context: dict[str, Any],
    newly_revealed: list[str] | None = None,
) -> str:
    q = question.lower()
    if any(w in q for w in ("diagnosis", "what do i have", "disease", "condition is it")):
        return "I'm not sure what condition I have, doctor—that's why I came to see you."

    if newly_revealed:
        extra = ""
        if context["denied_or_negative"] and any(w in q for w in ("no", "any", "bleed", "pain", "period", "tender", "fever")):
            extra = f" Also, I haven't had {', '.join(context['denied_or_negative'])}."
        return f"Yes—now that you ask, I've also noticed: {', '.join(newly_revealed)}.{extra}"

    if any(w in q for w in ("who are you", "age", "old", "gender", "sex")):
        return f"I'm a {context['patient']}."

    if any(w in q for w in ("deny", "denied", "fever", "nausea", "vomit", "pain", "symptom", "feel", "complain", "period", "bleed", "tender")):
        parts = []
        if context["symptoms"]:
            parts.append(f"So far I've mentioned: {', '.join(context['symptoms'])}.")
        if context["denied_or_negative"]:
            parts.append(f"I haven't had: {', '.join(context['denied_or_negative'])}.")
        if parts:
            return " ".join(parts)

    if any(w in q for w in ("test", "exam", "lab", "scan", "result", "value", "finding", "show")):
        if context["findings"] or context["values"]:
            items = context["findings"] + context["values"]
            return f"So far, the completed workup showed: {', '.join(items)}."
        return "We haven't run any tests yet—try ordering a procedure from the workup menu."

    # Generic token check against unlocked facts
    q_words = set(re.findall(r"[a-z0-9]+", q))
    all_facts = context["symptoms"] + context["findings"] + context["values"] + context["evidences"]
    hits = [f for f in all_facts if len(q_words & set(re.findall(r"[a-z0-9]+", f.lower()))) >= 1]
    if hits:
        return f"From what's known so far: {'; '.join(hits[:3])}."

    if context["symptoms"]:
        return (
            f"Right now my known symptoms are: {', '.join(context['symptoms'])}. "
            "(Tip: ask about specific other symptoms, vitals, or order a procedure in the workup panel.)"
        )
    return "I don't have more details on that in my chart right now."


def _parse_patient_json(raw_text: str, allowed_ids: set[str]) -> tuple[str, list[str]] | None:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    if not candidate.startswith("{"):
        brace = re.search(r"\{.*\}", candidate, re.DOTALL)
        if not brace:
            return None
        candidate = brace.group(0)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or "reply" not in parsed:
        return None
    ids = [
        str(sid)
        for sid in (parsed.get("reveal_symptom_ids") or [])
        if str(sid) in allowed_ids
    ]
    return str(parsed["reply"]).strip(), list(dict.fromkeys(ids))


def answer_patient_question(
    question: str,
    unlocked_context: dict[str, Any],
    hidden_symptoms: list[dict[str, str]] | None = None,
    provider: str = "offline",
    model: str = "",
    api_key: str = "",
    base_url: str = "",
) -> tuple[str, list[str]]:
    """Answer a student's question in-character and return (reply, revealed_symptom_ids)."""
    hidden = hidden_symptoms or []
    allowed_ids = {item["id"] for item in hidden}
    text_by_id = {item["id"]: item["text"] for item in hidden}

    if provider == "offline":
        revealed_ids = match_symptom_candidates(question, hidden)
        newly_revealed = [text_by_id[sid] for sid in revealed_ids if sid in text_by_id]
        return _offline_patient_reply(question, unlocked_context, newly_revealed=newly_revealed), revealed_ids

    system_prompt = (
        "You are a virtual clinical patient interacting with a medical student.\n"
        "STRICT RULES:\n"
        "1. Answer in first person, concisely and naturally.\n"
        "2. Base your answer ONLY on 'unlocked_facts' and (when directly asked) 'hidden_symptoms_available_on_interview'.\n"
        "3. If the student asks about specific symptoms/signs/vitals matching any item in 'hidden_symptoms_available_on_interview', "
        "OR asks a general review-of-systems / 'any other symptoms?' question, include the matching ID(s) in "
        "'reveal_symptom_ids' and describe them naturally in 'reply'.\n"
        "4. Do NOT reveal hidden symptoms if the student only asked about unrelated lab tests or imaging.\n"
        "5. NEVER mention, hint at, or speculate about a diagnosis.\n"
        "6. NEVER invent lab values, imaging results, or symptoms not present in the provided JSON.\n"
        '7. Return ONLY valid JSON in the exact shape: {"reply": "...", "reveal_symptom_ids": ["..."]}.'
    )
    user_payload = {
        "unlocked_facts": unlocked_context,
        "hidden_symptoms_available_on_interview": hidden,
        "student_question": question,
    }
    user_prompt = json.dumps(user_payload, ensure_ascii=False, indent=2)
    try:
        raw = _call_llm(system_prompt, user_prompt, provider, model=model, api_key=api_key, base_url=base_url)
        parsed = _parse_patient_json(raw, allowed_ids)
        if parsed is not None:
            return parsed
        # Graceful fallback if a model didn't output JSON
        revealed_ids = match_symptom_candidates(question, hidden)
        return raw, revealed_ids
    except (RuntimeError, urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, ValueError) as exc:
        revealed_ids = match_symptom_candidates(question, hidden)
        newly_revealed = [text_by_id[sid] for sid in revealed_ids if sid in text_by_id]
        fallback = _offline_patient_reply(question, unlocked_context, newly_revealed=newly_revealed)
        return f"{fallback}\n\n*(Fallback used — LLM call failed: {exc})*", revealed_ids


def _offline_preceptor_feedback(assessment: dict[str, Any], bundle: CaseBundle) -> str:
    dx_score = assessment["diagnosis_score"]
    verdict = "Strong diagnostic match!" if dx_score >= 0.7 else (
        "Partially aligned diagnosis." if dx_score >= 0.35 else "Your diagnosis missed the primary condition."
    )
    lines = [
        f"**{verdict}**",
        f"- **Reference diagnosis:** {', '.join(assessment['diagnosis_refs']) or 'Not annotated'}",
        f"- **Reference treatment:** {', '.join(assessment['treatment_refs']) or 'Not annotated'}",
        f"- **Workup coverage:** {assessment['findings_discovered']}/{assessment['findings_total']} key findings uncovered "
        f"({assessment['decoy_orders_count']} unnecessary decoy test(s)).",
    ]
    missed_procs = [
        label for label, entry in bundle.procedures_by_label.items() if entry.finding_ids
    ]
    if assessment["findings_discovered"] < assessment["findings_total"] and missed_procs:
        lines.append(f"- **Key case procedures:** {', '.join(missed_procs[:5])}")
    return "\n".join(lines)


def generate_preceptor_feedback(
    diagnosis_guess: str,
    treatment_guess: str,
    assessment: dict[str, Any],
    bundle: CaseBundle,
    provider: str = "offline",
    model: str = "",
    api_key: str = "",
    base_url: str = "",
) -> str:
    """Generate clinical educator debrief grounded in the case knowledge graph."""
    if provider == "offline":
        return _offline_preceptor_feedback(assessment, bundle)

    system_prompt = (
        "You are a supportive clinical preceptor debriefing a medical student after a virtual patient case. "
        "Be concise (3-5 bullet points/sentences). Compare the student's diagnosis and treatment against the "
        "ground-truth KG facts and mention any critical missed procedures or findings."
    )
    payload = {
        "patient": bundle.patient_label,
        "student_diagnosis": diagnosis_guess,
        "student_treatment": treatment_guess,
        "assessment": assessment,
        "procedures": {
            label: [bundle.graph.nodes[fid].display_text() for fid in entry.finding_ids]
            for label, entry in bundle.procedures_by_label.items()
        },
    }
    try:
        return _call_llm(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
    except (RuntimeError, urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, ValueError) as exc:
        return f"{_offline_preceptor_feedback(assessment, bundle)}\n\n*(Offline debrief — LLM error: {exc})*"
