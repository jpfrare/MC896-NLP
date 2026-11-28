"""Unit tests for the Virtual Patient Simulator core (format-agnostic loader, simulator, LLM, viz)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import llm_agent
import loader
import simulator
import viz


class VirtualPatientTests(unittest.TestCase):
    def test_load_mock_cases_and_metadata_join(self):
        graphs = loader.load_graphs_from_path(loader.MOCK_CASES_PATH)
        self.assertEqual(len(graphs), 3)
        for cid, g in graphs.items():
            self.assertTrue(g.is_playable(), f"{cid} should be playable")
            self.assertTrue(g.metadata.get("title"), f"{cid} should join metadata title")
            self.assertEqual(g.metadata.get("split"), "dev")

    def test_load_arbitrary_csv_format_preserves_extra_attrs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with (tmp_path / "nodes.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["case_id", "node_id", "type", "text", "custom_conf"])
                w.writeheader()
                w.writerows([
                    {"case_id": "C1", "node_id": "n1", "type": "PATIENT", "text": "30yo man", "custom_conf": "0.99"},
                    {"case_id": "C1", "node_id": "n2", "type": "SYMPTOM", "text": "fever", "custom_conf": "0.95"},
                    {"case_id": "C1", "node_id": "n3", "type": "PROCEDURE", "text": "blood culture", "custom_conf": "0.9"},
                    {"case_id": "C1", "node_id": "n4", "type": "FINDING", "text": "bacteremia", "custom_conf": "0.88"},
                    {"case_id": "C1", "node_id": "n5", "type": "DIAGNOSIS", "text": "sepsis", "custom_conf": "0.92"},
                ])
            with (tmp_path / "edges.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["case_id", "source_id", "target_id", "relation", "notes"])
                w.writeheader()
                w.writerows([
                    {"case_id": "C1", "source_id": "n1", "target_id": "n2", "relation": "HAS_SYMPTOM", "notes": "s1"},
                    {"case_id": "C1", "source_id": "n1", "target_id": "n3", "relation": "UNDERWENT_PROCEDURE", "notes": ""},
                    {"case_id": "C1", "source_id": "n3", "target_id": "n4", "relation": "SUPPORTS", "notes": "pos"},
                    {"case_id": "C1", "source_id": "n4", "target_id": "n5", "relation": "SUPPORTS", "notes": ""},
                ])

            graphs = loader.load_from_csv_folder(tmp_path, meta_by_case={})
            self.assertIn("C1", graphs)
            self.assertTrue(graphs["C1"].is_playable())
            self.assertEqual(graphs["C1"].nodes["n2"].attrs["custom_conf"], "0.95")
            self.assertEqual(graphs["C1"].edges[0].attrs["notes"], "s1")

    def test_load_gold_v2_style_json(self):
        sample = {
            "case_id": "CUSTOM_01",
            "text": "A 50-year-old woman had cough.",
            "entities": [
                {"id": "T1", "type": "PATIENT", "text": "50-year-old woman"},
                {"id": "T2", "type": "SYMPTOM", "text": "cough"},
                {"id": "T3", "type": "PROCEDURE", "text": "chest X-ray"},
                {"id": "T4", "type": "FINDING", "text": "pulmonary infiltrate"},
                {"id": "T5", "type": "DIAGNOSIS", "text": "pneumonia"},
            ],
            "relations": [
                {"source": "T1", "target": "T2", "type": "HAS_SYMPTOM"},
                {"source": "T1", "target": "T3", "type": "UNDERWENT_PROCEDURE"},
                {"source": "T3", "target": "T4", "type": "SUPPORTS"},
                {"source": "T4", "target": "T5", "type": "SUPPORTS"},
            ],
        }
        graphs = loader.load_from_json_payload(sample)
        self.assertTrue(graphs["CUSTOM_01"].is_playable())

    def test_simulation_progressive_reveal_and_no_diagnosis_leak(self):
        graphs = loader.load_graphs_from_path(loader.MOCK_CASES_PATH)
        bundle = simulator.build_case_bundle(graphs["PMC11783470_01"], all_graphs=graphs)
        state = simulator.start_simulation(bundle)

        # Diagnosis, findings & secondary symptom (n3: pallor) start locked;
        # chief complaint (n2) is unlocked; negated menorrhagia stays in denied_items
        self.assertIn("n2", state.unlocked_nodes)
        self.assertNotIn("n3", state.unlocked_nodes)
        self.assertNotIn("n20", state.unlocked_nodes)
        self.assertNotIn("n14", state.unlocked_nodes)
        self.assertIn("menorrhagia", bundle.denied_items)

        ctx = simulator.get_unlocked_context(state, bundle)
        ctx_text = json.dumps(ctx).lower()
        self.assertNotIn("oxyntic gland adenoma", ctx_text)
        self.assertNotIn("conjunctival pallor", ctx_text)

        # Interviewing about looking pale unlocks hidden symptom n3
        locked_syms = simulator.get_locked_symptoms(state, bundle)
        reply_pallor, revealed = llm_agent.answer_patient_question(
            "Do you look pale or have any other symptoms?",
            ctx,
            hidden_symptoms=locked_syms,
            provider="offline",
        )
        self.assertIn("n3", revealed)
        unlocked_names = simulator.unlock_symptoms(state, bundle, revealed)
        self.assertIn("mild conjunctival pallor", unlocked_names)
        self.assertIn("n3", state.unlocked_nodes)
        self.assertIn("pallor", reply_pallor.lower())

        # Ordering EGD unlocks fundic lesion (n14) + value (n15) but NOT diagnosis (n20)
        res = simulator.order_procedure(state, bundle, "Esophagogastroduodenoscopy (EGD)")
        self.assertEqual(res["status"], "found")
        self.assertIn("n14", state.unlocked_nodes)
        self.assertIn("n15", state.unlocked_nodes)
        self.assertNotIn("n20", state.unlocked_nodes)

        # Ordering a decoy increments decoy counter and changes no unlocked nodes
        decoy_label = bundle.decoy_procedures[0]
        before = set(state.unlocked_nodes)
        decoy_res = simulator.order_procedure(state, bundle, decoy_label)
        self.assertEqual(decoy_res["status"], "decoy")
        self.assertEqual(state.unlocked_nodes, before)

        # Offline patient chat should refuse to reveal diagnosis
        reply, _ = llm_agent.answer_patient_question(
            "What is my diagnosis?",
            simulator.get_unlocked_context(state, bundle),
            hidden_symptoms=simulator.get_locked_symptoms(state, bundle),
            provider="offline",
        )
        self.assertNotIn("oxyntic", reply.lower())

        # Submitting unlocks everything and generates valid HTML graph
        assess = simulator.submit_assessment(
            state, bundle, "Oxyntic gland adenoma", "Endoscopic resection"
        )
        self.assertGreaterEqual(assess["diagnosis_score"], 0.9)
        self.assertEqual(len(state.unlocked_nodes), len(bundle.graph.nodes))

        html_out = viz.render_graph_html(
            bundle.graph,
            unlocked_ids=state.unlocked_nodes,
            node_statuses=state.node_statuses,
            reveal_all=True,
        )
        self.assertIn("Oxyntic gland adenoma", html_out)
        self.assertIn("<svg", html_out)

    def test_cases_with_medications_and_minimal_attrs(self):
        graphs = loader.load_graphs_from_path(loader.MOCK_CASES_PATH)

        # Case with MEDICATION + TREATED_BY
        sepsis_bundle = simulator.build_case_bundle(graphs["PMC11723754_01"], all_graphs=graphs)
        sepsis_state = simulator.start_simulation(sepsis_bundle)
        self.assertTrue(sepsis_bundle.treatments)
        assess = simulator.submit_assessment(
            sepsis_state, sepsis_bundle, "Septicemia with septic shock", "Noradrenaline and antibiotics"
        )
        self.assertIsNotNone(assess["treatment_score"])
        self.assertGreater(assess["treatment_score"], 0.3)
        fb = llm_agent.generate_preceptor_feedback(
            "Septicemia with septic shock", "Noradrenaline", assess, sepsis_bundle, provider="offline"
        )
        self.assertIn("Septicemia with septic shock", fb)

        # Case with minimal attrs (no evidence/cui/value nodes)
        skull_bundle = simulator.build_case_bundle(graphs["PMC4310058_01"], all_graphs=graphs)
        skull_state = simulator.start_simulation(skull_bundle)
        res = simulator.order_procedure(skull_state, skull_bundle, "Cranial MRI")
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["evidences"], [])
        self.assertIn("lesion localized strictly to diploic skull bone", "; ".join(res["findings"]))

    def test_broad_interview_and_online_json_parser(self):
        graphs = loader.load_graphs_from_path(loader.MOCK_CASES_PATH)
        bundle = simulator.build_case_bundle(graphs["PMC11723754_01"], all_graphs=graphs)
        state = simulator.start_simulation(bundle)

        # Only chief complaint (n2 + n3) is initially unlocked; n4 & n5 are locked
        locked = simulator.get_locked_symptoms(state, bundle)
        self.assertEqual({item["id"] for item in locked}, {"n4", "n5"})

        # Broad history question unlocks the next locked symptom
        _, revealed = llm_agent.answer_patient_question(
            "Any other symptoms right now?",
            simulator.get_unlocked_context(state, bundle),
            hidden_symptoms=locked,
            provider="offline",
        )
        self.assertEqual(len(revealed), 1)
        simulator.unlock_symptoms(state, bundle, revealed)
        self.assertEqual(len(simulator.get_locked_symptoms(state, bundle)), 1)

        # Online JSON parser accepts fenced JSON and rejects unallowed/diagnosis IDs
        parsed = llm_agent._parse_patient_json(
            '```json\n{"reply": "His blood pressure dropped.", "reveal_symptom_ids": ["n4", "n14"]}\n```',
            allowed_ids={"n4", "n5"},
        )
        self.assertEqual(parsed, ("His blood pressure dropped.", ["n4"]))

    def test_connection_check_model_discovery_and_http_error_detail(self):
        class _FakeResp:
            def __init__(self, body: dict):
                self._body = json.dumps(body).encode("utf-8")

            def read(self):
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # 1) Gemini model discovery strips "models/" and flags unknown model before chat
        models_payload = {
            "models": [
                {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
            ]
        }
        with patch("urllib.request.urlopen", return_value=_FakeResp(models_payload)):
            bad = llm_agent.test_connection("gemini", model="nonexistent-model", api_key="fake-key")
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["models"], ["gemini-2.5-flash"])
        self.assertIn("not available", bad["message"])

        # 2) Valid model (even with "models/" prefix) succeeds on ping
        ping_payload = {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}
        with patch(
            "urllib.request.urlopen",
            side_effect=[_FakeResp(models_payload), _FakeResp(ping_payload)],
        ):
            good = llm_agent.test_connection("gemini", model="models/gemini-2.5-flash", api_key="fake-key")
        self.assertTrue(good["ok"])
        self.assertEqual(good["model"], "gemini-2.5-flash")

        # 3) HTTP error body JSON message is surfaced clearly
        err_stream = io.BytesIO(json.dumps({"error": {"message": "models/foo is not found"}}).encode("utf-8"))
        http_err = urllib.error.HTTPError(
            url="https://example.com", code=404, msg="Not Found", hdrs=None, fp=err_stream
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            detail = llm_agent.test_connection("gemini", model="foo", api_key="fake-key")
        self.assertFalse(detail["ok"])
        self.assertIn("HTTP 404: models/foo is not found", detail["message"])

        # 4) TimeoutError during ping or chat does not crash and keeps discovered models
        with patch(
            "urllib.request.urlopen",
            side_effect=[_FakeResp(models_payload), TimeoutError("The read operation timed out")],
        ):
            timed_out = llm_agent.test_connection("gemini", model="gemini-2.5-flash", api_key="fake-key")
        self.assertFalse(timed_out["ok"])
        self.assertEqual(timed_out["models"], ["gemini-2.5-flash"])
        self.assertIn("Timed out", timed_out["message"])

        with patch("urllib.request.urlopen", side_effect=TimeoutError("The read operation timed out")):
            reply, _ = llm_agent.answer_patient_question(
                "How are you feeling?",
                {"patient": "22yo woman", "symptoms": ["anemia"], "denied_or_negative": [],
                 "procedures_done": [], "findings": [], "values": [], "evidences": [], "unremarkable_orders": []},
                provider="gemini",
                model="gemini-2.5-flash",
                api_key="fake-key",
            )
        self.assertIn("Fallback used", reply)


if __name__ == "__main__":
    unittest.main()
