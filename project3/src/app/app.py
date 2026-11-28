"""Streamlit UI for the KG-backed Virtual Patient Simulator.

Run from the project3 root with:
    streamlit run src/app/app.py
"""

from __future__ import annotations

import csv
import io
import json

import streamlit as st
import streamlit.components.v1 as components

try:
    from . import llm_agent, loader, simulator, viz
except ImportError:
    import llm_agent
    import loader
    import simulator
    import viz


st.set_page_config(
    page_title="Virtual Patient Simulator — Clinical KG",
    page_icon="🩺",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _cached_metadata():
    return loader.load_multicare_metadata()


def _parse_uploaded_csvs(nodes_file, edges_file, meta):
    node_rows = list(csv.DictReader(io.StringIO(nodes_file.getvalue().decode("utf-8"))))
    edge_rows = list(csv.DictReader(io.StringIO(edges_file.getvalue().decode("utf-8"))))
    return loader.load_from_csv_rows(node_rows, edge_rows, meta_by_case=meta)


def _format_case_option(cid: str, graph) -> str:
    label = simulator._format_patient_label(graph)
    split = graph.metadata.get("split") or "custom"
    playable = "" if graph.is_playable() else " [incomplete KG]"
    return f"{cid} — {label} ({split}){playable}"


def _ensure_session(bundle: simulator.CaseBundle, source_key: str) -> simulator.SimulationState:
    active_key = f"{source_key}::{bundle.graph.case_id}"
    if (
        "sim_state" not in st.session_state
        or st.session_state.get("sim_key") != active_key
    ):
        st.session_state["sim_key"] = active_key
        st.session_state["sim_state"] = simulator.start_simulation(bundle)
        st.session_state["last_order_msg"] = None
        st.session_state["preceptor_feedback"] = None
    return st.session_state["sim_state"]


def main():
    st.title("🩺 Virtual Patient Simulator (KG-Grounded)")
    st.caption(
        "Investigate mystery clinical cases by interviewing the patient and ordering workups. "
        "Every answer and revealed node comes strictly from the extracted Knowledge Graph."
    )

    meta = _cached_metadata()

    # ---------------- Sidebar: Graph Source, Case Selection & LLM Settings ----------------
    with st.sidebar:
        st.header("1. Graph Input")
        sources = loader.discover_graph_sources()
        source_names = list(sources.keys()) + ["Upload JSON", "Upload CSV pair (nodes + edges)"]
        selected_source = st.selectbox("Graph source", source_names)

        graphs = {}
        source_key = selected_source
        if selected_source in sources:
            graphs = loader.load_graphs_from_path(sources[selected_source], meta_by_case=meta)
        elif selected_source == "Upload JSON":
            up_json = st.file_uploader("Upload graph JSON", type=["json"])
            if up_json is not None:
                payload = json.loads(up_json.getvalue().decode("utf-8"))
                graphs = loader.load_from_json_payload(payload, meta_by_case=meta)
                source_key = f"upload_json:{up_json.name}"
        else:
            up_nodes = st.file_uploader("Upload nodes.csv", type=["csv"])
            up_edges = st.file_uploader("Upload edges.csv", type=["csv"])
            if up_nodes is not None and up_edges is not None:
                graphs = _parse_uploaded_csvs(up_nodes, up_edges, meta)
                source_key = f"upload_csv:{up_nodes.name}:{up_edges.name}"

        if not graphs:
            st.info("Upload or select a graph source to begin.")
            return

        only_playable = st.checkbox("Only show playable cases", value=True)
        filtered_ids = [
            cid for cid, g in graphs.items() if (g.is_playable() if only_playable else True)
        ]
        if not filtered_ids:
            st.warning("No fully playable cases found in this source; showing all cases instead.")
            filtered_ids = list(graphs.keys())

        selected_cid = st.selectbox(
            "2. Mystery Case",
            filtered_ids,
            format_func=lambda cid: _format_case_option(cid, graphs[cid]),
        )

        st.divider()
        st.header("3. LLM Mode (Patient & Debrief)")
        provider = st.selectbox("Provider", ["offline", "openai", "gemini"], index=0, key="llm_provider")
        model, api_key, base_url = "", "", ""
        conn_badge = "⚪ Offline (deterministic)"

        if provider != "offline":
            api_key = st.text_input(
                "API Key (or use env var)",
                type="password",
                key=f"llm_key_{provider}",
            )
            if provider == "openai":
                base_url = st.text_input(
                    "Base URL (optional, e.g. Ollama)",
                    value="",
                    key="llm_base_openai",
                )

            discovered_models = st.session_state.get(f"discovered_models_{provider}", [])
            default_model = "gpt-4o-mini" if provider == "openai" else "gemini-2.5-flash"
            if discovered_models:
                options = discovered_models + ["(Custom model name)"]
                default_idx = options.index(default_model) if default_model in options else 0
                picked = st.selectbox(
                    "Available Models",
                    options,
                    index=default_idx,
                    key=f"llm_model_pick_{provider}",
                )
                if picked == "(Custom model name)":
                    model = st.text_input("Custom Model", value=default_model, key=f"llm_model_{provider}")
                else:
                    model = picked
            else:
                model = st.text_input("Model", value=default_model, key=f"llm_model_{provider}")

            if st.button("🔌 Test Connection & Load Models", use_container_width=True):
                with st.spinner("Checking connection..."):
                    res = llm_agent.test_connection(
                        provider, model=model, api_key=api_key, base_url=base_url
                    )
                if res.get("models"):
                    st.session_state[f"discovered_models_{provider}"] = res["models"]
                st.session_state["llm_conn_status"] = {
                    "signature": (provider, model.strip(), api_key.strip(), base_url.strip()),
                    **res,
                }
                if res.get("models") and not res["ok"] and res["model"] not in res["models"]:
                    st.rerun()

            sig = (provider, model.strip(), api_key.strip(), base_url.strip())
            conn_info = st.session_state.get("llm_conn_status")
            if conn_info and conn_info.get("signature") == sig:
                if conn_info["ok"]:
                    conn_badge = f"🟢 Connected (`{conn_info['model']}`)"
                    st.success(conn_info["message"])
                else:
                    conn_badge = f"🔴 Not connected ({conn_info['message']})"
                    st.error(conn_info["message"])
            else:
                conn_badge = f"🟡 Not tested yet (`{model}`)"
                st.caption("Click **Test Connection** to verify key & model before chatting.")

        bundle = simulator.build_case_bundle(graphs[selected_cid], all_graphs=graphs)
        state = _ensure_session(bundle, source_key)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Unlocked Nodes", f"{len(state.unlocked_nodes)}/{len(bundle.graph.nodes)}")
        c2.metric("Unnecessary Tests", len(state.ordered_decoys))

        if st.button("🔄 Reset Case", use_container_width=True):
            st.session_state.pop("sim_key", None)
            st.rerun()

    # ---------------- Main 2-Column Workspace ----------------
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        # Patient Presentation Card
        st.subheader(f"Mystery Patient: {bundle.patient_label}")
        chief_symptoms = [
            bundle.graph.nodes[nid].display_text()
            for nid in sorted(bundle.initial_node_ids)
            if bundle.graph.nodes[nid].type == "SYMPTOM"
        ]
        if chief_symptoms:
            st.markdown("**Chief Complaint:** " + " • ".join(f"`{s}`" for s in chief_symptoms))
        else:
            st.markdown("*No initial symptoms extracted in this KG.*")

        if state.discovered_symptoms:
            st.markdown(
                "**Uncovered on Interview:** "
                + " • ".join(f"`{s}`" for s in state.discovered_symptoms)
            )
        remaining_hidden = len(simulator.get_locked_symptoms(state, bundle))
        if remaining_hidden and not state.submitted:
            st.caption(
                f"💬 {remaining_hidden} additional symptom(s) may be uncovered by interviewing the patient below."
            )

        # Workup Ordering Loop
        st.markdown("### 🧪 Order Diagnostic Workup")
        if not bundle.order_menu:
            st.warning("This graph has no procedures to order.")
        else:
            o1, o2 = st.columns([3, 1])
            chosen_proc = o1.selectbox(
                "Select exam / procedure (includes realistic decoys)",
                bundle.order_menu,
                disabled=state.submitted,
                label_visibility="collapsed",
            )
            if o2.button("Order Test", disabled=state.submitted, use_container_width=True):
                res = simulator.order_procedure(state, bundle, chosen_proc)
                st.session_state["last_order_msg"] = res
                st.rerun()

        if last_res := st.session_state.get("last_order_msg"):
            if last_res["status"] == "found":
                lines = last_res["findings"] + last_res["values"]
                body = "; ".join(lines) if lines else "Procedure performed (no findings linked in KG)."
                st.success(f"**{last_res['label']}:** {body}")
                if last_res["evidences"]:
                    st.caption(f"Evidence: \"{last_res['evidences'][0]}\"")
            elif last_res["status"] == "decoy":
                st.warning(f"**{last_res['label']}:** Not performed or non-contributory in this case.")

        # Grounded Patient Chat
        st.markdown("### 💬 Interview the Patient")
        st.caption(f"Agent status: {conn_badge}")
        chat_box = st.container(height=240)
        with chat_box:
            for msg in state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        if user_q := st.chat_input("Ask about symptoms, medical history, or unlocked results...", disabled=state.submitted):
            state.messages.append({"role": "user", "content": user_q})
            ctx = simulator.get_unlocked_context(state, bundle)
            locked_syms = simulator.get_locked_symptoms(state, bundle)
            reply, revealed_ids = llm_agent.answer_patient_question(
                user_q,
                ctx,
                hidden_symptoms=locked_syms,
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=base_url,
            )
            newly_unlocked = simulator.unlock_symptoms(state, bundle, revealed_ids)
            if newly_unlocked:
                reply = f"{reply}\n\n*🆕 Uncovered in Knowledge Graph: {', '.join(newly_unlocked)}*"
            state.messages.append({"role": "assistant", "content": reply})
            st.rerun()

        # Final Diagnosis & Debrief
        st.markdown("### 📝 Final Assessment")
        if not state.submitted:
            with st.form("assessment_form"):
                dx_guess = st.text_input("Suspected Diagnosis", placeholder="e.g., Oxyntic gland adenoma")
                tx_guess = st.text_input("Proposed Treatment (optional)", placeholder="e.g., Endoscopic resection")
                submitted = st.form_submit_button("Submit Assessment & Reveal Full Case", use_container_width=True)
                if submitted:
                    if not dx_guess.strip():
                        st.error("Please enter a diagnosis before submitting.")
                    else:
                        res = simulator.submit_assessment(state, bundle, dx_guess, tx_guess)
                        st.session_state["preceptor_feedback"] = llm_agent.generate_preceptor_feedback(
                            dx_guess,
                            tx_guess,
                            res,
                            bundle,
                            provider=provider,
                            model=model,
                            api_key=api_key,
                            base_url=base_url,
                        )
                        st.rerun()
        else:
            assess = state.assessment or {}
            m1, m2, m3 = st.columns(3)
            m1.metric("Diagnosis Match", f"{int(assess['diagnosis_score'] * 100)}%")
            m2.metric(
                "Findings Uncovered",
                f"{assess['findings_discovered']}/{assess['findings_total']}",
            )
            tx_pct = f"{int(assess['treatment_score'] * 100)}%" if assess["treatment_score"] is not None else "N/A"
            m3.metric("Treatment Match", tx_pct)

            if feedback := st.session_state.get("preceptor_feedback"):
                st.info(feedback)

            with st.expander("📄 Reveal Original Published Case & Source Text", expanded=True):
                meta_info = bundle.graph.metadata
                if title := meta_info.get("title"):
                    st.markdown(f"**Title:** {title}")
                    pub = " • ".join(str(x) for x in (meta_info.get("journal"), meta_info.get("year")) if x)
                    if pub:
                        st.caption(pub)
                    if link := meta_info.get("link"):
                        st.markdown(f"[Open on PubMed]({link})")
                    if mesh := meta_info.get("major_mesh_terms"):
                        st.markdown("**MeSH:** " + ", ".join(mesh))
                if case_text := meta_info.get("case_text"):
                    st.text_area("Original clinical report", case_text, height=180)

    with right_col:
        mode_label = "Full Case Debrief (Discovered vs. Missed)" if state.submitted else "Live Progressive Knowledge Graph"
        st.subheader(f"🕸️ {mode_label}")
        graph_html = viz.render_graph_html(
            bundle.graph,
            unlocked_ids=state.unlocked_nodes,
            node_statuses=state.node_statuses if state.submitted else None,
            reveal_all=state.submitted,
            height=540,
        )
        components.html(graph_html, height=555, scrolling=False)

        with st.expander("📋 Unlocked Findings & Workup Log", expanded=False):
            if not state.workup_log:
                st.caption("No procedures ordered yet.")
            for item in state.workup_log:
                tag = "✅" if item["status"] == "found" else "⚪"
                details = "; ".join(item["findings"] + item["values"]) or "No abnormal findings recorded"
                st.markdown(f"{tag} **{item['label']}** — {details}")

        with st.expander("🔍 Graph Schema & Attributes Inspector", expanded=False):
            st.json({
                "case_id": bundle.graph.case_id,
                "stats": bundle.graph.summary_stats(),
                "unlocked_nodes": [
                    {
                        "id": n.id,
                        "type": n.type,
                        "text": n.text,
                        "attrs": n.attrs,
                    }
                    for nid, n in bundle.graph.nodes.items()
                    if nid in state.unlocked_nodes
                ],
            })


if __name__ == "__main__":
    main()
