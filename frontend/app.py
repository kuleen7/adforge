"""
Streamlit Frontend — AI Creative Pipeline
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_BASE = "http://localhost:8000"
POLL_INTERVAL = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _api(method: str, path: str, **kwargs):
    try:
        resp = getattr(requests, method)(f"{API_BASE}{path}", **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Backend not reachable. Run: uvicorn api.main:app --reload")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


STATUS_LABELS = {
    "pending":    "Pending",
    "processing": "Processing",
    "done":       "Done",
    "failed":     "Failed",
}

STEP_LABELS = {
    "researching_product": "Researching product page",
    "building_strategy":   "Building creative strategy",
    "generating_prompts":  "Generating prompts",
    "generating_assets":   "Generating images & videos",
    "evaluating_assets":   "Critic evaluating assets",
    "completed":           "Complete",
    "failed":              "Failed",
}

STEP_PCT = {
    "":                    0,
    "researching_product": 15,
    "building_strategy":   30,
    "generating_prompts":  45,
    "generating_assets":   75,
    "evaluating_assets":   90,
    "completed":           100,
    "failed":              100,
}


def _step_label(step: str) -> str:
    return STEP_LABELS.get(step, step.replace("_", " ").title())


def _score_delta(score: float) -> str:
    if score >= 8:
        return "high"
    elif score >= 7:
        return "mid"
    return "low"


# ---------------------------------------------------------------------------
# CSS injection — clean dark theme
# ---------------------------------------------------------------------------

def _inject_css():
    st.markdown(
        """
        <style>
        /* Hide default Streamlit chrome */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}


        /* Global font */
        html, body, [class*="css"] {
            font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #0f0f0f;
            border-right: 1px solid #1e1e1e;
        }
        section[data-testid="stSidebar"] * {
            color: #c9c9c9 !important;
        }

        /* Main content background */
        .main .block-container {
            background-color: #111111;
            padding-top: 2rem;
            max-width: 960px;
        }

        /* Card-style containers */
        div[data-testid="stExpander"] {
            background-color: #1a1a1a;
            border: 1px solid #2a2a2a;
            border-radius: 8px;
        }

        /* Metric cards */
        div[data-testid="metric-container"] {
            background-color: #1a1a1a;
            border: 1px solid #2a2a2a;
            border-radius: 8px;
            padding: 12px 16px;
        }

        /* Primary button */
        div.stButton > button[kind="primary"] {
            background-color: #2563eb;
            color: white;
            border: none;
            border-radius: 6px;
            font-weight: 600;
            padding: 0.5rem 1.5rem;
            transition: background 0.2s;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1d4ed8;
        }

        /* Secondary button */
        div.stButton > button {
            border-radius: 6px;
            border: 1px solid #2a2a2a;
        }

        /* Text inputs */
        div[data-testid="stTextInput"] input {
            background-color: #1a1a1a;
            border: 1px solid #2a2a2a;
            border-radius: 6px;
            color: #e5e5e5;
        }

        /* Section headings */
        h1, h2, h3 {
            color: #f5f5f5 !important;
            font-weight: 600;
        }

        /* Divider */
        hr {
            border-color: #2a2a2a;
        }

        /* Download buttons */
        div.stDownloadButton > button {
            border-radius: 6px;
            font-size: 0.8rem;
            padding: 0.3rem 0.8rem;
        }

        /* Dataframe */
        div[data-testid="stDataFrame"] {
            border: 1px solid #2a2a2a;
            border-radius: 8px;
        }

        /* Progress bar */
        div[data-testid="stProgress"] > div > div {
            background-color: #2563eb;
        }

        /* Status badge spans */
        .badge-done       { color: #4ade80; font-weight: 600; }
        .badge-processing { color: #60a5fa; font-weight: 600; }
        .badge-pending    { color: #facc15; font-weight: 600; }
        .badge-failed     { color: #f87171; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------

def _render_job_results(job: dict):
    if not job:
        return

    status = job["status"]

    if status == "failed":
        st.error(f"Pipeline failed: {job.get('error', 'Unknown error')}")
        return

    if status not in ("done",):
        st.info("Job is still processing.")
        return

    output_paths = job.get("output_paths", {})
    critic_scores = job.get("critic_scores", [])

    images = output_paths.get("images", [])
    if images:
        st.markdown("### Generated Images")
        cols = st.columns(min(len(images), 3))
        for i, img_path in enumerate(images):
            col = cols[i % 3]
            try:
                col.image(img_path, caption=f"Image {i + 1}", width="stretch")
                with open(img_path, "rb") as f:
                    col.download_button(
                        label="Download",
                        data=f.read(),
                        file_name=Path(img_path).name,
                        mime="image/png",
                        key=f"dl_img_{i}",
                    )
            except Exception:
                col.caption(f"Image {i + 1} — not available locally")

    videos = output_paths.get("videos", [])
    if videos:
        st.markdown("### Generated Videos")
        vcols = st.columns(len(videos))
        for i, vid_path in enumerate(videos):
            with vcols[i]:
                try:
                    with open(vid_path, "rb") as f:
                        vcols[i].video(f.read())
                    with open(vid_path, "rb") as f:
                        vcols[i].download_button(
                            label=f"Download Video {i + 1}",
                            data=f.read(),
                            file_name=Path(vid_path).name,
                            mime="video/mp4",
                            key=f"dl_vid_{i}",
                        )
                except Exception:
                    vcols[i].caption(f"Video {i + 1} — not available locally")

    if critic_scores:
        st.markdown("### Critic Scores")
        for score in critic_scores:
            asset_name = Path(score.get("asset_path", "unknown")).name
            asset_type = score.get("asset_type", "?").capitalize()
            passed = score.get("passed", False)
            label = "Passed" if passed else "Failed"

            with st.expander(f"{label}  —  {asset_name}  ({asset_type})"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Relevance",    f"{score.get('relevance', 0):.1f} / 10")
                c2.metric("Brand Fit",    f"{score.get('brand_consistency', 0):.1f} / 10")
                c3.metric("Quality",      f"{score.get('quality', 0):.1f} / 10")
                c4.metric("Overall",      f"{score.get('overall', 0):.1f} / 10")
                if score.get("feedback"):
                    st.caption(score["feedback"])


# ---------------------------------------------------------------------------
# Poll loop
# ---------------------------------------------------------------------------

def _poll_and_display_job(job_id: str):
    progress_bar = st.progress(0, text="Starting pipeline...")
    status_text = st.empty()

    while True:
        job = _api("get", f"/api/jobs/{job_id}")
        if job is None:
            break

        status = job["status"]
        step = job.get("progress_step", "")
        pct = STEP_PCT.get(step, 50)

        progress_bar.progress(pct / 100, text=_step_label(step))
        status_text.caption(f"Status: {STATUS_LABELS.get(status, status)}")

        if status in ("done", "failed"):
            break

        time.sleep(POLL_INTERVAL)

    progress_bar.empty()
    status_text.empty()
    _render_job_results(job)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_single_url():
    st.markdown("## Single Product URL")
    st.caption("Paste any ecommerce product page URL. The pipeline generates 5 images and 2 videos.")

    with st.form("single_url_form"):
        url = st.text_input(
            "Product URL",
            placeholder="https://www.amazon.com/dp/B09XQ3VWN3",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Run Pipeline", type="primary")

    if submitted and url:
        with st.spinner("Submitting..."):
            result = _api("post", "/api/jobs", json={"url": url})

        if result:
            job_id = result["job_id"]
            st.caption(f"Job ID: `{job_id}`")
            _poll_and_display_job(job_id)

    elif submitted and not url:
        st.warning("Enter a URL first.")


def page_bulk_upload():
    st.markdown("## Bulk CSV Upload")
    st.caption("Upload a CSV with a `url` column. One job is queued per row.")

    template_df = pd.DataFrame({
        "url": [
            "https://www.amazon.com/dp/B09XQ3VWN3",
            "https://www.nike.com/t/air-max-270",
        ]
    })
    st.download_button(
        "Download CSV template",
        data=template_df.to_csv(index=False),
        file_name="urls_template.csv",
        mime="text/csv",
    )

    st.markdown("---")

    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head(10), use_container_width=True)
        st.caption(f"{len(df)} URLs detected")

        if st.button("Submit All Jobs", type="primary"):
            with st.spinner("Uploading..."):
                files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
                try:
                    resp = requests.post(f"{API_BASE}/api/bulk", files=files)
                    resp.raise_for_status()
                    result = resp.json()
                    st.success(f"{result['total']} jobs queued — Batch ID: {result['batch_id']}")
                    st.session_state["batch_job_ids"] = result["job_ids"]
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

    st.markdown("---")
    st.markdown("### Job Dashboard")

    col_refresh, _ = st.columns([1, 5])
    with col_refresh:
        if st.button("Refresh"):
            st.rerun()

    jobs = _api("get", "/api/jobs?limit=100")
    if jobs:
        rows = []
        for j in jobs:
            rows.append({
                "Job ID":  j["job_id"][:12],
                "URL":     j["url"][:70] + ("..." if len(j["url"]) > 70 else ""),
                "Status":  STATUS_LABELS.get(j["status"], j["status"]),
                "Step":    _step_label(j.get("progress_step", "")),
                "Images":  len(j.get("output_paths", {}).get("images", [])),
                "Videos":  len(j.get("output_paths", {}).get("videos", [])),
                "Created": j.get("created_at", "")[:19].replace("T", " "),
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        total      = len(jobs)
        done       = sum(1 for j in jobs if j["status"] == "done")
        processing = sum(1 for j in jobs if j["status"] == "processing")
        failed     = sum(1 for j in jobs if j["status"] == "failed")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total",      total)
        m2.metric("Completed",  done)
        m3.metric("Processing", processing)
        m4.metric("Failed",     failed)


def page_inspect_job():
    st.markdown("## Inspect Job")
    st.caption("Enter a job ID to view the full output and critic evaluation.")

    job_id = st.text_input("Job ID", label_visibility="collapsed",
                           placeholder="Paste job ID here")
    if job_id and st.button("Load", type="primary"):
        job = _api("get", f"/api/jobs/{job_id}")
        if job:
            st.caption(f"Status: **{STATUS_LABELS.get(job['status'], job['status'])}**")
            _render_job_results(job)


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="AI Creative Pipeline",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_css()

    st.markdown("# AI Creative Pipeline")
    st.caption("Multi-agent ecommerce content generator — LLM: Groq llama-3.3-70b · Images: SDXL · Videos: CogVideoX-2b")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Single URL", "Bulk Upload", "Inspect Job"])

    with tab1:
        page_single_url()

    with tab2:
        page_bulk_upload()

    with tab3:
        page_inspect_job()


if __name__ == "__main__":
    main()
