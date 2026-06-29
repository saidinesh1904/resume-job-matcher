import gradio as gr
import pandas as pd

from app.pipeline import run_full_pipeline


SCORE_COLORS = {"green": "green", "orange": "orange", "red": "red"}


def render_score_html(match_score: float, color: str) -> str:
    hex_color=SCORE_COLORS.get(color, "black")
    return f'''
    <div style="font-family:sans-serif;text-align:center;padding:10px;">
        <div style="font-size:42px;font-weight:700;color:{hex_color};">{match_score}%</div>
        <div style="color:#666;">Match Score</div>
    </div>
    '''


def render_skill_badges(missing_skills: list[str]) -> str:
    if not missing_skills:
        return "<p style='color:green;'>No missing skills detected — great match!</p>"
    badges = "".join(
        f"<span style=\"display:inline-block;margin:3px;padding:5px 10px;"
        f"border-radius:12px;background:lightcoral;color:red;font-size:13px;\">{s}</span>"
        for s in missing_skills
    )
    return f"<div>{badges}</div>"


def gradio_callback(
    resume_file,
    jd_text,
    skill_list,
    embedder,
    job_df,
    faiss_index,
    ):
    if resume_file is None:
        return (render_score_html(0, "red"),
                "<p style='color:red;'>Please upload a resume PDF.</p>",
                pd.DataFrame(columns=["job_id", "title", "company", "location", "match_score"]))
    if not jd_text or not jd_text.strip():
        return (render_score_html(0, "red"),
                "<p style='color:red;'>Please paste a job description.</p>",
                pd.DataFrame(columns=["job_id", "title", "company", "location", "match_score"]))

    output = run_full_pipeline(
    resume_file,
    jd_text,
    skill_list,
    embedder,
    job_df,
    faiss_index,
    )
    if "error" in output:
        return (render_score_html(0, "red"),
                f"<p style='color:red;'>{output['error']}</p>",
                pd.DataFrame(columns=["job_id", "title", "company", "location", "match_score"]))

    score_html=render_score_html(output["match_score"], output["color"])
    badges_html=render_skill_badges(output["missing_skills"])
    recs_df=pd.DataFrame(output["recommendations"])
    return score_html, badges_html, recs_df

def create_demo(callback):
    with gr.Blocks(title="Resume-Job Matcher") as demo:
        gr.Markdown("# Resume–Job Matching & Recommendation System")
        gr.Markdown(
            "Upload your resume and paste a job description to get a semantic match "
            "score, a skill-gap analysis, and the top-5 most similar jobs in our database."
        )

        with gr.Row():
            with gr.Column(scale=1):
                resume_input = gr.File(
                    label="Upload Resume (PDF)",
                    file_types=[".pdf"],
                    type="filepath",
                )

                jd_input = gr.Textbox(
                    label="Job Description",
                    lines=10,
                    placeholder="Paste the job description here...",
                )

                submit_btn = gr.Button(
                    "Match Resume to Job",
                    variant="primary",
                )

            with gr.Column(scale=1):
                score_output=gr.HTML(label="Match Score")
                skills_output=gr.HTML(label="Missing Skills")

        gr.Markdown("### Top Recommended Jobs")

        recs_output = gr.Dataframe(
            headers=[
                "job_id",
                "title",
                "company",
                "location",
                "match_score",
            ],
            label="Recommendations",
        )

        submit_btn.click(
            fn=callback,
            inputs=[resume_input, jd_input],
            outputs=[score_output, skills_output, recs_output],
        )

    return demo
