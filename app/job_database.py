from pathlib import Path

import kagglehub
import pandas as pd

def generate_job_database(max_jobs: int = 5000) -> list[dict]:
    dataset_path=Path(
        kagglehub.dataset_download("arshkon/linkedin-job-postings")
    )

    df=pd.read_csv(dataset_path / "postings.csv")
    df=df[
        [
            "job_id",
            "title",
            "company_name",
            "location",
            "description",
        ]
    ].copy()

    df=df.dropna(
        subset=[
            "title",
            "description",
        ]
    )

    df=df.drop_duplicates(
        subset=["job_id"]
    )

    keywords = [
        "Data Scientist",
        "Data Analyst",
        "Machine Learning",
        "ML Engineer",
        "AI Engineer",
        "Artificial Intelligence",
        "NLP",
        "Computer Vision",
        "Research Engineer",
        "Applied Scientist",
        "Deep Learning"
    ]

    pattern="|".join(keywords)
    mask=(
        df["title"].str.contains(
            pattern,
            case=False,
            na=False,
            regex=True,
        )
    )

    df=df.loc[mask]

    df = df.head(max_jobs)
    jobs=[  ]

    for _, row in df.iterrows():
        jobs.append(
            {
                "job_id": str(row["job_id"]),
                "title": row["title"],
                "company": row["company_name"],
                "location": row["location"],
                "description": row["description"],
            }
        )

    return jobs