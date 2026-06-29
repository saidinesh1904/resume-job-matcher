# Resume–Job Matching & Recommendation System

An end-to-end AI-powered application that analyzes a candidate's resume against a job description using semantic embeddings, identifies missing skills, and recommends the most relevant jobs from a real-world LinkedIn job database.

The system combines Sentence Transformers, RapidFuzz, FAISS, and Gradio to provide semantic resume matching, skill-gap analysis, and intelligent job recommendations.



## Features

- Extracts text from PDF resumes using **PyPDF2** and **pdfplumber**.
- Cleans and preprocesses resume and job description text using regular expressions.
- Performs semantic resume-job matching using **Sentence Transformers**.
- Identifies missing technical skills using **RapidFuzz** based skill extraction.
- Recommends the **Top-5** most relevant jobs using **FAISS** similarity search.
- Uses a real-world **LinkedIn Job Postings** dataset from Kaggle.
- Interactive web interface built with **Gradio**.



## Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Machine Learning | Sentence Transformers, RapidFuzz |
| Vector Search | FAISS |
| Data Processing | Pandas, NumPy, Scikit-learn |
| PDF Processing | PyPDF2, pdfplumber |
| User Interface | Gradio |
| Dataset | Kaggle LinkedIn Job Postings |


## Project Structure

```text
resume_job_matcher/
│
├── app/
│   ├── embedding_pipeline.py
│   ├── faiss_index.py
│   ├── gradio_app.py
│   ├── job_database.py
│   ├── job_recommender.py
│   ├── pipeline.py
│   └── similarity_engine.py
│
├── utils/
│   ├── config.py
│   ├── logger.py
│   ├── pdf_parser.py
│   ├── skill_extractor.py
│   └── text_cleaner.py
│
├── data/
│   └── skills_taxonomy.json
│
├── tests/
├── docs/
├── assets/
├── models/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```


## Installation

### 1. Clone the repository

```bash
git clone <url>
cd resume_job_matcher
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

The terminal will display a local URL similar to:

```
http://127.0.0.1:7860
```

Open the displayed URL in your browser.


## How It Works

1. Upload a resume in PDF format.
2. Extract text using **PyPDF2** or **pdfplumber**.
3. Clean and preprocess the extracted text.
4. Extract technical skills from the resume and job description.
5. Generate semantic embeddings using **Sentence Transformers**.
6. Compute the resume-job match score using semantic similarity and skill overlap.
7. Retrieve the most relevant jobs using **FAISS** vector search.
8. Display the match score, missing skills, and Top-5 job recommendations through the Gradio interface.


## Future Improvements

- Support OCR for scanned PDF resumes.
- Recommend learning resources for missing skills.
- Allow filtering recommendations by location and job role.
- Improve skill extraction using Named Entity Recognition (NER).
- Deploy the application on Hugging Face Spaces for public access.


## Author

**Sai Dinesh**

B.Tech, Artificial Intelligence  
Indian Institute of Technology Kharagpur

GitHub: https://github.com/saidinesh1904

