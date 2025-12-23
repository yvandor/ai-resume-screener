\# AI Resume Tailoring Tool (NLP)



A Python-based NLP tool that analyzes a resume against a job description and provides

match scores, keyword alignment, skill gaps, and safe resume-tailoring suggestions.



This project runs entirely locally — no data is uploaded or stored externally.



\## Features

\- Resume vs job description similarity scoring (TF-IDF + cosine similarity)

\- Keyword overlap and gap analysis

\- Skill gap detection across IT, data, and cybersecurity roles

\- Generates a review-only tailored resume draft

\- Command-line interface



\## How It Works

1\. Resume text is stored locally in `resume.txt`

2\. Job description is pasted at runtime

3\. Text is vectorized using TF-IDF

4\. Cosine similarity estimates alignment

5\. Suggestions are generated for ethical resume tailoring



\## Setup (Windows)

```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt



