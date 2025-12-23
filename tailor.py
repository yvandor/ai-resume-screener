import re
from pathlib import Path
from skills_bank import ALL_SKILLS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GENERIC_WORDS = {
    "ability","about","across","all","also","and","any","applicants","are","as","at","available",
    "based","be","business","by","can","company","day","design","documents","employees","employment",
    "experience","for","from","government","have","include","including","individuals","industry",
    "information","interpersonal","is","it","job","knowledge","looking","may","must","new","of",
    "office","on","opportunity","or","our","preferred","process","processes","requirements",
    "responsible","role","team","the","this","to","with","work","years","time"
}

SAFE_PHRASES = [
    # These are “safe” ATS-friendly phrases that don’t claim tools you didn’t use.
    # You should still remove any that aren’t true for you.
    "Troubleshot user access and login issues; documented fixes and escalated complex cases.",
    "Provided Information Technology support across software, account, and connectivity issues.",
    "Used ticket-based workflows to track issues, resolution steps, and outcomes.",
    "Applied SQL for querying and validating data when supporting reporting or analysis tasks.",
    "Followed security best practices when handling accounts, access, and sensitive information."
]

def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return p.read_text(encoding="utf-8", errors="ignore")

def read_multiline(prompt: str) -> str:
    print(prompt)
    print("When finished, type: END and press Enter.\n")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines)

def match_score(resume: str, job: str) -> float:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X = vec.fit_transform([resume, job])
    return float(cosine_similarity(X[0], X[1])[0][0])

def top_terms(text: str, k: int = 40):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X = vec.fit_transform([text])
    scores = X.toarray()[0]
    vocab = vec.get_feature_names_out()
    idx = scores.argsort()[-k:][::-1]
    return [vocab[i] for i in idx if scores[i] > 0]

def skill_gaps(resume: str, job: str):
    r = resume.lower()
    j = job.lower()
    required = [s for s in ALL_SKILLS if s in j]
    present = [s for s in required if s in r]
    missing = [s for s in required if s not in r]
    return required, present, missing

def build_tailored_draft(original_resume: str, job: str) -> str:
    """
    Lightweight tailoring:
    - Adds a 'Tailored Summary' block at the top with keywords + safe phrases
    - Leaves your original content below unchanged (so it never invents experience)
    """
    resume_clean = clean(original_resume)
    job_clean = clean(job)

    score = round(match_score(resume_clean, job_clean) * 100, 1)
    resume_terms = set(top_terms(resume_clean))
    job_terms = set(top_terms(job_clean))

    overlap = sorted(list(resume_terms & job_terms))
    missing_terms = [t for t in (job_terms - resume_terms) if t not in GENERIC_WORDS and len(t) > 2]
    required, present, missing_skills = skill_gaps(resume_clean, job_clean)

    # Build a safe “suggested summary” that you can edit
    summary_lines = []
    summary_lines.append("TAILORED SUMMARY (REVIEW & EDIT — do not include anything untrue)")
    summary_lines.append(f"- Estimated Match Score (text similarity): {score}%")
    if required:
        summary_lines.append(f"- Job mentions: {', '.join(required[:12])}{'...' if len(required) > 12 else ''}")
    if overlap:
        summary_lines.append(f"- Current overlap: {', '.join(overlap[:10])}{'...' if len(overlap) > 10 else ''}")
    if missing_skills:
        summary_lines.append(f"- Skills to consider ADDING (only if true): {', '.join(missing_skills[:12])}{'...' if len(missing_skills) > 12 else ''}")

    summary_lines.append("\nSUGGESTED BULLET OPTIONS (only keep what’s true):")
    for p in SAFE_PHRASES:
        summary_lines.append(f"- {p}")

    summary_lines.append("\nPOTENTIAL KEYWORDS TO WEAVE IN (only if true):")
    summary_lines.append(", ".join(missing_terms[:20]) if missing_terms else "(none)")

    header = "\n".join(summary_lines)
    draft = header + "\n\n" + "----- ORIGINAL RESUME BELOW -----\n" + original_resume.strip() + "\n"
    return draft

def main():
    base = load_text("resume.txt")
    job = read_multiline("Paste the JOB DESCRIPTION text now:")
    tailored = build_tailored_draft(base, job)

    Path("tailored_resume.txt").write_text(tailored, encoding="utf-8")
    print("\n✅ Created tailored_resume.txt (review it before using).")

if __name__ == "__main__":
    main()
