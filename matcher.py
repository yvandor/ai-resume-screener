import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from skills_bank import ALL_SKILLS


GENERIC_WORDS = {
    "ability", "about", "across", "all", "also", "and", "any", "applicants",
    "are", "as", "at", "available", "based", "be", "business", "by", "can",
    "company", "day", "design", "documents", "employees", "employment",
    "experience", "for", "from", "government", "have", "include", "including",
    "individuals", "industry", "information", "interpersonal", "is", "it",
    "job", "knowledge", "looking", "may", "must", "new", "of", "office", "on",
    "opportunity", "or", "our", "preferred", "process", "processes",
    "requirements", "responsible", "role", "team", "the", "this", "to", "with",
    "work", "years"
}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing file: {path}\nCreate it and paste your resume text inside."
        )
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


def top_terms(text: str, k: int = 35):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X = vec.fit_transform([text])
    scores = X.toarray()[0]
    vocab = vec.get_feature_names_out()
    idx = scores.argsort()[-k:][::-1]
    return [vocab[i] for i in idx if scores[i] > 0]


def skill_gaps(resume: str, job: str):
    resume_text = resume.lower()
    job_text = job.lower()

    required = [s for s in ALL_SKILLS if s in job_text]
    present = [s for s in required if s in resume_text]
    missing = [s for s in required if s not in resume_text]

    return required, present, missing


def main():
    print("\n=== AI Resume Tailor (Final) ===")

    resume = clean_text(load_text("resume.txt"))
    job = clean_text(read_multiline("Paste the JOB DESCRIPTION text now:"))

    score = match_score(resume, job)
    percent = round(score * 100, 1)

    resume_terms = set(top_terms(resume))
    job_terms = set(top_terms(job))

    overlap = sorted(list(resume_terms & job_terms))
    missing_terms = [
        t for t in (job_terms - resume_terms)
        if t not in GENERIC_WORDS and len(t) > 2
    ]

    required, present, missing_skills = skill_gaps(resume, job)

    print("\n==============================")
    print(f"✅ Match Score: {percent}%")
    print("==============================\n")

    print("⭐ Keyword overlap:")
    print(", ".join(overlap[:15]) if overlap else "(none)")

    print("\n⚠️ Missing keywords (filtered):")
    print(", ".join(missing_terms[:15]) if missing_terms else "(none)")

    print("\n🧩 Skills requested in JOB:")
    print(", ".join(required) if required else "(none)")

    print("\n✅ Skills already on RESUME:")
    print(", ".join(present) if present else "(none)")

    print("\n⚠️ Skills missing from RESUME:")
    print(", ".join(missing_skills) if missing_skills else "(none)")

    print("\nTip: Only add skills you actually have experience with.")


if __name__ == "__main__":
    main()
