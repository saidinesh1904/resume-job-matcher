import re

from rapidfuzz import fuzz, process


def extract_skills_exact(text: str, skill_list: list[str]) -> set[str]:
    text_lower=text.lower()
    found=set()
    for skill in skill_list:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill.lower()) + r"(?![A-Za-z0-9])"
        if re.search(pattern, text_lower):
            found.add(skill)
    return found


def extract_skills_fuzzy(text: str, skill_list: list[str], threshold: int = 88) -> set[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9+#.\-]*", text)
    candidates = set(tokens) | {" ".join(p) for p in zip(tokens, tokens[1:])}
    found=set()
    for cand in candidates:
        match = process.extractOne(cand, skill_list, scorer=fuzz.WRatio, score_cutoff=threshold)
        if match:
            found.add(match[0])
    return found


def extract_skills(text: str, skill_list: list[str], use_fuzzy: bool = True) -> set[str]:
    skills=extract_skills_exact(text, skill_list)
    if use_fuzzy:
        skills|=extract_skills_fuzzy(text, skill_list)
    return skills


def identify_skill_gaps(resume_skills: set[str], jd_skills: set[str]) -> set[str]:
    return jd_skills-resume_skills

