import hashlib
import json
import re
import subprocess
from pathlib import Path

TYPES = ["regulated_industry", "government", "advocacy", "academic", "individual", "other"]
MODEL = "llama3.1:8b"
CACHE = Path(__file__).parent / "data" / "llm_cache.jsonl"

PROMPT = """Classify who submitted a public comment on an EPA rule, from the submitter name alone.
Categories:
- regulated_industry: companies, trade/industry associations, chambers of commerce, and utilities or water/sewer systems,
  authorities, districts and water companies (public or private), automakers, dealers, fuel and chemical producers
- government: state, local, tribal or federal governments and agencies acting as governments (not their utilities),
  legislators, attorneys general, groups of governments or officials
- advocacy: environmental, public-health, consumer, labor, faith, community and justice organizations, and their coalitions
- academic: universities, researchers, research institutes without an advocacy mission
- individual: a private person
- other: anything else or unclear
Examples: "American Water Works Association (AWWA)" -> regulated_industry; "Fairfax Water" -> regulated_industry;
"California State Water Resources Control Board" -> government; "Earthjustice et al." -> advocacy;
"Alliance for Automotive Innovation" -> regulated_industry; "Harvard T.H. Chan School of Public Health" -> academic.
Answer as JSON: {"type": "<category>"}
Submitter: """


def parse_label(raw: str) -> str:
    try:
        t = json.loads(raw).get("type", "")
    except (json.JSONDecodeError, AttributeError):
        return "other"
    t = re.sub(r"[\s-]+", "_", str(t).strip().lower())
    return t if t in TYPES else "other"


def _load_cache() -> dict:
    if not CACHE.exists():
        return {}
    return {r["key"]: r["reply"] for r in map(json.loads, CACHE.read_text().splitlines())}


_cache = None


def ollama(prompt: str) -> str:
    global _cache
    if _cache is None:
        _cache = _load_cache()
    key = hashlib.sha256(f"{MODEL}|{prompt}".encode()).hexdigest()
    if key not in _cache:
        body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False, "format": "json",
                           "options": {"temperature": 0, "seed": 0}})
        out = subprocess.run(["curl", "-sf", "localhost:11434/api/generate", "-d", body],
                             capture_output=True, text=True, check=True).stdout
        _cache[key] = json.loads(out)["response"]
        CACHE.parent.mkdir(exist_ok=True)
        with CACHE.open("a") as f:
            f.write(json.dumps({"key": key, "reply": _cache[key]}) + "\n")
    return _cache[key]


def llm_type(name: str) -> str:
    return parse_label(ollama(PROMPT + name))


LONG_FILING = 2000


def commenter_type(submitter: str, is_org: bool, n_chars: int, llm=llm_type, overrides: dict | None = None) -> str:
    """Reviewed overrides first; organizations and any long filing go to the model; short personal comments are individuals."""
    if overrides and submitter in overrides:
        return overrides[submitter]
    if submitter == "Anonymous":
        return "individual"
    return llm(submitter) if is_org or n_chars > LONG_FILING else "individual"
