"""Understanding a question: language, tests mentioned, and time focus.

Used by patient retrieval (which tests and dates to fetch), knowledge retrieval (English
expansion of Hindi/Hinglish questions) and generation (which language to answer in).
Everything here is rule-based and deterministic, so it can be tested exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from app.extraction.normalizer import TEST_ALIASES

Language = str  # "en" | "hi" | "hinglish"

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")

# Common romanised-Hindi words. Two or more in a Latin-script question -> Hinglish.
HINGLISH_WORDS = frozenset(
    """kya kyu kyun kaise kaisa kaisi kab kitna kitni kitne mera meri mere mujhe mujhko
    hai h hain tha thi ho hoga hogi raha rahi rahe hua hui hue ka ki ke ko se mein
    par aur ya nahi nahin bhi sabse zyada jyada kam badha badhi badh ghata ghati ghat
    batao bataiye btao samjhao matlab wala wali wale pichla pichli pichle pehla pehli
    aakhri akhri abhi ab saal mahine khoon theek karta karti karte hota hoti hote
    kaam jaanch kyunki dikhata dikhati zaroori chahiye""".split()
)

# Hindi (Devanagari) and Hinglish words for tests -> standard test names.
LOCAL_TEST_TERMS: dict[str, tuple[str, ...]] = {
    "हीमोग्लोबिन": ("hemoglobin",),
    "हिमोग्लोबिन": ("hemoglobin",),
    "खून की कमी": ("hemoglobin",),
    "khoon ki kami": ("hemoglobin",),
    "khoon": ("hemoglobin",),
    "खून": ("hemoglobin",),
    "फेरिटिन": ("ferritin",),
    "प्लेटलेट": ("platelets",),
    "विटामिन": ("vitamin_d", "vitamin_b12"),
    "आयरन": ("ferritin",),
    "शुगर": ("glucose_fasting", "glucose", "glucose_random", "glucose_postprandial", "hba1c"),
    "sugar": ("glucose_fasting", "glucose", "glucose_random", "glucose_postprandial", "hba1c"),
    "शर्करा": ("glucose_fasting", "glucose", "glucose_random", "glucose_postprandial"),
    "ग्लूकोज": ("glucose_fasting", "glucose", "glucose_random", "glucose_postprandial"),
    "fasting": ("glucose_fasting",),
    "फास्टिंग": ("glucose_fasting",),
    "एचबीए1सी": ("hba1c",),
    "थायराइड": ("tsh", "t3", "t4"),
    "thyroid": ("tsh", "t3", "t4"),
    "विटामिन डी": ("vitamin_d",),
    "विटामिन बी12": ("vitamin_b12",),
    "कोलेस्ट्रॉल": ("cholesterol_total",),
    "cholesterol": ("cholesterol_total",),
    "क्रिएटिनिन": ("creatinine",),
    "kidney": ("creatinine", "urea"),
    "गुर्दे": ("creatinine", "urea"),
    "किडनी": ("creatinine", "urea"),
    "liver": ("alt", "ast", "alp", "bilirubin_total"),
    "लिवर": ("alt", "ast", "alp", "bilirubin_total"),
}

# English display names used to expand non-English questions for knowledge search.
DISPLAY_NAMES: dict[str, str] = {
    "hemoglobin": "haemoglobin hemoglobin Hb anaemia",
    "ferritin": "ferritin iron stores",
    "glucose_fasting": "fasting blood glucose sugar",
    "glucose": "blood glucose sugar",
    "glucose_random": "random blood glucose",
    "glucose_postprandial": "post-prandial blood glucose",
    "hba1c": "HbA1c glycated haemoglobin average blood sugar",
    "tsh": "TSH thyroid stimulating hormone thyroid",
    "t3": "T3 thyroid hormone",
    "t4": "T4 thyroxine thyroid hormone",
    "vitamin_d": "vitamin D 25-hydroxy vitamin D",
    "vitamin_b12": "vitamin B12",
    "cholesterol_total": "total cholesterol lipid profile",
    "creatinine": "creatinine kidney function",
    "urea": "urea kidney function",
}

# Short aliases that are also ordinary words in English or Hinglish ("na" = no).
_AMBIGUOUS_ALIASES = frozenset({"na", "k", "cl", "ca", "fe"})


class TimeFocus(str, Enum):
    ANY = "any"
    LATEST = "latest"
    FIRST = "first"
    HIGHEST = "highest"
    LOWEST = "lowest"
    TREND = "trend"


_TIME_WORDS: list[tuple[TimeFocus, tuple[str, ...]]] = [
    (
        TimeFocus.HIGHEST,
        (
            "highest",
            "maximum",
            "max",
            "peak",
            "sabse zyada",
            "sabse jyada",
            "सबसे ज्यादा",
            "सबसे अधिक",
            "सबसे ज़्यादा",
        ),
    ),
    (TimeFocus.LOWEST, ("lowest", "minimum", "sabse kam", "सबसे कम")),
    (
        TimeFocus.TREND,
        (
            "trend",
            "over time",
            "changed",
            "change",
            "progress",
            "badla",
            "badal",
            "badha",
            "ghata",
            "improve",
            "improved",
            "बदला",
            "बदल",
            "बढ़",
            "घट",
            "रुझान",
            "समय के साथ",
        ),
    ),
    (TimeFocus.FIRST, ("first", "earliest", "pehli", "pehla", "पहली", "पहला")),
    (
        TimeFocus.LATEST,
        (
            "latest",
            "last",
            "recent",
            "most recent",
            "current",
            "now",
            "abhi",
            "aakhri",
            "akhri",
            "pichli",
            "pichla",
            "हाल",
            "आखिरी",
            "पिछली",
            "पिछला",
            "अभी",
            "नवीनतम",
        ),
    ),
]


_SELF_WORDS = re.compile(
    r"\b(my|me|i|mine|mera|meri|mere|mujhe|mujhko|maine)\b|मेरा|मेरी|मेरे|मुझे|मैं", re.I
)
_POINT_FOCUS = frozenset({TimeFocus.LATEST, TimeFocus.FIRST, TimeFocus.HIGHEST, TimeFocus.LOWEST})


# Words that ask what something means in general (the part General RAG can answer).
_GENERAL_CUES = re.compile(
    r"\b(mean|means|meaning|generally|usually|why|explain|important|"
    r"show|shows|measure|matlab|aam taur|kyun|kyu|kya hota|dikhata|dikhati|zaroori)\b"
    r"|मतलब|आमतौर|क्यों|क्या होता|दिखाता|ज़रूरी|जरूरी",
    re.I,
)


def refers_to_self(text: str) -> bool:
    return bool(_SELF_WORDS.search(text))


@dataclass
class QueryAnalysis:
    text: str
    language: Language
    tests: list[str] = field(default_factory=list)
    time_focus: TimeFocus = TimeFocus.ANY
    years: list[int] = field(default_factory=list)
    expanded: str = ""  # English-leaning text for knowledge retrieval

    @property
    def asks_personal_value(self) -> bool:
        """A question about a specific value in the person's own records, e.g.
        "What was my vitamin D in 2019?" - general knowledge cannot answer it."""
        return refers_to_self(self.text) and (bool(self.years) or self.time_focus in _POINT_FOCUS)

    @property
    def asks_general_meaning(self) -> bool:
        """Also asks what something means in general ("... and what does it mean?")."""
        return bool(_GENERAL_CUES.search(self.text))

    @property
    def date_range(self) -> tuple[date | None, date | None]:
        if not self.years:
            return None, None
        return date(min(self.years), 1, 1), date(max(self.years), 12, 31)


def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\u0900-\u097F]+", " ", text)
    collapsed = re.sub(r"\s+", " ", text).strip()
    return f" {collapsed} "


def detect_language(text: str) -> Language:
    devanagari = len(_DEVANAGARI.findall(text))
    latin = len(_LATIN.findall(text))
    if devanagari and devanagari >= latin * 0.5:
        return "hi"
    words = _norm(text).split()
    if sum(w in HINGLISH_WORDS for w in words) >= 2:
        return "hinglish"
    return "en"


def _alias_index() -> list[tuple[str, str]]:
    pairs = []
    for test, aliases in TEST_ALIASES.items():
        for alias in [test.replace("_", " "), *aliases]:
            key = _norm(alias).strip()
            if key and key not in _AMBIGUOUS_ALIASES:
                pairs.append((key, test))
    # Longest first, so "vitamin d" wins over "d", "glucose fasting" over "glucose".
    return sorted(set(pairs), key=lambda p: -len(p[0]))


_ALIASES = _alias_index()


def detect_tests(text: str) -> list[str]:
    norm = _norm(text)
    found: list[str] = []
    consumed = norm
    for term, tests in sorted(LOCAL_TEST_TERMS.items(), key=lambda kv: -len(kv[0])):
        key = _norm(term)
        if key in consumed:
            consumed = consumed.replace(key, " ")
            found.extend(t for t in tests if t not in found)
    for alias, test in _ALIASES:
        key = f" {alias} "
        if key in consumed:
            consumed = consumed.replace(key, " ")
            if test not in found:
                found.append(test)
    # Plain "glucose"/"sugar" questions should see the fasting series too, and vice versa.
    if "glucose" in found and "glucose_fasting" not in found:
        found.append("glucose_fasting")
    return found


def detect_time_focus(text: str) -> TimeFocus:
    norm = _norm(text)
    for focus, words in _TIME_WORDS:
        if any(_norm(w) in norm for w in words):
            return focus
    return TimeFocus.ANY


def detect_years(text: str) -> list[int]:
    return sorted({int(y) for y in re.findall(r"\b(19[5-9]\d|20\d\d)\b", text)})


def analyse_query(text: str) -> QueryAnalysis:
    language = detect_language(text)
    tests = detect_tests(text)
    expansion = " ".join(DISPLAY_NAMES.get(t, t.replace("_", " ")) for t in tests)
    return QueryAnalysis(
        text=text,
        language=language,
        tests=tests,
        time_focus=detect_time_focus(text),
        years=detect_years(text),
        expanded=f"{text} {expansion}".strip() if language != "en" or expansion else text,
    )
