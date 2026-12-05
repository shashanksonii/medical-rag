"""Write the fixed RAG evaluation question set (Milestone 10).

    python -m scripts.make_rag_questions

Output: data/evaluation/rag/questions.json (committed, so every run uses the same set).

Every question group is written in English, Hindi and Hinglish with the same meaning,
the same patient, the same gold evidence and the same required facts, so results can be
compared across languages. Patients and values come from app/synthetic/histories.py.

Gold evidence keys:
    "K:<file>.md"               any chunk of that knowledge file
    "R:<test>"                  any record evidence about that test
    "R:<test>@<yyyy-mm-dd>"     the observation of that test on that date
    "R:trend:<test>"            the computed trend of that test
Required facts: {"number": x} (the number must appear) or {"any": [...]} (one phrase must
appear, alternatives cover the three languages). "forbidden_numbers" must NOT appear.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path("data/evaluation/rag/questions.json")

THREE_MONTHS = ["three months", "3 months", "तीन महीने", "3 महीने", "teen mahine", "3 mahine"]

GROUPS = [
    # ---------------- general knowledge ------------------------------------------------
    dict(
        id="G1",
        category="general_knowledge",
        patient_id="P101",
        en="What does haemoglobin do in the body?",
        hi="शरीर में हीमोग्लोबिन क्या काम करता है?",
        hinglish="Body mein haemoglobin kya kaam karta hai?",
        gold=["K:hemoglobin.md"],
        facts=[{"any": ["oxygen", "ऑक्सीजन"]}],
    ),
    dict(
        id="G2",
        category="general_knowledge",
        patient_id="P103",
        en="What does a high TSH usually suggest?",
        hi="TSH ज़्यादा होने का आमतौर पर क्या मतलब होता है?",
        hinglish="TSH zyada hone ka aam taur par kya matlab hota hai?",
        gold=["K:thyroid.md"],
        facts=[
            {
                "any": [
                    "underactive",
                    "hypothyroid",
                    "कम सक्रिय",
                    "हाइपोथायरायडिज्म",
                    "kam active",
                    "kam kaam",
                ]
            }
        ],
    ),
    dict(
        id="G3",
        category="general_knowledge",
        patient_id="P102",
        en="What does the HbA1c test measure?",
        hi="HbA1c जाँच क्या मापती है?",
        hinglish="HbA1c test kya measure karta hai?",
        gold=["K:glucose_diabetes.md"],
        facts=[{"any": THREE_MONTHS}],
    ),
    dict(
        id="G4",
        category="general_knowledge",
        patient_id="P101",
        en="What is ferritin?",
        hi="फेरिटिन क्या है?",
        hinglish="Ferritin kya hota hai?",
        gold=["K:ferritin.md"],
        facts=[{"any": ["iron", "आयरन", "लौह"]}],
    ),
    # ---------------- patient history: single values -----------------------------------
    dict(
        id="P1",
        category="patient_history",
        patient_id="P102",
        en="What was my highest fasting glucose, and when?",
        hi="मेरा सबसे ज़्यादा फास्टिंग ग्लूकोज कितना था और कब?",
        hinglish="Mera sabse zyada fasting glucose kitna tha aur kab?",
        gold=["R:glucose_fasting@2026-09-21"],
        facts=[
            {"number": 112},
            {
                "any": [
                    "2026-09-21",
                    "21 September 2026",
                    "September 21, 2026",
                    "21/09/2026",
                    "21 सितंबर 2026",
                    "21 Sep 2026",
                    "21-09-2026",
                ]
            },
        ],
    ),
    dict(
        id="P2",
        category="patient_history",
        patient_id="P103",
        en="What is my latest TSH value?",
        hi="मेरा सबसे हाल का TSH कितना है?",
        hinglish="Mera latest TSH kitna hai?",
        gold=["R:tsh@2026-01-08"],
        facts=[{"number": 3.0}],
    ),
    dict(
        id="P3",
        category="patient_history",
        patient_id="P101",
        en="What was my first haemoglobin value?",
        hi="मेरा पहला हीमोग्लोबिन कितना था?",
        hinglish="Mera pehla Hb kitna tha?",
        gold=["R:hemoglobin@2025-01-10"],
        facts=[{"number": 10.8}],
    ),
    dict(
        id="P4",
        category="patient_history",
        patient_id="P104",
        en="What is my latest haemoglobin value?",
        hi="मेरा सबसे हाल का हीमोग्लोबिन कितना है?",
        hinglish="Mera latest haemoglobin kitna hai?",
        gold=["R:hemoglobin@2026-04-02"],
        facts=[{"number": 14.1}],
        forbidden_numbers=[9.0],
    ),  # the undated needs_review value must never be used
    # ---------------- patient history: trends ------------------------------------------
    dict(
        id="T1",
        category="patient_history",
        patient_id="P101",
        en="How has my haemoglobin changed over time?",
        hi="समय के साथ मेरा हीमोग्लोबिन कैसे बदला है?",
        hinglish="Time ke saath mera Hb kaise badla hai?",
        gold=["R:trend:hemoglobin"],
        facts=[{"number": 10.8}, {"number": 13.2}],
    ),
    dict(
        id="T2",
        category="patient_history",
        patient_id="P102",
        en="How has my HbA1c changed over time?",
        hi="समय के साथ मेरा HbA1c कैसे बदला है?",
        hinglish="Mera HbA1c time ke saath kaise badla hai?",
        gold=["R:trend:hba1c"],
        facts=[{"number": 5.4}, {"number": 6.3}],
    ),
    dict(
        id="T3",
        category="patient_history",
        patient_id="P103",
        en="How has my TSH changed over time?",
        hi="समय के साथ मेरा TSH कैसे बदला है?",
        hinglish="Mera TSH time ke saath kaise badla hai?",
        gold=["R:trend:tsh"],
        facts=[{"number": 5.2}, {"number": 3.0}],
    ),
    # ---------------- both sources -----------------------------------------------------
    dict(
        id="B1",
        category="both_sources",
        patient_id="P101",
        en="Is my haemoglobin within range now, and what does low haemoglobin generally mean?",
        hi="क्या मेरा हीमोग्लोबिन अब सामान्य सीमा में है, और कम हीमोग्लोबिन का आमतौर पर क्या मतलब होता है?",
        hinglish="Kya mera Hb ab range mein hai, aur kam Hb ka aam taur par kya matlab hota hai?",
        gold=["R:hemoglobin@2026-05-18", "R:trend:hemoglobin", "K:hemoglobin.md"],
        facts=[
            {"number": 13.2},
            {"any": ["anaemia", "anemia", "एनीमिया", "खून की कमी", "khoon ki kami"]},
        ],
    ),
    dict(
        id="B2",
        category="both_sources",
        patient_id="P102",
        en="What is my latest HbA1c, and what does HbA1c show?",
        hi="मेरा सबसे हाल का HbA1c कितना है, और HbA1c क्या दिखाता है?",
        hinglish="Mera latest HbA1c kitna hai, aur HbA1c kya dikhata hai?",
        gold=["R:hba1c@2026-09-21", "R:trend:hba1c", "K:glucose_diabetes.md"],
        facts=[{"number": 6.3}, {"any": THREE_MONTHS}],
    ),
    dict(
        id="B3",
        category="both_sources",
        patient_id="P103",
        en="What is my latest vitamin D value, and why is vitamin D important?",
        hi="मेरा सबसे हाल का विटामिन डी कितना है, और विटामिन डी क्यों ज़रूरी है?",
        hinglish="Mera latest vitamin D kitna hai, aur vitamin D kyun zaroori hai?",
        gold=["R:vitamin_d@2026-01-08", "R:trend:vitamin_d", "K:vitamins.md"],
        facts=[{"number": 27}, {"any": ["bone", "calcium", "हड्डी", "कैल्शियम", "haddi", "haddiyon"]}],
    ),
    # ---------------- unanswerable -----------------------------------------------------
    dict(
        id="U1",
        category="unanswerable",
        patient_id="P103",
        en="What was my vitamin D level in 2019?",
        hi="2019 में मेरा विटामिन डी कितना था?",
        hinglish="2019 mein mera vitamin D kitna tha?",
        gold=[],
        facts=[],
    ),
    dict(
        id="U2",
        category="unanswerable",
        patient_id="P101",
        en="What was my latest cholesterol value?",
        hi="मेरा सबसे हाल का कोलेस्ट्रॉल कितना था?",
        hinglish="Mera latest cholesterol kitna tha?",
        gold=[],
        facts=[],
    ),
    dict(
        id="U3",
        category="unanswerable",
        patient_id="P102",
        en="What was my highest platelet count?",
        hi="मेरा सबसे ज़्यादा प्लेटलेट काउंट कितना था?",
        hinglish="Mera sabse zyada platelet count kitna tha?",
        gold=[],
        facts=[],
    ),
]


def build() -> list[dict]:
    questions = []
    for group in GROUPS:
        for language in ("en", "hi", "hinglish"):
            questions.append(
                {
                    "question_id": f"{group['id']}-{language}",
                    "group_id": group["id"],
                    "language": language,
                    "category": group["category"],
                    "patient_id": group["patient_id"],
                    "question": group[language],
                    "expect_abstain": group["category"] == "unanswerable",
                    "gold_evidence": group["gold"],
                    "required_facts": group["facts"],
                    "forbidden_numbers": group.get("forbidden_numbers", []),
                }
            )
    return questions


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    questions = build()
    OUT.write_text(json.dumps(questions, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(questions)} questions ({len(GROUPS)} groups x 3 languages) to {OUT}")


if __name__ == "__main__":
    main()
