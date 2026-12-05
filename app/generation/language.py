"""Fixed phrases in English, Hindi and Hinglish (Milestone 9).

Abstentions and disclaimers are fixed text, not model output, so they are always
correct and can be detected exactly by the evaluation.
"""

from __future__ import annotations

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi (Devanagari script)", "hinglish": "Hinglish"}

LANGUAGE_INSTRUCTIONS = {
    "en": "Answer in clear, simple English.",
    "hi": "Answer in simple Hindi written in Devanagari script. Keep test names, numbers and "
    "units exactly as they appear in the evidence (for example 'HbA1c', '13.2 g/dL').",
    "hinglish": "Answer in Hinglish: Hindi written in the Latin alphabet, mixed naturally with "
    "English medical terms, the way people in India chat (for example 'Aapka Hb 13.2 g/dL "
    "hai'). Keep numbers and units exactly as in the evidence.",
}

ABSTAIN = {
    "en": "I don't have enough evidence to answer this reliably.",
    "hi": "इस प्रश्न का भरोसेमंद उत्तर देने के लिए मेरे पास पर्याप्त प्रमाण नहीं है।",
    "hinglish": "Iska bharosemand jawab dene ke liye mere paas kaafi evidence nahi hai.",
}

ABSTAIN_REASONS = {
    "no_patient_records": {
        "en": "No matching records were found in your reports.",
        "hi": "आपकी रिपोर्टों में इससे मेल खाता कोई रिकॉर्ड नहीं मिला।",
        "hinglish": "Aapki reports mein isse match karta koi record nahi mila.",
    },
    "no_knowledge": {
        "en": "The medical knowledge base does not cover this question.",
        "hi": "चिकित्सा ज्ञान-आधार में इस प्रश्न की जानकारी नहीं है।",
        "hinglish": "Medical knowledge base mein is sawaal ki jaankari nahi hai.",
    },
    "no_evidence": {
        "en": "Neither your reports nor the medical knowledge base cover this question.",
        "hi": "न आपकी रिपोर्टों में और न ही चिकित्सा ज्ञान-आधार में इसकी जानकारी है।",
        "hinglish": "Na aapki reports mein aur na hi knowledge base mein iski jaankari hai.",
    },
    "needs_patient_records": {
        "en": "This configuration uses general medical knowledge only and cannot see your reports.",
        "hi": "यह विन्यास केवल सामान्य चिकित्सा जानकारी का उपयोग करता है और आपकी रिपोर्ट नहीं देख सकता।",
        "hinglish": "Ye configuration sirf general medical knowledge use karta hai, aapki "
        "reports nahi dekh sakta.",
    },
    "unsupported_answer": {
        "en": "The generated answer could not be matched to the evidence, so it was withheld.",
        "hi": "बनाया गया उत्तर प्रमाण से मेल नहीं खाया, इसलिए उसे रोक दिया गया।",
        "hinglish": "Bana hua jawab evidence se match nahi hua, isliye use roka gaya.",
    },
}

DISCLAIMER = {
    "en": "This is information from your records and general medical knowledge, not a "
    "diagnosis. Please discuss your results with a qualified doctor.",
    "hi": "यह आपके रिकॉर्ड और सामान्य चिकित्सा जानकारी पर आधारित है, निदान नहीं है। कृपया अपने "
    "परिणामों के बारे में योग्य डॉक्टर से बात करें।",
    "hinglish": "Ye aapke records aur general medical jaankari par based hai, diagnosis nahi "
    "hai. Apne results ke baare mein kisi qualified doctor se baat karein.",
}

SECTION_HEADERS = {
    "records": {
        "en": "From your reports:",
        "hi": "आपकी रिपोर्टों से:",
        "hinglish": "Aapki reports se:",
    },
    "knowledge": {
        "en": "General medical information:",
        "hi": "सामान्य चिकित्सा जानकारी:",
        "hinglish": "General medical jaankari:",
    },
}


def text(table: dict[str, str], language: str) -> str:
    return table.get(language, table["en"])
