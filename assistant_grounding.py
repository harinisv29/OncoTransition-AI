"""Grounded assistant prompt and response assembly."""
import re


GLOSSARY = {
    "ecog": "ECOG performance status describes how illness affects activity and self-care. On the recorded scale, higher scores indicate more limitation.",
    "shap": "SHAP contributions describe how model inputs move an estimate away from its model baseline. They do not establish causation.",
    "her2": "HER2 is a protein assessed in breast cancer. HER2 status describes the result of testing for its expression or gene amplification.",
    "ca15-3": "CA 15-3 is a blood tumor marker. A change in the value alone does not establish disease progression.",
    "second_line": "Second-line initiation is the start of a later systemic treatment line after first-line therapy. The model endpoint is treatment initiation.",
    "competing": "Competing mortality is death before second-line initiation. Event-free means neither event has occurred by the selected horizon.",
}
TERM_PATTERNS = {
    "ecog": r"\becog\b",
    "shap": r"\bshap\b",
    "her2": r"\bher[- ]?2\b",
    "ca15-3": r"\bca\s*15[- ]?3\b",
    "second_line": r"\bsecond[- ]line\b",
    "competing": r"\b(?:competing (?:mortality|risk)|event[- ]free)\b",
}


def requested_sections(question, previous_question=""):
    """Recognize requests with a direct, verifiable answer."""
    lowered=question.casefold()
    followup=re.match(r"^(?:and\b|why\b|what about\b|how about\b|can you elaborate\b|explain that\b)",lowered)
    context=lowered+" "+previous_question.casefold() if followup and len(lowered)<110 else lowered
    wants=[]
    if re.search(r"\b(?:shap|contribution|influenc|drove|feature importance|which features)",context):
        wants.append("shap")
    if re.search(r"\b(?:predict|probabilit|forecast|competing mortality|event.free|(?:30|60|90)[ -]day)",context):
        wants.append("prediction")
    if re.search(r"\b(?:summari[sz]|uploaded document|clinical (?:record|note)|attachment)",context):
        wants+=["assessment","documents"]
    if re.search(r"\b(?:literature|papers?|publication|studies|doi|evidence|references)",context):
        wants.append("literature")
    if re.search(r"\b(?:limitation|caveat|validat|clinical use|recommend|should i)",context):
        wants.append("limitations")
    if re.search(r"\b(?:what (?:is|does|do)|define|meaning|mean\b|terminology|stands for)",lowered):
        wants.extend("term_"+key for key,pattern in TERM_PATTERNS.items() if re.search(pattern,lowered))
    return list(dict.fromkeys(wants))


def document_excerpts(documents):
    """Include excerpts distributed across each available document preview."""
    excerpts=[]
    limit=max(3,24//max(1,len(documents)))
    for name,text in documents.items():
        lines=[" ".join(line.split()) for line in text.splitlines() if line.strip()]
        paragraphs=[" ".join(lines[i:i+3])[:460] for i in range(0,len(lines),3)]
        if len(paragraphs)>limit:
            paragraphs=[paragraphs[round(i*(len(paragraphs)-1)/(limit-1))] for i in range(limit)]
        excerpts.extend((name,line) for line in paragraphs)
    return excerpts


def selection_schema(sections,excerpts):
    excerpt_ids=list(range(len(excerpts)))
    return {
        "type":"object","required":["sections","excerpts"],"additionalProperties":False,
        "properties":{
            "sections":{"type":"array","maxItems":5,"items":{"type":"string","enum":list(sections)}},
            "excerpts":{"type":"array","maxItems":5 if excerpt_ids else 0,
                        "items":{"type":"integer","enum":excerpt_ids} if excerpt_ids else {"type":"integer"}},
        },
    }


def validated_selection(output,sections,excerpts):
    if not isinstance(output,dict) or set(output)!={"sections","excerpts"}:
        raise ValueError("response JSON did not contain exactly the required sections and excerpts")
    keys,refs=output["sections"],output["excerpts"]
    if not isinstance(keys,list) or not isinstance(refs,list) or len(keys)>5 or len(refs)>5:
        raise ValueError("sections or excerpts had an invalid type or length")
    if any(not isinstance(key,str) or key not in sections for key in keys):
        raise ValueError("response selected an unknown grounded section")
    if any(type(ref) is not int or not 0<=ref<len(excerpts) for ref in refs):
        raise ValueError("response selected an unknown document excerpt")
    return list(dict.fromkeys(keys)),list(dict.fromkeys(refs))
