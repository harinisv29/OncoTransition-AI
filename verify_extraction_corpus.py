"""Frozen synthetic extraction corpus and evaluation for the local application."""
import argparse
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import ProxyHandler,Request,build_opener

from verify_clinical_extraction import make_docx


@dataclass
class Case:
    name: str
    kind: str
    lines: list[str]
    expected: dict
    conflicts: set[str]


REGIMENS = (
    ("ER-positive, PR-positive and HER2-negative", "letrozole and ribociclib", "HR+/HER2-", "Endocrine + CDK4/6"),
    ("ER 0%, PR 0% and HER2 IHC 3+", "docetaxel, trastuzumab and pertuzumab", "HER2+", "HER2-directed"),
    ("triple-negative", "paclitaxel and pembrolizumab", "Triple negative", "Chemo + immunotherapy"),
    ("HR-positive / HER2-negative", "fulvestrant alone", "HR+/HER2-", "Endocrine"),
    ("HER2 IHC 3+", "trastuzumab and vinorelbine", "HER2+", "HER2-directed"),
    ("triple-negative", "capecitabine alone", "Triple negative", "Chemotherapy"),
)
RESPONSES=(("stable disease","SD"),("partial response","PR"),("complete response","CR"),("progressive disease","PD"))
LABS=(("CA 15-3","marker_change","U/mL"),("Albumin","albumin","g/L"),("Haemoglobin","haemoglobin","g/dL"))


def corpus(split):
    """Development and held-out use different layout and phrasing families."""
    held=split=="held-out"
    for i in range(24 if held else 30):
        tag=f"QA-{'HOLD' if held else 'DEV'}-{i+1:03d}"
        receptor,drugs,subtype,regimen=REGIMENS[i%len(REGIMENS)]
        response,response_code=RESPONSES[i%4]
        prior,prior_code=RESPONSES[(i+1)%4]
        age=44+i
        current_ecog=(i%3)+1
        previous_ecog=current_ecog if i%2==0 else current_ecog-1
        grade=i%3
        current_marker=60+i
        prior_marker=80+i
        hb=round(10.4+i*.1,1)
        albumin=33+i%10
        contradiction=i%7==6
        incomplete=i%6==5
        no_bone=i%3!=1
        diagnosis="10 January 2026"; start="24 January 2026"; visit="08 Dec 2026"; previous="06 Oct 2026"
        expected={"reference":tag,"landmark":"2026-12-08","age":age,"treatment_start":"2026-01-24",
                  "line_days":(date(2026,12,8)-date(2026,1,24)).days,
                  "metastatic_days":(date(2026,12,8)-date(2026,1,10)).days,"ecog":current_ecog,
                  "ecog_change":current_ecog-previous_ecog,"toxicity":grade,"subtype":subtype,"regimen":regimen,
                  "response":response_code,"previous_response":prior_code,"hospitalizations":0,
                  "liver":"Yes","marker_change":(current_marker-prior_marker)/prior_marker,
                  "albumin":albumin,"haemoglobin":hb}
        conflicts=set()
        if no_bone:
            expected.update(bone="No",sites=2)
            staging="Documented metastatic sites are liver and lung only; no bone metastases identified." if not held else "Confirmed distant metastatic sites: lung, liver only. No evidence of osseous metastases."
        elif incomplete:
            staging="Known hepatic metastases; possible bone metastases remain under investigation."
        else:
            staging="Confirmed liver metastases and known osseous metastases; 2 distinct metastatic organ sites."
            expected.update(bone="Yes",sites=2)
        if incomplete:
            for field in ("previous_response","toxicity","marker_change"):
                expected.pop(field)
        if contradiction:
            expected.pop("ecog"); expected.pop("ecog_change")
            conflicts.add("ecog")
        lines=[
            "FICTIONAL / NOT FOR CLINICAL USE",f"MRN: {tag}",f"Encounter: {visit}",
            f"Age / sex: {age} years / Female" if not held else f"Follow-up for a {age}-year-old patient.",
            "Oncology history",
            f"Metastatic breast carcinoma diagnosed on {diagnosis}. Receptor studies show {receptor}.",
            staging,
            f"First-line systemic treatment with {drugs} commenced on {start}.",
            "Interval assessment",
            f"ECOG performance status remains {current_ecog}, unchanged from the prior assessment." if current_ecog==previous_ecog
            else f"ECOG PS: {current_ecog}, previously {previous_ecog}.",
            "No hospital admissions in the preceding 90 days.",
        ]
        if not incomplete:
            lines.append(f"Documented treatment-related neuropathy (CTCAE grade {grade}).")
        if contradiction:
            lines.append(f"ECOG: {current_ecog+1}. Separate score for the same visit; discrepancy unresolved.")
        lines.append(f"Overall response documented as {response}." if not held else f"Overall assessment: {response} per RECIST.")
        if not incomplete:
            lines.append(f"Prior overall response was {prior}." if not held else f"At the previous review, the overall response was {prior}.")
        if held and i%2:
            lines.append(f"Specimen collected {visit}")
            lines.extend([f"Serum albumin: {albumin/10:.1f} g/dL.",f"Hgb: {hb*10:.0f} g/L."])
            if not incomplete:
                direction="fell" if current_marker<prior_marker else "changed"
                lines.append(f"CA15-3 {direction} from {prior_marker} U/mL to {current_marker} U/mL.")
        else:
            lines.append("Laboratory comparison")
            header=["Units",visit,previous] if held else [previous,visit,"Units"]
            lines.append(" | ".join(["Assay" if held else "Investigation",*header]))
            values=((prior_marker if not incomplete else "—",current_marker),(albumin-2,albumin),(round(hb-.3,1),hb))
            for ((label,_,unit),(old,new)) in zip(LABS,values):
                cells=[unit,new,old] if held else [old,new,unit]
                lines.append(" | ".join(map(str,[label,*cells])))
        yield Case(tag+".docx" if i%2 else tag+".pdf","docx" if i%2 else "pdf",lines,expected,conflicts)


def make_pdf(lines):
    """Create a one-page PDF with positioned columns using standard PDF operators."""
    def escaped(value):
        return value.replace("\\","\\\\").replace("(","\\(").replace(")","\\)").encode("cp1252",errors="replace")
    commands=[]
    y=770
    for line in lines:
        cells=line.split(" | ")
        for index,value in enumerate(cells):
            x=48 if index==0 else 210+(index-1)*112
            commands.append(f"BT /F1 9 Tf 1 0 0 1 {x} {y} Tm (".encode()+escaped(value)+b") Tj ET\n")
        y-=17
    stream=b"".join(commands)
    objects=[b"<< /Type /Catalog /Pages 2 0 R >>",b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
             b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
             b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
             b"<< /Length "+str(len(stream)).encode()+b" >>\nstream\n"+stream+b"endstream"]
    file=BytesIO();file.write(b"%PDF-1.4\n")
    offsets=[]
    for i,obj in enumerate(objects,1):
        offsets.append(file.tell());file.write(str(i).encode()+b" 0 obj\n"+obj+b"\nendobj\n")
    start=file.tell()
    file.write(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:file.write(f"{offset:010d} 00000 n \n".encode())
    file.write(f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return file.getvalue()


def cases_hash(split):
    payload=[[case.name,case.kind,case.lines,case.expected,sorted(case.conflicts)] for case in corpus(split)]
    return sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

FROZEN_HASHES={
    "development":"a2c2b02956c86bc75251f1409995d7ef0881aa0e4ad7ed5b81f6c0269e50807f",
    "held-out":"52f8051eb38c9e8b19f657e3bc74ce3ae30c1726fd4b123ed6a2fa4f1d97cfda",
}


def assess(results,include_metadata=True):
    correct=proposed=expected=unsupported=missing_ok=missing_total=0
    numeric_good=numeric_total=category_good=category_total=cited=citation_total=0
    conflict_good=conflict_total=0
    field_errors={}
    for case,result,pages in results:
        fields=result["fields"]
        reference=case.expected if include_metadata else {key:value for key,value in case.expected.items() if key in fields}
        values={field:entry["value"] for field,entry in fields.items() if entry["value"] is not None}
        sources={key:entry["sources"] for key,entry in fields.items()}
        for key,entries in (result["metadata"].items() if include_metadata else []):
            candidates={row["value"] for row in entries}
            if len(candidates)==1:values[key]=next(iter(candidates))
            sources[key]=entries
        for key,value in reference.items():
            expected+=1
            found=values.get(key)
            equal=(abs(found-value)<1e-8 if isinstance(value,(int,float)) and isinstance(found,(int,float)) else found==value)
            correct+=equal
            if not equal:
                errors=field_errors.setdefault(key,{"missing":0,"wrong":0})
                errors["missing" if found is None else "wrong"]+=1
            if isinstance(value,(int,float)):numeric_total+=1;numeric_good+=equal
            elif key in {"subtype","regimen","response","previous_response","liver","bone"}:category_total+=1;category_good+=equal
        proposed+=len(values)
        unsupported+=len(values.keys()-reference.keys())
        vocabulary=set(fields)|({"reference","landmark","treatment_start"} if include_metadata else set())
        for key in vocabulary-reference.keys()-case.conflicts:
            missing_total+=1;missing_ok+=key not in values
        for key in case.conflicts:
            conflict_total+=1;conflict_good+=fields[key]["status"]=="conflicting"
        for key in values:
            entries=sources[key];citation_total+=1
            cited+=bool(entries) and all(1<=source["page"]<=len(pages) and all(
                " ".join(source[part].split()) in " ".join(pages[source["page"]-1].split())
                for part in ("passage","header_passage") if part in source
            ) for source in entries)
    precision=correct/proposed if proposed else 0
    recall=correct/expected if expected else 0
    return {"precision":precision,"recall":recall,"f1":2*precision*recall/(precision+recall) if precision+recall else 0,
            "correct":correct,"expected":expected,"proposed":proposed,"numeric_correctness":numeric_good/numeric_total,
            "category_accuracy":category_good/category_total,"citation_correctness":cited/citation_total,
            "unsupported_rate":unsupported/proposed,"missing_detection":missing_ok/missing_total,
            "conflict_detection":conflict_good/conflict_total,"field_errors":field_errors}


def main():
    from transition_app import parse_document
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",default="http://127.0.0.1:8000")
    parser.add_argument("--split",choices=("development","held-out"),required=True)
    parser.add_argument("--rules-only",action="store_true")
    args=parser.parse_args()
    if cases_hash(args.split)!=FROZEN_HASHES[args.split]:
        raise RuntimeError("The frozen fixture definition changed.")
    http=build_opener(ProxyHandler({}))
    results=[];model_status={}
    for case in corpus(args.split):
        payload=make_pdf(case.lines) if case.kind=="pdf" else make_docx(case.lines)
        query=urlencode({"name":case.name,"kind":case.kind,"llm":str(not args.rules_only).lower()})
        with http.open(Request(args.base+"/api/transition/extract?"+query,data=payload,method="POST"),timeout=240) as response:
            result=json.load(response)
        status=result["extraction"]["llm_status"]
        model_status[status]=model_status.get(status,0)+1
        results.append((case,result,parse_document(payload,case.kind)))
    print(json.dumps({"split":args.split,"corpus_sha256":cases_hash(args.split),"documents":len(results),
                      "model_status":model_status,"all_fields":assess(results),"model_fields_only":assess(results,False)},indent=2))
    if not args.rules_only and model_status.get("completed",0)+model_status.get("partial",0)!=len(results):
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
