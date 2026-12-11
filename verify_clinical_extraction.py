"""Compare actual local uploads against reviewed fictional field references."""
import argparse
from contextlib import contextmanager
from io import BytesIO
import json
import os
import shutil
import subprocess
from tempfile import TemporaryFile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener
from xml.sax.saxutils import escape
from zipfile import ZipFile


SAMPLE_REFERENCE = {
    "reference": "DEMO-MBC-001", "landmark": "2026-12-01", "treatment_start": "2026-03-01",
    "age": 58, "line_days": 275, "metastatic_days": 303, "ecog": 2, "ecog_change": 1,
    "toxicity": 2, "marker_change": .5, "albumin": 34, "haemoglobin": 10.8,
    "hospitalizations": 0, "subtype": "HR+/HER2-", "response": "PD",
    "liver": "Yes", "bone": "Yes", "regimen": "Endocrine + CDK4/6",
}
SECOND_SAMPLE_REFERENCE = {
    "reference":"DEMO-MBC-003","landmark":"2026-12-08","treatment_start":"2026-01-24",
    "age":63,"line_days":318,"metastatic_days":332,"sites":2,"ecog":1,"ecog_change":0,
    "toxicity":1,"marker_change":-.25,"albumin":39,"haemoglobin":11.9,"hospitalizations":0,
    "subtype":"HER2+","response":"SD","previous_response":"PR","liver":"Yes","bone":"No","regimen":"HER2-directed",
}
# Count, numeric symptom severity and prior overall response are unstated in the supplied PDFs.
CASES = [
    (
        "fictional-clinic-table.docx",
        [
            "FICTIONAL TEST FIXTURE | Oncology follow-up",
            "MRN: QA-TABLE-02",
            "Encounter date: 2026-04-01",
            "A 67-year-old patient was diagnosed with metastatic breast cancer on 01 Jan 2026.",
            "First-line treatment with anastrozole plus palbociclib started on 01 Feb 2026.",
            "Current overall response: stable disease. Previous overall response: partial response.",
            "ECOG PS: 1, previously 2. No hospital admissions during the past 90 days.",
            "Confirmed bone metastases. No evidence of liver metastases. Two lesions in one bone are reported.",
            "Overall symptom severity score: 1/4.",
            "Specimen collected 01 Apr 2026",
            "Albumin | 3.6 | g/dL",
            "Hgb | 104 | g/L",
            "CA15-3 (01 Mar 2026) | 100 | U/mL",
            "CA15-3 | 80 | U/mL",
        ],
        {"reference":"QA-TABLE-02","landmark":"2026-04-01","treatment_start":"2026-02-01",
         "age":67,"line_days":59,"metastatic_days":90,"response":"SD","previous_response":"PR",
         "ecog":1,"ecog_change":-1,"hospitalizations":0,"bone":"Yes","liver":"No",
         "severity":1,"albumin":36,"haemoglobin":10.4,"marker_change":-.2,"regimen":"Endocrine + CDK4/6"},
    ),
    (
        "fictional-radiology-history.docx",
        [
            "FICTIONAL TEST FIXTURE | Consultation and imaging addendum",
            "Patient ID: QA-RAD-03",
            "Clinical assessment date: 2026-05-20",
            "Age / sex: 49 years / Female",
            "Triple-negative metastatic breast cancer. There are 3 distinct metastatic organ sites.",
            "ECOG performance status today is 2, compared with 1 at the previous review.",
            "Previous overall response: complete response. Latest response: progressive disease.",
            "Possible liver metastases on ultrasound; confirmation pending. No evidence of osseous metastases.",
            "Treatment-related neuropathy (CTCAE grade 2).",
            "CA 15-3 rose from 40 to 50 U/mL.",
            "Hb: 12.2 g/dL. Albumin: 40 g/L.",
        ],
        {"reference":"QA-RAD-03","landmark":"2026-05-20","age":49,"subtype":"Triple negative",
         "sites":3,"ecog":2,"ecog_change":1,"previous_response":"CR","response":"PD",
         "bone":"No","toxicity":2,"marker_change":.25,"haemoglobin":12.2,"albumin":40},
    ),
]


def make_docx(lines):
    raw = BytesIO()
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with ZipFile(raw,"w") as archive:
        archive.writestr("[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>')
        archive.writestr("_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>')
        body=[]
        for line in lines:
            paragraph=lambda cell:f"<w:p><w:r><w:t>{escape(cell)}</w:t></w:r></w:p>"
            if " | " in line and not line.startswith("FICTIONAL"):
                cells="".join(f"<w:tc>{paragraph(cell)}</w:tc>" for cell in line.split(" | "))
                body.append(f"<w:tbl><w:tr>{cells}</w:tr></w:tbl>")
            else:
                body.append(paragraph(line))
        archive.writestr("word/document.xml",f'<w:document xmlns:w="{ns}"><w:body>{"".join(body)}</w:body></w:document>')
    return raw.getvalue()


def compare(result, expected):
    actual={key:item["value"] for key,item in result["fields"].items() if item["value"] is not None}
    for key, candidates in result.get("metadata",{}).items():
        values={item["value"] for item in candidates}
        if len(values)==1:
            actual[key]=next(iter(values))
    correct={key for key,value in actual.items() if key in expected and value==expected[key]}
    incorrect={key:value for key,value in actual.items() if key not in correct}
    missing=sorted(set(expected)-set(actual))
    return {"precision":len(correct)/len(actual) if actual else 0,
            "recall":len(correct)/len(expected),"correct":len(correct),
            "incorrect":incorrect,"missing":missing,
            "conflicts":[key for key,item in result["fields"].items() if item["status"]=="conflicting"]}


@contextmanager
def gpu_samples():
    tool=shutil.which("nvidia-smi")
    with TemporaryFile() as output:
        process=None
        if tool:
            process=subprocess.Popen(
                [tool,"--query-gpu=name,utilization.gpu,memory.used","--format=csv,noheader,nounits","-lms","500"],
                stdout=output,stderr=subprocess.STDOUT,
            )
        try:
            yield
        finally:
            if process:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)
            output.seek(0)
            rows=[]
            for row in output.read().decode(errors="replace").splitlines():
                parts=[part.strip() for part in row.split(",")]
                if len(parts)==3 and parts[1].isdigit() and parts[2].isdigit():
                    rows.append((parts[0],int(parts[1]),int(parts[2])))
            print(json.dumps({"gpu_samples":len(rows),
                              "by_gpu":{name:{"peak_utilization_percent":max(row[1] for row in rows if row[0]==name),
                                              "peak_memory_mib":max(row[2] for row in rows if row[0]==name)}
                                        for name in sorted({row[0] for row in rows})}}))


def check_browser(base, cases):
    from playwright.sync_api import expect, sync_playwright
    chrome=Path(os.environ.get("ProgramFiles","/nonexistent"))/"Google/Chrome/Application/chrome.exe"
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page=browser.new_page()
        try:
            for name,kind,content,expected in cases:
                page.goto(base.rstrip("/")+"/#new-assessment")
                # Navigation to the same hash may keep the current component mounted.
                page.reload()
                uploader=page.get_by_label("Clinical documents",exact=True)
                expect(page.get_by_role("heading",name="Review and verify clinical features")).to_have_count(0)
                uploader.set_input_files({"name":name,"mimeType":"application/pdf" if kind=="pdf" else
                                          "application/vnd.openxmlformats-officedocument.wordprocessingml.document","buffer":content})
                expect(page.get_by_role("heading",name="Review and verify clinical features")).to_be_visible(timeout=250000)
                expect(page.get_by_label("Patient identifier")).to_have_value(expected["reference"])
                expect(page.get_by_label("Age (years)",exact=False).first).to_have_value(str(expected["age"]))
                expect(page.get_by_label("ECOG performance status",exact=False).first).to_have_value(str(expected["ecog"]))
                print(f"Browser uploaded and populated {name}.")
        finally:
            browser.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",default="http://127.0.0.1:8000")
    parser.add_argument("--samples",type=Path,default=Path.home()/"Downloads")
    parser.add_argument("--first",type=Path,help="Original simulated patient PDF")
    parser.add_argument("--second",type=Path,help="Second simulated patient PDF")
    parser.add_argument("--browser",action="store_true")
    args=parser.parse_args()
    http=build_opener(ProxyHandler({}))
    files=[(name,"docx",make_docx(lines),expected) for name,lines,expected in CASES]
    first=args.first or next((path for path in (args.samples/"patient_1.pdf",args.samples/"Simulated_Oncology_Patient_Record.pdf",
                      args.samples/"Simulated_Oncology_Patient_Record (1).pdf") if path.is_file()),None)
    second=args.second or next((path for path in (args.samples/"patient_2.pdf",args.samples/"Simulated_Oncology_Patient_Record_002.pdf")
                               if path.is_file()),None)
    if not first or not second:
        parser.error("Both supplied documents are required; use --first and --second to specify their paths.")
    for path,reference in ((first,SAMPLE_REFERENCE),(second,SECOND_SAMPLE_REFERENCE)):
        files.append((path.name,"pdf",path.read_bytes(),reference))
    failed=False
    with gpu_samples():
        for name,kind,content,expected in files:
            url=args.base.rstrip("/")+"/api/transition/extract?"+urlencode({"kind":kind,"name":name,"llm":"true"})
            with http.open(Request(url,data=content,method="POST"),timeout=360) as response:
                result=json.load(response)
            metrics=compare(result,expected)
            status=result["extraction"]["llm_status"]
            print(json.dumps({"file":name,"llm_status":status,"warnings":result["extraction"]["warnings"],**metrics}))
            failed|=status!="completed" or metrics["precision"]!=1 or metrics["recall"]!=1
        if args.browser:
            check_browser(args.base,files)
        with http.open("http://127.0.0.1:11434/api/ps",timeout=5) as response:
            running=json.load(response)["models"]
        models=[{"name":item["name"],"size":item.get("size"),"size_vram":item.get("size_vram",0)}
                for item in running if item["name"]=="qwen2.5:7b"]
    print(json.dumps({"ollama_loaded_model":models}))
    return int(failed or not any(item["size_vram"] for item in models))


if __name__=="__main__":
    raise SystemExit(main())
