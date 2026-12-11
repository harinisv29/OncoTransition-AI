"""Exercise synthetic validation, local inference, API persistence and browser UI."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import urlopen

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from transition_app import app
from transition_data import ROOT,DATA,ART,DEMO,NUM,CAT
from transition_evidence import retrieve
from transition_inference import model_output


def validate():
    d=json.loads((DATA/"metadata"/"generation_manifest.json").read_text(encoding="utf-8"))
    for name,value in d["sha256"].items():
        assert sha256((DATA/name).read_bytes()).hexdigest()==value,name
    df=pd.read_parquet(DATA/"processed"/"model_training_dataset.parquet")
    pl=pd.read_csv(DATA/"raw"/"patients.csv")
    oo=pd.read_csv(DATA/"raw"/"outcomes.csv")
    ln=pd.read_csv(DATA/"raw"/"treatment_lines.csv")
    assert len(pl)==50000 and pl.fictional.all() and pl.patient_id.is_unique and df.patient_id.is_unique
    assert (ln.start_date<=ln.end_date).all()
    lines=ln.pivot(index="patient_id",columns="line",values="start_date")
    assert (lines[2].dropna()>=lines[1].reindex(lines[2].dropna().index)).all()
    assert (lines[3].dropna()>=lines[2].reindex(lines[3].dropna().index)).all()
    check=df.merge(oo,on="patient_id",validate="one_to_one")
    assert (check.landmark_date<=pd.to_datetime(check.last_confirmed_treatment)).all()
    assert (check.loc[check.second_line_start.notna(),"landmark_date"]<
            pd.to_datetime(check.loc[check.second_line_start.notna(),"second_line_start"])).all()
    assert (check.loc[check.death_date.notna(),"landmark_date"]<pd.to_datetime(check.loc[check.death_date.notna(),"death_date"])).all()
    delta=(pd.to_datetime(check.second_line_start)-check.landmark_date).dt.days
    assert (delta[check.event==1]==check.time[check.event==1]).all()
    delta_death=(pd.to_datetime(check.death_date)-check.landmark_date).dt.days
    assert (delta_death[check.event==2]==check.time[check.event==2]).all()
    assert (check.time[check.outcome=="negative"]==90).all()
    assert (check.time[check.outcome=="censored"]<90).all()
    assert ((df.subtype=="HER2+")==(df.regimen=="HER2-directed")).all()
    assert ((df.regimen!="Chemo + immunotherapy")|(df.subtype=="Triple negative")).all()
    m=json.loads((ART/"splits.json").read_text())
    assert sum(map(len,m.values()))==len(set.union(*(set(v) for v in m.values())))==len(df)
    assert set(df.patient_id)==set.union(*(set(v) for v in m.values()))
    for row in df:
        if row not in [*NUM,*CAT]:assert row in {"patient_id","landmark_day","landmark_date","time","event","outcome"}
    summary={"cases":len(pl),"eligible":len(df),"outcomes":df.outcome.value_counts().to_dict(),
             "line_counts":ln.line.value_counts().to_dict(),
             "median_diagnosis_to_line_days":float((df.metastatic_days-df.line_days).median()),
             "correlation":df[list(NUM)].corr().round(4).to_dict()}
    (ART/"validation.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plot(pl,df,check)
    print("Verified synthetic integrity, chronology, eligibility, subtype compatibility and split integrity.")


def plot(pl,df,check):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from train_transition import aj
    f,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    axes[0,0].hist(pl.age,bins=20,color="#13777e")
    axes[0,0].set(title="Fictional age distribution",xlabel="Years")
    axes[0,1].hist(df.line_days,bins=18,color="#13777e")
    axes[0,1].set(title="First-line duration at landmark",xlabel="Days")
    curve=aj(df)
    for j,label in enumerate(("Second line","Competing death","Event-free")):axes[1,0].step(np.arange(10,91,10),curve[:,j],label=label)
    axes[1,0].set(title="Synthetic cumulative incidence",xlabel="Days after landmark")
    axes[1,0].legend()
    im=axes[1,1].imshow(df[list(NUM)].corr(),vmin=-1,vmax=1,cmap="coolwarm")
    axes[1,1].set_xticks(range(len(NUM)),NUM,rotation=75,fontsize=7)
    axes[1,1].set_yticks(range(len(NUM)),NUM,fontsize=7)
    f.colorbar(im,ax=axes[1,1])
    f.savefig(ART/"synthetic-validation.png",dpi=155)
    plt.close(f)


def local_checks():
    report=json.loads((ART/"evaluation.json").read_text())
    digest=report["checkpoint_sha256"]
    curve,shap=model_output(DEMO,digest)
    assert abs(shap["residual"])<1e-6
    assert np.allclose(curve.sum(1),1) and (np.diff(curve[:,:2],axis=0)>=-1e-7).all()
    df=pd.read_parquet(DATA/"processed"/"model_training_dataset.parquet")
    ids=set(json.loads((ART/"splits.json").read_text())["test"])
    frame=df[df.patient_id.isin(ids)].sample(12,random_state=42)
    rows=[]
    for _,r in frame.iterrows():
        feature={k:(None if pd.isna(r[k]) else r[k]) for k in [*NUM,*CAT]}
        _,e=model_output(feature,digest)
        rows.append({x["feature"]:x["shap"] for x in e["contributions"]})
    importance=pd.DataFrame(rows).abs().mean().to_dict()
    (ART/"global-shap.json").write_text(json.dumps(importance,indent=2))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    values=pd.Series(importance).nlargest(8).sort_values()
    axes[0].barh(values.index,values*100,color="#13777e")
    axes[0].set(xlabel="Mean absolute SHAP (percentage points)",title="Synthetic test sample")
    axes[1].scatter(frame.response,[r["response"]*100 for r in rows],color="#13777e")
    axes[1].set(xlabel="Latest synthetic response",ylabel="Response SHAP (percentage points)",title="Response dependence")
    fig.savefig(ART/"shap-summary-dependence.png",dpi=150)
    plt.close(fig)
    queries={"clinical progression first line PFS subtype":"esme-pfs",
             "ECOG visceral liver metastatic sites survival prognosis":"esme-outcomes",
             "era uptake CDK4/6 therapies historic treatment":"esme-era"}
    hits={q:[r.get("parent",r["id"]) for r in retrieve(q,2)] for q in queries}
    (ART/"rag-evaluation.json").write_text(json.dumps({"queries":hits,
        "recall_at_2":sum(queries[q] in a for q,a in hits.items())/len(hits),"query_count":len(hits),
        "evaluation_scope":"Curated retrieval smoke test; not a blinded clinical relevance assessment."},indent=2))
    print("SHAP residual",shap["residual"],"RAG retrieval",hits)


def sample_documents(extra_pdf_lines=()):
    buffer=BytesIO()
    pdf=canvas.Canvas(buffer)
    for i,line in enumerate(("Age: 58 years","ECOG: 2","Latest response: Progressive disease",*extra_pdf_lines)):
        pdf.drawString(60,780-16*i,line)
    pdf.save()
    from zipfile import ZipFile
    docs=BytesIO()
    with ZipFile(docs,"w") as archive:
        archive.writestr("[Content_Types].xml","<Types/>")
        archive.writestr("word/document.xml",'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>ECOG: 1</w:t></w:r></w:p><w:p><w:r><w:t>ECOG: 2</w:t></w:r></w:p></w:body></w:document>')
    return buffer.getvalue(),docs.getvalue()


def verify_api(record_result=True):
    with TemporaryDirectory() as work:
        os.environ["ONCORISK_DB"]=str(Path(work)/"qa.sqlite3")
        with TestClient(app) as client:
            prefix="/api/transition/"
            assert client.get("/").status_code==200
            pdf,docx=sample_documents()
            result=client.post(prefix+"extract?kind=pdf&llm=true&name=synthetic.pdf",content=pdf)
            assert result.status_code==200 and result.json()["fields"]["ecog"]["value"]==2
            pdf_extraction=result.json()
            llm_extraction=pdf_extraction["llm_used"]
            result=client.post(prefix+"extract?kind=docx&llm=false",content=docx)
            assert result.json()["fields"]["ecog"]["status"]=="conflicting"
            assert client.post(prefix+"extract?kind=pdf",content=b"wrong").status_code==422
            data={"reference":"QA-LOCAL","landmark":"2025-04-01","confirmed":True,"features":{"ecog":2}}
            assert client.post(prefix+"assessments",json=data).status_code==422
            data.update(documents=["synthetic.pdf"],previews={"synthetic.pdf":pdf_extraction["preview"]},
                        upload_receipts={"synthetic.pdf":pdf_extraction["upload_receipt"]})
            assert client.post(prefix+"assessments",json={**data,"features":{"ecog":5}}).status_code==422
            assert client.post(prefix+"assessments",json={**data,"fictional":True}).status_code==422
            case=client.post(prefix+"assessments",json=data).json()
            route=prefix+"assessments/"+case["id"]
            assert case["prediction"] is None
            assert client.put(route,json={**data,"features":{"ecog":3}}).json()["features"]["ecog"]==3
            assert client.get(route+"/report").content.startswith(b"%PDF-")
            assert client.delete(route).status_code==204
            from unittest.mock import patch
            with patch("transition_evidence.ollama",return_value=(None,None)):
                from transition_evidence import explanation
                frozen,contributions=model_output(DEMO,json.loads((ART/"evaluation.json").read_text())["checkpoint_sha256"])
                fallback=explanation(float(frozen[-1,0]),DEMO,contributions,"2025-10-31")
                assert fallback["mode"]=="Deterministic fallback"
            demo=client.post(prefix+"demo")
            assert demo.status_code==200,demo.text
            output=demo.json()
            prediction=output["prediction"]
            digest=json.loads((ART/"evaluation.json").read_bytes())["checkpoint_sha256"]
            assert output["fictional"] and prediction["checkpoint_sha256"]==digest
            expected_curve,expected_shap=model_output(DEMO,digest)
            assert np.allclose(prediction["curve"],expected_curve) and prediction["shap"]==expected_shap
            assert index_is_faiss() and prediction["explanation"]["evidence"]
            assert client.get(prefix+"assessments/"+output["id"]+"/report").content.startswith(b"%PDF-")
            assert client.get(prefix+"assessments").json()[0]["id"]==output["id"]
            output["local_llm_extraction_responded"]=llm_extraction
            if record_result:
                (ART/"demo-verification.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
            print("API, PDF/DOCX extraction, SQLite, PDF export, FAISS, and original inference passed.",
                  "Fictional explanation:",prediction["explanation"]["mode"],"| Qwen extraction:",llm_extraction)


def index_is_faiss():
    from transition_evidence import index
    built=index()
    return built is not None and built[1].ntotal==len(built[2])>0 and type(built[1]).__module__.startswith("faiss")


def browser():
    from playwright.sync_api import expect,sync_playwright
    expect.set_options(timeout=15000)
    chrome=Path(os.environ["ProgramFiles"])/"Google/Chrome/Application/chrome.exe"
    base="http://127.0.0.1:8015"
    shots=ROOT/"docs"/"screenshots"
    with TemporaryDirectory() as tmp:
        proc=subprocess.Popen([sys.executable,"-m","uvicorn","transition_app:app","--host","127.0.0.1","--port","8015","--no-access-log"],
                              env={**os.environ,"ONCORISK_DB":str(Path(tmp)/"browser.sqlite3")},cwd=ROOT)
        try:
            for _ in range(60):
                try:
                    with urlopen(base,timeout=1):break
                except OSError:sleep(.25)
            else:raise RuntimeError("Local browser service unavailable")
            with sync_playwright() as p:
                b=p.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
                page=b.new_page(viewport={"width":1440,"height":990})
                page.goto(base)
                expect(page.get_by_text("50,000",exact=True)).to_be_visible()
                page.screenshot(path=shots/"transition-final-desktop.png",animations="disabled")
                page.get_by_role("button",name="Model performance").click()
                expect(page.get_by_role("heading",name="Synthetic evaluation")).to_be_visible()
                expect(page.get_by_label("Evaluation cohort")).to_have_value("test")
                optimization=page.request.get(base+"/api/transition/optimization").json()
                if optimization["available"] and optimization["independent"]:
                    page.get_by_role("button",name="Model optimization").click()
                    expect(page.get_by_role("heading",name="Independent simulation")).to_be_visible()
                    expect(page.get_by_role("heading",name="Final independent synthetic evaluation")).to_be_visible()
                    expect(page.get_by_role("heading",name="Fictional candidate SHAP")).to_have_count(0)
                    page.set_viewport_size({"width":390,"height":900})
                    page.get_by_label("Simulation cohort").select_option("fresh_shifted")
                    shifted=optimization["independent"]["fresh_shifted"]["n"]
                    expect(page.get_by_text(f"{shifted:,} eligible fictional patients",exact=False)).to_be_visible()
                    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                    page.get_by_role("heading",name="Independent simulation").scroll_into_view_if_needed()
                    page.set_viewport_size({"width":1440,"height":990})
                page.get_by_role("button",name="New assessment").click()
                pdf_data,docx_data=sample_documents()
                uploads=page.get_by_label("Clinical documents")
                uploads.set_input_files({"name":"qa-review.pdf","mimeType":"application/pdf","buffer":pdf_data})
                expect(page.get_by_text("qa-review.pdf",exact=False).first).to_be_visible(timeout=75000)
                uploads.set_input_files({"name":"qa-review.docx","mimeType":"application/vnd.openxmlformats-officedocument.wordprocessingml.document","buffer":docx_data})
                expect(page.get_by_text("qa-review.docx",exact=False).first).to_be_visible(timeout=75000)
                page.get_by_label("Local reference").fill("BROWSER-QA")
                page.get_by_label("Assessment landmark").fill("2025-05-11")
                page.get_by_label("I verified these values against their sources.").check()
                page.get_by_role("button",name="Save assessment").click()
                expect(page.get_by_role("heading",name="Clinical assessment saved without a score")).to_be_visible()
                expect(page.get_by_role("heading",name="Second-line initiation probability")).to_have_count(0)
                page.get_by_role("button",name="Assessment history").click()
                expect(page.get_by_role("row",name="BROWSER-QA",exact=False)).to_be_visible()
                page.get_by_role("button",name="Dashboard").click()
                page.set_viewport_size({"width":390,"height":900})
                page.get_by_role("button",name="Run fictional demonstration").click()
                expect(page.get_by_role("heading",name="Second-line initiation probability")).to_be_visible(timeout=75000)
                expect(page.get_by_role("heading",name="SHAP feature contributions")).to_be_visible()
                expect(page.get_by_role("heading",name="Grounded explanation")).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                page.get_by_role("heading",name="Second-line initiation probability").scroll_into_view_if_needed()
                page.screenshot(path=shots/"transition-final-mobile.png",animations="disabled")
                with page.expect_download() as event:
                    page.get_by_role("link",name="Download assessment PDF").click()
                assert event.value.path().read_bytes().startswith(b"%PDF-")
                b.close()
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    print("Production desktop/mobile assessment and PDF browser flows passed.")


if __name__=="__main__":
    if "--browser" in sys.argv:
        from verify_workspace import verify
        verify()
    elif "--final-api" in sys.argv: verify_api(record_result=False)
    else:
        validate()
        local_checks()
        verify_api()
