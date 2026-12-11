"""Exercise the clinical workspace and capture screenshots with an isolated database."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import os
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright
from transition_data import ART, ROOT
from verify_transition import sample_documents

BASE = "http://127.0.0.1:8016"
API = BASE + "/api/transition/"
SCREENSHOTS = ROOT / "docs" / "screenshots" / "clinical-workspace"


STARTUP_TIMEOUT = 90
IDENTITY_HEADER = "X-Onco-Verification"
LOCAL_HTTP = build_opener(ProxyHandler({}))


def wait_for_server(process, identity):
    deadline = monotonic() + STARTUP_TIMEOUT
    last_error = None
    while monotonic() < deadline:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"Verification server exited during startup (exit code {code}).")
        try:
            with LOCAL_HTTP.open(API + "schema", timeout=min(2, max(.05, deadline - monotonic()))) as response:
                if response.headers.get(IDENTITY_HEADER) != identity:
                    raise RuntimeError("Port 8016 answered from a different server. Use a free port 8016 for verification.")
                schema = json.load(response)
                if isinstance(schema.get("labels"), dict) and process.poll() is None:
                    return
                last_error = "The server returned an unexpected schema or exited."
        except (OSError, ValueError) as error:
            last_error = str(error)
        sleep(.25)
    raise RuntimeError(f"Verification server did not become ready in {STARTUP_TIMEOUT}s. Last check: {last_error}")


def stop_server(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        # A Windows venv launcher can own a separate Python child running Uvicorn.
        try:
            result = subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                    capture_output=True, timeout=15, check=False)
            if result.returncode and process.poll() is None:
                print(result.stderr.decode(errors="replace"), file=sys.stderr)
                process.terminate()
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"Process-tree cleanup failed: {error}", file=sys.stderr)
            if process.poll() is None:
                process.terminate()
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def verify():
    expected = json.loads((ART / "evaluation.json").read_bytes())["checkpoint_sha256"]
    checkpoint = ART / "transition-ft.pt"
    assert sha256(checkpoint.read_bytes()).hexdigest() == expected
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "test-results"
    logs.mkdir(exist_ok=True)
    identity = uuid4().hex
    log_path = logs / f"clinical-workspace-server-{identity}.log"
    try:
        with TemporaryDirectory(prefix="onco-verify-") as work:
            database = Path(work).resolve() / "workspace.sqlite3"
            env = {**os.environ, "ONCORISK_DB": str(database), "PYTHONUNBUFFERED": "1"}
            command = [
                sys.executable, "-m", "uvicorn", "transition_app:app", "--host", "127.0.0.1",
                "--port", "8016", "--no-access-log", "--header", f"{IDENTITY_HEADER}:{identity}",
            ]
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    wait_for_server(process, identity)
                    with LOCAL_HTTP.open(API + "assessments", timeout=10) as response:
                        assert response.headers.get(IDENTITY_HEADER) == identity, "Verification server identity changed."
                        assert json.load(response) == [], "Verification database is not empty."
                    assert database.is_file(), "The server did not create the isolated verification database."
                    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                        assert db.execute("SELECT count(*) FROM transition_assessments").fetchone()[0] == 0
                    from verify_clinical_extraction import gpu_samples
                    with gpu_samples():
                        browser_check()
                        with LOCAL_HTTP.open("http://127.0.0.1:11434/api/ps",timeout=5) as response:
                            placement=[{"name":model["name"],"size_vram":model.get("size_vram",0)}
                                       for model in json.load(response)["models"] if model["name"]=="qwen2.5:7b"]
                        print(f"Ollama model placement: {placement}")
                    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                        rows = [json.loads(row[0]) for row in db.execute("SELECT body FROM transition_assessments")]
                        assert len(rows) == 2
                        clinical = next(row for row in rows if not row["fictional"])
                        assert clinical["reference"] == "QA-CLINICAL-EDITED" and clinical["prediction"] is None
                        assert db.execute("SELECT count(*) FROM transition_conversations").fetchone()[0] == 1
                finally:
                    stop_server(process)
    except BaseException:
        print(f"Verification server stdout and stderr: {log_path}", file=sys.stderr)
        if log_path.is_file():
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 8192))
                print(log.read().decode("utf-8", errors="replace"), file=sys.stderr)
        raise
    finally:
        assert sha256(checkpoint.read_bytes()).hexdigest() == expected
    print(f"Workspace workflows and checkpoint verification passed. Server log: {log_path}")


def assert_upload_only(page):
    expect(page.get_by_role("heading", name="Upload Clinical Documents", exact=True)).to_be_visible()
    uploader = page.get_by_label("Clinical documents", exact=True)
    expect(uploader).to_have_attribute("accept", ".pdf,.docx")
    expect(page.get_by_role("button", name="Manual entry", exact=True)).to_have_count(0)
    expect(page.get_by_role("group", name="Assessment input method")).to_have_count(0)
    expect(page.get_by_role("heading", name="Review and verify clinical features")).to_have_count(0)
    expect(page.get_by_label("Patient identifier")).to_have_count(0)
    expect(page.get_by_role("button", name="Save assessment", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name="Create fictional demonstration", exact=True)).to_have_count(0)


def browser_check():
    chrome = Path(os.environ.get("ProgramFiles", "/nonexistent")) / "Google/Chrome/Application/chrome.exe"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        live_url = os.getenv("ONCO_VERIFY_LIVE_URL")
        if live_url:
            live = browser.new_page()
            try:
                live.goto(live_url)
                expect(live.get_by_role("heading", name="Oncology Intelligence Workspace", exact=True)).to_be_visible()
                live.get_by_role("navigation", name="Primary navigation").get_by_role("button", name="New Assessment", exact=True).click()
                assert_upload_only(live)
                print(f"Verified the upload-only New Assessment page at {live_url}.")
            finally:
                live.close()
        page = browser.new_page(viewport={"width": 1440, "height": 960}, reduced_motion="reduce")
        page.set_default_timeout(15000)
        errors = []
        initial = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: initial.append(request.url))
        page.goto(BASE)

        def nav(title):
            page.get_by_role("navigation", name="Primary navigation").get_by_role("button", name=title, exact=True).click()

        def shot(name):
            page.evaluate("document.fonts.ready")
            page.screenshot(path=SCREENSHOTS / f"{name}.png", full_page=True, animations="disabled")

        expect(page.get_by_role("heading", name="Oncology Intelligence Workspace")).to_be_visible()
        expect(page.get_by_text("No assessments yet.", exact=False)).to_be_visible()
        assert not any(any(f"/{path}" in url for path in ("trajectory", "demo", "prediction", "status")) for url in initial)
        shot("home")
        nav("Assessments")
        expect(page.get_by_text("No assessments yet.", exact=False)).to_be_visible()
        shot("assessments-empty")
        nav("Treatment Analytics")
        expect(page.get_by_text("Select an assessment to explore treatment analytics.")).to_be_visible()
        assert page.locator(".recharts-surface").count() == 0
        shot("analytics-empty")
        nav("AI Assistant")
        expect(page.get_by_role("heading", name="How can I help with your oncology assessment?")).to_be_visible()
        shot("assistant-empty")
        nav("Literature Explorer")
        shot("literature-empty")
        nav("New Assessment")
        shot("new-assessment")
        assert_upload_only(page)
        page.get_by_label("Clinical documents", exact=True).set_input_files(
            {"name":"unreadable.pdf","mimeType":"application/pdf","buffer":b"not a PDF"}
        )
        expect(page.get_by_role("alert")).to_contain_text("Choose a readable text-based PDF or DOCX.")
        assert_upload_only(page)
        rejected = page.request.post(API + "assessments", data={
            "reference": "QA-NO-DOC", "landmark": "2026-01-10", "confirmed": True,
            "features": {}, "documents": ["unverified.pdf"], "previews": {"unverified.pdf": "No upload"},
        })
        assert rejected.status == 422
        pdf, docx = sample_documents((
            "Patient identifier: QA-CLINICAL-001",
            "Clinical assessment date: 2026-01-10",
            "First-line treatment start date: 2025-09-01",
        ))
        documents = page.get_by_label("Clinical documents", exact=True)
        word = {"name":"Verification sample.docx","mimeType":"application/vnd.openxmlformats-officedocument.wordprocessingml.document","buffer":docx}
        documents.set_input_files([
            {"name":"Fictional sample.pdf","mimeType":"application/pdf","buffer":pdf},
            word,
        ])
        expect(page.get_by_text("Conflicting sources.", exact=False)).to_be_visible(timeout=150000)
        expect(page.get_by_text("Document preview", exact=False)).to_be_visible()
        ecog_label = page.locator("label").filter(has_text="ECOG performance status").filter(has_text="Conflicting sources.")
        ecog_label.locator("summary").click()
        expect(ecog_label.get_by_text("Verification sample.docx · page 1", exact=True).first).to_be_visible()
        file_row = page.locator(".onco-document").filter(has_text="Verification sample.docx")
        file_row.get_by_role("button", name="Remove", exact=True).click()
        expect(file_row).to_have_count(0)
        expect(page.get_by_text("Conflicting sources.", exact=False)).to_have_count(0)
        documents.set_input_files(word)
        expect(page.get_by_text("Conflicting sources.", exact=False)).to_be_visible(timeout=90000)
        expect(page.get_by_label("Patient identifier")).to_have_value("QA-CLINICAL-001")
        expect(page.get_by_label("Clinical assessment date")).to_have_value("2026-01-10")
        expect(page.get_by_label("First-line treatment start date")).to_have_value("2025-09-01")
        expect(page.get_by_role("button", name="Save assessment", exact=True)).to_be_disabled()
        page.get_by_label("ECOG performance status", exact=False).first.fill("2")
        expect(page.get_by_label("Age (years)", exact=False).first).to_have_value("58")
        shot("document-review")
        page.get_by_role("checkbox").check()
        page.get_by_role("button", name="Save assessment", exact=True).click()
        expect(page.get_by_role("heading", name="Patient summary")).to_be_visible()
        first = page.request.get(API + "assessments").json()[0]
        assert first["verified"] and len(first["documents"]) == 2 and not first["prediction"]
        assert first["features"]["line_days"] == 131 and first["sources"]["ecog"]
        assert page.request.post(API + f"assessments/{first['id']}/prediction").status == 409
        assert page.request.get(API + f"assessments/{first['id']}/report").body().startswith(b"%PDF-")
        shot("clinical-analytics")

        nav("Assessments")
        expect(page.get_by_role("cell", name="QA-CLINICAL-001")).to_be_visible()
        page.get_by_role("button", name="Edit", exact=True).click()
        expect(page.get_by_label("First-line treatment start date", exact=False).first).to_have_value("2025-09-01")
        page.get_by_label("Patient identifier").fill("QA-CLINICAL-EDITED")
        page.get_by_role("checkbox").check()
        page.get_by_role("button", name="Save assessment", exact=True).click()
        expect(page.get_by_text("QA-CLINICAL-EDITED", exact=False).first).to_be_visible()
        nav("New Assessment")
        sample_override = os.getenv("ONCO_VERIFY_SAMPLE_PDF")
        sample_profile = os.getenv("ONCO_VERIFY_SAMPLE_PROFILE","first")
        if sample_profile not in {"first","second"}:
            raise RuntimeError("ONCO_VERIFY_SAMPLE_PROFILE must be first or second.")
        supplied = Path(sample_override) if sample_override else Path.home() / "Downloads" / ("patient_2.pdf" if sample_profile=="second" else "patient_1.pdf")
        if sample_override and not supplied.is_file():
            raise RuntimeError(f"Configured simulated verification PDF was not found: {supplied}")
        if not sample_override and not supplied.is_file():
            supplied = supplied.with_name("Simulated_Oncology_Patient_Record_002.pdf" if sample_profile=="second" else "Simulated_Oncology_Patient_Record.pdf")
        if sample_profile=="second" and not supplied.is_file():
            raise RuntimeError("The second simulated patient PDF is required for the second profile.")
        if supplied.is_file():
            page.get_by_label("Clinical documents", exact=True).set_input_files(str(supplied))
            fictional_reference, expected_age = ("DEMO-MBC-003",63) if sample_profile=="second" else ("DEMO-MBC-001",58)
        else:
            fictional_pdf, _ = sample_documents((
                "FICTIONAL / NOT FOR CLINICAL USE",
                "Patient identifier: QA-FICTIONAL-001",
                "Clinical assessment date: 2026-01-10",
            ))
            page.get_by_label("Clinical documents", exact=True).set_input_files(
                {"name":"synthetic-test.pdf","mimeType":"application/pdf","buffer":fictional_pdf}
            )
            fictional_reference, expected_age = "QA-FICTIONAL-001", 58
        attestation = page.get_by_role("checkbox", name="I confirm these documents describe only fictional patients.", exact=False)
        expect(attestation).to_be_visible(timeout=200000)
        expect(attestation).not_to_be_checked()
        expect(page.get_by_label("Patient identifier")).to_have_value(fictional_reference)
        expect(page.get_by_label("Age (years)", exact=False).first).to_have_value(str(expected_age))
        attestation.check()
        page.get_by_role("checkbox", name="I reviewed the sources and verified the clinical features.").check()
        page.get_by_role("button", name="Save assessment", exact=True).click()
        expect(page.get_by_role("button", name="Generate Prediction", exact=True)).to_be_visible()
        assert page.locator(".recharts-surface").count() == 0
        draft = next(record for record in page.request.get(API + "assessments").json() if record["fictional"])
        assert draft["reference"] == fictional_reference and draft["documents"] and draft["prediction"] is None
        assert draft["features"]["age"] == expected_age
        if sample_profile=="second":
            expected={"sites":2,"ecog":1,"ecog_change":0,"marker_change":-.25,"albumin":39,"haemoglobin":11.9,
                      "subtype":"HER2+","response":"SD","previous_response":"PR","regimen":"HER2-directed"}
            assert all(draft["features"][key]==value for key,value in expected.items())
            assert draft["features"]["severity"] is None
        elif supplied.is_file():
            assert draft["features"]["sites"] is None
            assert draft["features"]["marker_change"] == .5 and draft["features"]["albumin"] == 34
        page.get_by_role("button", name="Generate Prediction", exact=True).click()
        expect(page.get_by_role("heading", name="SHAP feature contributions")).to_be_visible(timeout=180000)
        expect(page.get_by_label("Competing-risk cumulative incidence and event-free probability")).to_be_visible()
        page.get_by_role("button", name="30 days", exact=True).click()
        expect(page.get_by_role("button", name="30 days", exact=True)).to_have_attribute("aria-pressed", "true")
        scored = next(record for record in page.request.get(API + "assessments").json() if record["fictional"])
        prediction = scored["prediction"]
        assert prediction["checkpoint_sha256"] == sha256((ART / "transition-ft.pt").read_bytes()).hexdigest()
        assert len(prediction["curve"]) == 9
        from transition_inference import model_output
        frozen_curve,_=model_output(draft["features"],prediction["checkpoint_sha256"],explain=False)
        for expected,actual in zip(frozen_curve.tolist(),prediction["curve"]):
            assert all(abs(a-b)<1e-6 for a,b in zip(expected,actual))
        assert all(len(row) == 3 and abs(sum(row) - 1) < 1e-5 for row in prediction["curve"])
        shap = prediction["shap"]
        assert shap["contributions"]
        assert abs(shap["baseline"] + sum(row["shap"] for row in shap["contributions"]) - prediction["curve"][-1][0]) < 1e-6
        assert page.request.get(API + f"assessments/{scored['id']}/report").body().startswith(b"%PDF-")
        shot("fictional-analytics")

        nav("Literature Explorer")
        page.get_by_role("searchbox").fill("first-line endocrine therapy metastatic breast cancer")
        with page.expect_response(lambda response: response.url.startswith(API + "literature?"), timeout=90000) as search_response:
            page.get_by_role("button", name="Search", exact=True).click()
        search = search_response.value.json()
        assert search["engine"] == "Sentence Transformers + FAISS + lexical reranking"
        assert search["papers"] and all(paper["doi"] and paper["passage"] for paper in search["papers"])
        expect(page.get_by_role("button", name="Copy citation").first).to_be_visible()
        page.get_by_text("Evidence passage and study details").first.click()
        shot("literature-results")
        page.get_by_role("button", name="Ask AI about this evidence").first.click()
        page.get_by_role("button", name="Send message").click()
        expect(page.get_by_role("log").get_by_text("Onco AI",exact=True).last).to_be_visible(timeout=180000)
        expect(page.get_by_role("button", name="Stop generation")).to_be_hidden(timeout=180000)
        expect(page.get_by_role("log").get_by_text("Onco AI",exact=True).last).to_be_visible()
        threads = page.request.get(API + "conversations").json()
        assert threads and len(page.request.get(API + f"conversations/{threads[0]['id']}").json()["messages"]) == 2
        page.reload()
        page.get_by_role("button", name=threads[0]["title"], exact=True).click()
        expect(page.get_by_role("log").get_by_text("Onco AI",exact=True).last).to_be_visible()
        page.get_by_label("Assessment context").select_option(scored["id"])
        log=page.get_by_role("log")
        latest=log.locator("article.workspace-message.assistant").last

        def ask(question, required):
            prior=log.locator("article.workspace-message.assistant").count()
            page.get_by_role("textbox",name="Message",exact=True).fill(question)
            page.get_by_role("button",name="Send message").click()
            expect(log.locator("article.workspace-message.assistant")).to_have_count(prior+1,timeout=180000)
            expect(page.get_by_role("button",name="Stop generation")).to_be_hidden(timeout=180000)
            expect(latest).to_contain_text("Qwen2.5 7B · grounded response")
            expect(latest).to_contain_text(required)

        ask("Summarize my uploaded clinical documents.","Selected document excerpts")
        ask("Explain the day-90 prediction and actual SHAP contributions.",
            f"second-line initiation {prediction['curve'][8][0]:.1%}")
        expect(latest).to_contain_text(f"model baseline was {shap['baseline']:.1%}")
        ask("And what about 60 days?",f"second-line initiation {prediction['curve'][5][0]:.1%}")
        saved_thread=page.request.get(API+f"conversations/{threads[0]['id']}").json()
        assert len(saved_thread["messages"])==8 and saved_thread["assessment_id"]==scored["id"]
        shot("assistant-conversation")
        nav("Assessments")
        shot("assessments")
        page.get_by_role("row").filter(has_text="QA-CLINICAL-EDITED").get_by_role("button",name="Delete").click()
        expect(page.get_by_role("dialog")).to_be_visible()
        page.get_by_role("dialog").get_by_role("button",name="Cancel").click()
        assert len(page.request.get(API+"assessments").json()) == 2
        page.get_by_role("button", name="Settings", exact=True).click()
        expect(page.get_by_role("heading", name="Original FT-Transformer")).to_be_visible()
        shot("settings")
        for width,height in [(768,1024),(390,844)]:
            page.set_viewport_size({"width":width,"height":height})
            for title in ["Home","New Assessment","Assessments","AI Assistant","Treatment Analytics","Literature Explorer"]:
                nav(title)
                page.wait_for_function("document.documentElement.scrollWidth <= innerWidth + 1")
                if width == 390:
                    shot(title.lower().replace(" ","-")+"-mobile")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    verify()
