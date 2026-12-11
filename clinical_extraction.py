"""Source-grounded extraction for the local clinical assessment workflow."""
from collections import Counter, defaultdict
from datetime import date, datetime
import re
import unicodedata


METADATA = {"reference", "landmark", "treatment_start"}
DATE = r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
NUMBER = r"[-+]?\d+(?:\.\d+)?"
LAB_UNIT = r"(?:g\s*/\s*d?[lL])"
LAB_NAMES = {"albumin": r"(?:serum\s+)?albumin", "haemoglobin": r"(?:ha?emoglobin|hgb|hb)",
             "marker": r"CA\s*15[-– ]?3"}
UNCERTAIN = re.compile(r"\b(?:possible|suspected|indeterminate|cannot exclude|rule out|unconfirmed)\b", re.I)
DISTANT_SITE = {"liver": r"(?:liver|hepatic)", "bone": r"(?:bone|bony|osseous|skeletal|skeleton)"}

ORGAN_PATTERNS={"liver":r"liver|hepatic","bone":r"bone|osseous|skeletal","lung":r"lungs?|pulmonary",
                "brain":r"brain|cns","pleura":r"pleur(?:a|al)","nodes":r"lymph nodes?|nodal",
                "skin":r"skin|cutaneous","adrenal":r"adrenals?"}
SITES=re.compile(r"\b(?:documented|confirmed|known) (?:distant )?metastatic sites\s*(?:are|:|include)\s*([^.;!?]{2,100}?)\s+only\b",re.I)
HER2_POSITIVE=r"\bHER2\s*(?:IHC|immunohistochemistry)?\s*[:=]?\s*3\s*\+"
ENDOCRINE=r"\b(?:letrozole|anastrozole|fulvestrant|exemestane|tamoxifen)\b"
CDK=r"\b(?:ribociclib|palbociclib|abemaciclib)\b"
HER2_DRUGS=r"\b(?:trastuzumab|pertuzumab|tucatinib|lapatinib)\b"
CHEMO=r"\b(?:docetaxel|paclitaxel|capecitabine|vinorelbine|carboplatin|gemcitabine|eribulin)\b"
IMMUNO=r"\b(?:pembrolizumab|atezolizumab)\b"

def exhaustive_sites(text):
    match=SITES.search(text)
    if not match:
        return None
    cells=[cell.strip() for cell in re.split(r",|\band\b|/",match[1],flags=re.I) if cell.strip()]
    organs=[next((key for key,pattern in ORGAN_PATTERNS.items() if re.fullmatch(pattern,cell,re.I)),None) for cell in cells]
    return set(organs) if organs and None not in organs else None


def clean(text):
    return " ".join(text.split())


def date_value(text):
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(clean(text).replace(",", ""), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def document_chunks(pages):
    for page,text in enumerate(pages,1):
        # PDF extraction can split a hyphenated term across a physical line.
        text=re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)","-",text).strip()
        for start in range(0,len(text),5600):
            yield {"page":page,"text":text[max(0,start-460):start+5600]}


TYPOGRAPHY=str.maketrans({"–":"-","—":"-","−":"-","‘":"'","’":"'","“":'"',"”":'"',"\u00ad":None})


def evidence_form(text):
    """Normalize typography and map each character to its source offset."""
    characters=[]
    positions=[]
    for offset,char in enumerate(text):
        for value in unicodedata.normalize("NFKC",char).translate(TYPOGRAPHY):
            if value.isspace():
                if characters and characters[-1]!=" ":
                    characters.append(" ")
                    positions.append(offset)
            else:
                characters.append(value)
                positions.append(offset)
    if characters and characters[-1]==" ":
        characters.pop()
        positions.pop()
    return "".join(characters),positions


def anchored_passages(quote,windows):
    needle,_=evidence_form(quote)
    if not 8<=len(needle)<=450:
        return
    prefix=r"(?<!\w)" if needle[0].isalnum() else ""
    suffix=r"(?!\w)" if needle[-1].isalnum() else ""
    pattern=re.compile(prefix+re.escape(needle)+suffix)
    for window in windows:
        text=window["text"]
        normalized,positions=evidence_form(text)
        for match in pattern.finditer(normalized):
            start=positions[match.start()]
            end=positions[match.end()-1]+1
            yield text[start:end],text[max(0,start-80):start].rsplit(".",1)[-1]


class ClinicalExtraction:
    def __init__(self, pages, name, landmark, labels, aliases, categories, units, normalize):
        self.pages = pages
        self.name = name
        self.landmark = landmark
        self.candidates = defaultdict(list)
        self.labels = labels
        self.aliases = aliases
        self.categories = categories
        self.units = units
        self.normalize = normalize

    def add(self, key, raw, page, passage, *, when=None, method="deterministic", unit=None, value=None, header=None):
        if when and self.landmark and when > self.landmark:
            return
        original = raw
        if key in METADATA or key == "diagnosis":
            value = raw if key == "reference" else date_value(raw)
        elif key == "marker":
            value = float(raw)
            if value < 0:
                return
        else:
            if value is None:
                value = (raw + " " + unit) if unit else raw
            try:
                value = self.normalize(key, value)
            except (ValueError, TypeError):
                return
        if value is None:
            return
        item = {"feature": key, "value": value, "original": original, "source": self.name, "page": page,
                "passage": clean(passage), "date": when, "unit": unit, "normalized_unit": self.units.get(key),
                "method": method, "verification_status": "unverified"}
        if header:
            item["header_passage"]=clean(header)
        current = self.candidates[key]
        if not any((r["page"],r["value"],r["date"],r["passage"]) == (page,value,when,item["passage"]) for r in current):
            current.append(item)

    def deterministic(self):
        for page, text in enumerate(self.pages, 1):
            self.labeled(page, text)
            self.labs(page, text)
            self.lab_tables(page,text)
            self.prose(page, clean(text))
        self.derive()

    def labeled(self, page, text):
        for key, label in self.labels.items():
            if key in {"albumin","haemoglobin"}:
                continue
            terms = "|".join(re.escape(term) for term in (label, *self.aliases.get(key, ())))
            for match in re.finditer(rf"^\s*(?:{terms})\s*:\s*([^\n]+)", text, re.I | re.M):
                raw = match[1].strip()
                unit = re.search(r"\s*(g/d?l|years?|days?|months?|%)$", raw, re.I)
                if unit:
                    raw = raw[:unit.start()].strip()
                self.add(key, raw, page, match[0], unit=unit[1] if unit else None)

        metadata = {
            "reference": r"(?:MRN|patient (?:identifier|ID)|medical record number|local reference)\s*[:#]\s*([A-Za-z0-9][A-Za-z0-9._-]{0,59})",
            "landmark": rf"(?:\bencounter(?: date)?|(?:clinical )?assessment (?:date|landmark)|visit date|date of service)\s*[:：]\s*({DATE})",
            "treatment_start": rf"(?:\b(?:first.line )?treatment start date|first.line start)\s*[:：]\s*({DATE})",
        }
        for key, pattern in metadata.items():
            for match in re.finditer(pattern, text, re.I):
                self.add(key, match[1], page, match[0])

    def labs(self, page, text):
        specimen = re.findall(rf"(?:specimen (?:collected|date)|collection date|labs? (?:dated|on))\s*[:：]?\s*({DATE})", text, re.I)
        specimen_dates = {value for raw in specimen if (value := date_value(raw))}
        default_date = next(iter(specimen_dates)) if len(specimen_dates) == 1 else None
        for key, label in LAB_NAMES.items():
            unit = r"U\s*/\s*mL" if key == "marker" else LAB_UNIT
            pattern = rf"\b{label}(?:\s*\(({DATE})\))?[\s:|=]+({NUMBER})[\s|]*({unit})\b"
            for match in re.finditer(pattern, text, re.I):
                when = date_value(match[1]) if match[1] else default_date
                original_unit = re.sub(r"\s+", "", match[3])
                self.add(key, match[2], page, match[0], when=when, unit=original_unit)

    def lab_tables(self,page,text):
        """Resolve measured values by table column, never by numeric proximity."""
        columns=None
        header_line=None
        for line in text.splitlines():
            if not line.strip():
                continue
            cells=[cell.strip() for cell in re.split(r"\s*\|\s*|\s{2,}",line.strip())]
            if len(cells)<3:
                columns=None
                continue
            if re.fullmatch(r"(?:investigation|assay|analyte|test|measurement)",cells[0],re.I):
                dates={i:date_value(cell) for i,cell in enumerate(cells) if re.fullmatch(DATE,cell,re.I)}
                units=next((i for i,cell in enumerate(cells) if re.fullmatch(r"units?",cell,re.I)),None)
                columns=(len(cells),dates,units) if dates and units is not None else None
                header_line=line
                continue
            if columns is None:
                continue
            width,dates,unit_index=columns
            if len(cells)!=width:
                columns=None
                continue
            field=next((field for field,pattern in LAB_NAMES.items() if re.fullmatch(pattern,cells[0],re.I)),None)
            if not field:
                continue
            unit=re.sub(r"\s+","",cells[unit_index])
            unit_pattern=r"U/mL" if field=="marker" else LAB_UNIT
            if not re.fullmatch(unit_pattern,unit,re.I):
                continue
            for index,when in dates.items():
                if when and re.fullmatch(NUMBER,cells[index]):
                    self.add(field,cells[index],page,line,when=when,unit=unit,header=header_line)

    def prose(self, page, text):
        patterns = {
            "age": r"\b(?:age(?:\s*/\s*sex)?\s*[:=]\s*(\d{2,3})\b|(\d{2,3})(?=\s*(?:[- ]year[- ]old\b|y/o\b)))",
            "diagnosis": rf"\b(?:metastatic diagnosis(?: date)?\s*[:=]\s*|(?:first )?diagnosed with metastatic [^.!?]{{1,90}}?\s+on\s+|metastatic [^.!?]{{1,95}}?diagnosed\s+on\s+)({DATE})",
            "treatment_start": rf"\bfirst.line\b[^.!?]{{0,120}}?\b(?:commenced|began|initiated|started)(?:\s+on)?\s+({DATE})",
            "ecog": r"\b(?:ECOG(?:\s+(?:performance\s+status|PS))?|performance status\s*\(ECOG\))\s*(?:(?:today|at this (?:visit|review)|currently)\s*)?(?:(?:is|remains|was)\s*)?[:=]?\s*([0-4])\b",
            "sites": r"\b(\d{1,2})\s+(?:distinct\s+)?metastatic\s+(?:organ\s+)?sites\b",
            "toxicity": r"\bCTCAE\s+grade\s+([0-3])\b",
            "severity": r"\b(?:overall )?symptom severity(?: score)?\s*[:=]\s*([0-4](?:\.\d+)?)\s*/\s*4\b",
            "hospitalizations": r"\b(\d{1,2}|no|zero)\s+hospital\s*(?:admissions?|izations?|isations?)\s+(?:(?:reported|documented)\s+)?(?:in|over|during)\s+(?:the\s+)?(?:past|preceding|last)\s+(?:90\s+days|3\s+months)\b",
        }
        for key, pattern in patterns.items():
            for match in re.finditer(pattern, text, re.I):
                prefix = text[max(0,match.start()-45):match.start()]
                if key == "ecog" and re.search(r"\b(?:prior|previous|historical|baseline)\s*$", prefix, re.I):
                    continue
                if key in {"toxicity","sites"} and UNCERTAIN.search(prefix.split(".")[-1]):
                    continue
                if key == "age" and re.search(r"\b(?:for|past|over|last|approximately)\s*$", prefix, re.I):
                    continue
                if key == "sites" and re.search(r"\b(?:up to|at least|more than|fewer than|approximately|around)\s*$", prefix, re.I):
                    continue
                raw = "0" if key == "hospitalizations" and match[1].lower() in {"no","zero"} else next(group for group in match.groups() if group is not None)
                passage=match[0]
                if key=="toxicity":
                    passage=text[max(text.rfind(".",0,match.start())+1,match.start()-85):match.end()]
                self.add(key,raw,page,passage,unit="years" if key=="age" else None)
        for match in re.finditer(r"\bECOG(?:\s+(?:performance status|PS))?\s*(?:remains|is|:)\s*([0-4])\s*[,;]?\s*unchanged\b",text,re.I):
            self.add("ecog_change","0",page,match[0],method="derived")
        for match in re.finditer(r"\bECOG(?: performance status| PS)?\s*(?:today\s*)?(?:is\s*)?[:=]?\s*([0-4])\s*[,;]\s*(?:compared (?:with|to)|previously|prior)\s+([0-4])\b(?: at the previous review)?", text, re.I):
            self.add("ecog_change", str(int(match[1])-int(match[2])), page, match[0], method="derived")
        for match in re.finditer(rf"\bCA\s*15[-– ]?3\b\s*(?:increased|rose|decreased|fell|changed)\s+from\s+({NUMBER})(?:\s*U/mL)?\s+to\s+({NUMBER})\s*U/mL",text,re.I):
            previous, current = map(float,match.groups())
            if previous > 0 and current >= 0:
                self.add("marker_change",str((current-previous)/previous),page,match[0],method="derived")
        self.explicit_categories(page, text)

    def explicit_categories(self, page, text):
        for match in re.finditer(r"\b(?:HR|ER)\s*[- ]?(?:positive|\+)\s*(?:[,/]\s*(?:PR\s*[- ]?positive\s*[,/])?\s*|\s+)(?:and\s+)?HER2\s*[- ]?negative\b", text, re.I):
            self.add("subtype", match[0], page, match[0], value="HR+/HER2-")
        for match in re.finditer(r"\b(?:molecular subtype|receptor status|phenotype)\s*[:=]\s*HER2[- ]positive\b",text,re.I):
            self.add("subtype",match[0],page,match[0],value="HER2+")
        for key,context in (("response",r"(?:(?:latest|current) (?:overall )?response|overall (?:response|assessment))"),("previous_response",r"(?:(?:prior|previous|preceding) (?:overall )?response(?: at the [^.;]{1,40} assessment)?|at the previous review,? the overall response)")):
            for match in re.finditer(rf"\b{context}\s*(?::|was|is|documented as)\s*(complete response|partial response|stable disease|progressive disease|CR|PR|SD|PD)\b",text,re.I):
                before=text[max(0,match.start()-45):match.start()]
                if key=="response" and re.search(r"(?:prior|previous|preceding|previous review,? the)\s*$",before,re.I):
                    continue
                self.add(key,match[1],page,match[0])
        for match in re.finditer(HER2_POSITIVE,text,re.I):
            prefix=text[max(0,match.start()-45):match.start()].rsplit(".",1)[-1]
            if not UNCERTAIN.search(prefix) and not re.search(r"\b(?:not|prior|previous)\s*$",prefix,re.I):
                self.add("subtype",match[0],page,match[0],value="HER2+")
        for match in re.finditer(r"\btriple[- ]negative\b",text,re.I):
            prefix=text[max(0,match.start()-23):match.start()]
            if not re.search(r"\b(?:not|possible|rule out|prior)\s*$",prefix,re.I):
                self.add("subtype",match[0],page,match[0],value="Triple negative")
        for match in re.finditer(r"\bfirst.line\b[^.!?]{0,175}",text,re.I):
            passage=match[0]
            prefix=text[max(0,match.start()-40):match.start()].rsplit(".",1)[-1]
            if UNCERTAIN.search(passage) or re.search(r"\b(?:never|no|not|future|proposed|plan(?:ned)?|consider(?:ing)?)\b",passage+" "+prefix,re.I):
                continue
            classes={
                "HER2-directed":bool(re.search(HER2_DRUGS,passage,re.I)),
                "Endocrine + CDK4/6":bool(re.search(ENDOCRINE,passage,re.I) and re.search(CDK,passage,re.I)),
                "Chemo + immunotherapy":bool(re.search(CHEMO,passage,re.I) and re.search(IMMUNO,passage,re.I)),
            }
            if not any(classes.values()):
                classes["Endocrine"]=bool(re.search(ENDOCRINE,passage,re.I) and not re.search(CHEMO+"|"+IMMUNO,passage,re.I))
                classes["Chemotherapy"]=bool(re.search(CHEMO,passage,re.I) and not re.search(ENDOCRINE+"|"+IMMUNO,passage,re.I))
            choices=[key for key,value in classes.items() if value]
            if len(choices)==1:
                self.add("regimen",passage,page,passage,value=choices[0])
        for match in SITES.finditer(text):
            organ_set=exhaustive_sites(match[0])
            if organ_set is None:
                continue
            self.add("sites",match[1],page,match[0],method="derived",value=len(organ_set))
            for site in DISTANT_SITE:
                self.add(site,match[1],page,match[0],value="Yes" if site in organ_set else "No")
        for match in re.finditer(r"\b(?:radiolog(?:ical|ic)\s+progressive disease|(?:latest|current) response\s*:\s*(?:PD|progressive disease)|interval progression of (?:hepatic |osseous )?metastatic disease)\b",text,re.I):
            prefix=text[max(0,match.start()-27):match.start()]
            if not re.search(r"\b(?:no|without|possible|suspected|prior|previous)\s*$",prefix,re.I):
                self.add("response",match[0],page,match[0],value="PD")
        for key, anatomy in DISTANT_SITE.items():
            findings=rf"\b(?:(no(?: evidence of)?|without(?: evidence of)?|negative for|known|confirmed|documented)\s+)?{anatomy}\s+metasta(?:ses|sis|tic disease)\b"
            for match in re.finditer(findings,text,re.I):
                prefix=text[max(0,match.start()-55):match.start()].rsplit(".",1)[-1]
                if UNCERTAIN.search(prefix) or re.search(r"\b(?:history of|prior|previous|no longer)\s*$",prefix,re.I):
                    continue
                negative=bool(match[1] and re.match(r"(?:no|without|negative)\b",match[1],re.I))
                self.add(key,match[0],page,match[0],value="No" if negative else "Yes")
            for match in re.finditer(rf"\bknown metastatic disease involves\s+[^.!?]{{0,80}}?\b{anatomy}\b",text,re.I):
                if not UNCERTAIN.search(match[0]):
                    self.add(key,match[0],page,match[0],value="Yes")

    def derive(self):
        if len({source["value"] for source in self.candidates["ecog"]})>1:
            self.candidates["ecog_change"]=[source for source in self.candidates["ecog_change"] if source["method"]!="derived"]
        landmark = self.landmark or self.unique("landmark")
        if landmark:
            self.landmark = landmark
            for key in ("albumin","haemoglobin","marker"):
                self.candidates[key] = [item for item in self.candidates[key] if not item["date"] or item["date"] <= landmark]
            for field, base in (("line_days", "treatment_start"), ("metastatic_days", "diagnosis")):
                start = self.unique(base)
                if start:
                    duration = (date.fromisoformat(landmark) - date.fromisoformat(start)).days
                    for source in self.candidates[base] + self.candidates["landmark"]:
                        self.add(field,str(duration),source["page"],source["passage"],method="derived")
        marker = self.candidates["marker"]
        if marker and all(item["date"] and item["unit"].lower()=="u/ml" for item in marker):
            dates = sorted({item["date"] for item in marker})
            if len(dates) >= 2:
                old,new = ([item for item in marker if item["date"] == day] for day in dates[-2:])
                if len({item["value"] for item in old}) == len({item["value"] for item in new}) == 1 and old[0]["value"] > 0:
                    change=(new[0]["value"]-old[0]["value"])/old[0]["value"]
                    for source in old+new:
                        self.add("marker_change",source["original"],source["page"],source["passage"],
                                 when=source["date"],unit=source["unit"],method="derived",value=change,header=source.get("header_passage"))

    def unique(self, key):
        values = {item["value"] for item in self.candidates[key]}
        return next(iter(values)) if len(values) == 1 else None

    def accept_semantic(self, items, chunks, allowed):
        """Return rejection counts without retaining model-supplied clinical text."""
        rejected=Counter()
        for item in items:
            if not isinstance(item,dict) or set(item)!={"field","value","page","passage"}:
                rejected["invalid item structure"]+=1
                continue
            field,value,page,quote=(item[key] for key in ("field","value","page","passage"))
            if not isinstance(field,str) or not isinstance(value,str) or value not in allowed.get(field,()):
                rejected["unsupported feature or category"]+=1
                continue
            windows=[chunk for chunk in chunks if type(page) is int and chunk["page"]==page]
            if not windows or not isinstance(quote,str):
                rejected["invalid page or passage"]+=1
                continue
            matches=list(anchored_passages(quote,windows))
            if not matches:
                rejected["passage did not match the cited page"]+=1
                continue
            reasons=set()
            for passage,prefix in matches:
                if UNCERTAIN.search(passage) or UNCERTAIN.search(prefix):
                    reasons.add("uncertain surrounding context")
                    continue
                if field in DISTANT_SITE:
                    anatomy=DISTANT_SITE[field]
                    listed=exhaustive_sites(passage)
                    if listed is not None:
                        if (field in listed)!=(value=="Yes"):
                            reasons.add("selected finding contradicted the complete site list")
                            continue
                        self.add(field,passage,page,passage,method="qwen",value=value)
                        break
                    if not re.search(rf"\b{anatomy}\b",passage,re.I) or not re.search(r"\bmetasta|\binvolvement\b",passage,re.I):
                        reasons.add("site evidence did not establish metastatic involvement")
                        continue
                    negative=bool(re.search(rf"\b(?:no(?: evidence of)?|without(?: evidence of)?|negative for)\s+[^.!?]{{0,30}}?\b{anatomy}\b",passage,re.I))
                    preceding_negative=re.search(r"\b(?:no(?: evidence of)?|without|negative for)\s*$",prefix,re.I)
                    if negative!=(value=="No") or preceding_negative:
                        reasons.add("site evidence did not establish the selected positive or negative finding")
                        continue
                if field=="response" and re.match(r"^(?:prior|previous|preceding|earlier)\b",passage,re.I):
                    reasons.add("prior response cited as current")
                    continue
                if field=="previous_response" and not re.search(r"\b(?:prior|previous|preceding|earlier|formerly)\b",passage,re.I):
                    reasons.add("passage did not identify a prior response")
                    continue
                self.add(field,passage,page,passage,method="qwen",value=value)
                break
            else:
                rejected[sorted(reasons)[0]]+=1
        return rejected

    def result(self, llm_status, warnings):
        fields={}
        for key in self.labels:
            sources=self.candidates[key]
            if self.landmark:
                sources=[item for item in sources if not item["date"] or item["date"] <= self.landmark]
            if key in {"albumin","haemoglobin"} and sources and all(item["date"] for item in sources):
                latest=max(item["date"] for item in sources)
                sources=[item for item in sources if item["date"]==latest]
            distinct={item["value"] for item in sources}
            status="conflicting" if len(distinct)>1 else "review" if distinct else "missing"
            fields[key]={"feature":key,"status":status,"value":next(iter(distinct)) if len(distinct)==1 else None,
                         "sources":sources,"verification_status":"unverified"}
        count=sum(field["status"]=="review" for field in fields.values())
        result="empty" if not any(field["sources"] for field in fields.values()) else "review"
        return {"fields":fields,"metadata":{key:self.candidates[key] for key in sorted(METADATA) if self.candidates[key]},
                "extraction":{"status":result,"matched_fields":count,"llm_status":llm_status,"warnings":warnings},
                "llm_used":llm_status in {"completed","partial"}}
