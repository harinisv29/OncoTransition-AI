"""Local evidence retrieval and Ollama structured selection."""
from functools import lru_cache
import json
import re
from urllib.request import ProxyHandler, Request, build_opener
from urllib.error import URLError
from transition_data import DATA,SOURCE

MODEL="qwen2.5:7b"
OLLAMA="http://127.0.0.1:11434"
LOCAL_HTTP=build_opener(ProxyHandler({}))


def ollama(prompt,system,timeout=55):
    body=json.dumps({"model":MODEL,"prompt":prompt,"system":system,"format":"json","stream":False,
                     "keep_alive":0,"options":{"temperature":0,"num_ctx":3072,"num_predict":360}}).encode()
    try:
        with LOCAL_HTTP.open(Request(OLLAMA+"/api/generate",data=body,headers={"Content-Type":"application/json"}),
                     timeout=timeout) as response:
            out=json.loads(response.read())
        return json.loads(out["response"]),out.get("eval_count")
    except (OSError,URLError,KeyError,ValueError,TypeError):
        return None,None


def available():
    try:
        with LOCAL_HTTP.open(OLLAMA+"/api/tags",timeout=2) as response:
            return MODEL in {item["name"] for item in json.loads(response.read())["models"]}
    except (OSError,ValueError,KeyError):
        return False


def literature():
    return json.loads(SOURCE.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def index():
    path=DATA/"literature"/"embedding_model"
    if not path.is_dir():
        return None
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(str(path),device="cpu",local_files_only=True)
    if (path.parent/"oncology.faiss").is_file() and (path.parent/"indexed_passages.json").is_file():
        rows=json.loads((path.parent/"indexed_passages.json").read_text(encoding="utf-8"))
        search=faiss.read_index(str(path.parent/"oncology.faiss"))
        if search.ntotal==len(rows):
            return model,search,rows
    rows=literature()
    vectors=model.encode([f"{r['title']} [{r['section']}] {r['passage']} {r['tags']}" for r in rows],
                         normalize_embeddings=True,show_progress_bar=False)
    search=faiss.IndexFlatIP(vectors.shape[1])
    search.add(np.asarray(vectors,np.float32))
    return model,search,rows


def retrieve(query,k=3):
    rows=literature()
    stopwords={"a","an","and","about","are","can","do","does","find","for","from","i","in","is","it",
               "me","my","of","on","or","please","show","some","the","this","to","what","which","with"}
    terms=set(re.findall(r"[a-z0-9]+",query.lower()))-stopwords
    if not terms: return []
    def lexical(row):
        return len(terms & set(re.findall(r"[a-z0-9]+",(row["tags"]+" "+row["passage"]).lower())))
    built=index()
    if built:
        model,search,rows=built
        vector=model.encode([query],normalize_embeddings=True,show_progress_bar=False)
        scores,ids=search.search(vector,len(rows))
        candidates=[(float(score)+.085*lexical(rows[i]),rows[i]) for score,i in zip(scores[0],ids[0])
                    if i>=0 and (score>.28 or lexical(rows[i])>0)]
    else:
        candidates=[(lexical(row),row) for row in rows if lexical(row)]
    unique={}
    for _,row in sorted(candidates,key=lambda pair:pair[0],reverse=True):
        unique.setdefault(row.get("parent",row["id"]),row)
    return list(unique.values())[:k]


def explanation(prob,features,shap,landmark):
    contribution={r["feature"]:r for r in shap["contributions"]}
    ranked=sorted(contribution,key=lambda key:abs(contribution[key]["shap"]),reverse=True)[:4]
    query="first-line metastatic breast cancer second-line initiation "+" ".join(
        str(features[key]) for key in ("subtype","regimen") if features.get(key) is not None
    )+" "+" ".join(key.replace("_"," ") for key in ranked)
    evidence=retrieve(query)
    selected=[r["id"] for r in evidence]
    lookup={r["id"]:r for r in evidence}
    data={"probability":prob,"landmark":landmark,"features":features,"shap":[contribution[k] for k in ranked],
          "evidence":[{"id":r["id"],"passage":r["passage"]} for r in evidence],
          "limitation":"Synthetic research only; SHAP is associational. No clinical advice."}
    result,count=ollama(json.dumps(data),(
        "You organize supplied research evidence. Return only JSON with keys factors and references, both arrays "
        "of exact names from the JSON input. Select the two to four most relevant listed SHAP features and up to "
        "two supplied evidence ids. No probabilities, findings, prose, extra fields or treatment advice."))
    used=False
    if (isinstance(result,dict) and set(result)=={"factors","references"}
        and isinstance(result["factors"],list) and isinstance(result["references"],list)
        and 1<=len(result["factors"])<=4 and len(result["references"])<=2
        and all(isinstance(x,str) and x in ranked for x in result["factors"])
        and all(isinstance(x,str) and x in lookup for x in result["references"])):
        ranked=list(dict.fromkeys(result["factors"]))
        selected=list(dict.fromkeys(result["references"]))
        used=True
    notes=[]
    for key in ranked:
        change=contribution[key]["shap"]
        notes.append(f"{key.replace('_',' ')} ({features[key] if features[key] is not None else 'unknown'}) "
                     f"{'raised' if change>=0 else 'lowered'} the model estimate by {abs(change)*100:.1f} percentage points.")
    return {"mode":"Qwen2.5 7B-grounded explanation" if used else "Deterministic fallback","local_tokens":count,
            "summary":f"For this fictional profile the model estimates {prob:.1%} probability of second-line initiation by day 90, before death. "+" ".join(notes),
            "evidence":[lookup[k] for k in selected],
            "limits":"Associations within the simulation. Published evidence gives clinical context and does not validate the probability.",
            "missing":[k for k,v in features.items() if v is None]}
