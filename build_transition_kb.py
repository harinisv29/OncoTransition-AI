"""Extract and attribute permitted ESME PDF sections into a local FAISS knowledge base."""
import json
import re
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transition_data import DATA
from transition_evidence import literature


def main():
    root=DATA/"literature"
    paper=next(p for p in literature() if p["id"]=="esme-pfs")
    rows=literature()
    sections=("Study population","Variables and definitions","Outcomes","Discussion","Conclusions")
    for page_number,page in enumerate(PdfReader(root/"courtinard-2023.pdf").pages,1):
        page_text=page.extract_text() or ""
        if page_number>9:break
        for heading in sections:
            matched=re.search(r"(?m)^"+re.escape(heading)+r"\s*$",page_text)
            if not matched:continue
            remainder=page_text[matched.end():]
            following=re.search(r"(?m)^(?:Methods|Results|Outcomes|Discussion|Conclusions|Ethics declarations|References)\s*$",remainder)
            if following:remainder=remainder[:following.start()]
            cleaned=re.sub(r"\s+"," ",remainder).strip()
            for offset in range(0,min(len(cleaned),1600),800):
                chunk=cleaned[offset:offset+800]
                if len(chunk)<120:continue
                rows.append({**paper,"id":f"esme-pfs-p{page_number}-{len(rows)}","parent":"esme-pfs",
                             "section":f"{heading}, page {page_number}","passage":chunk,
                             "tags":heading.lower(),"attribution":"CC BY 4.0; whitespace cleaned from publisher PDF"})
    model=SentenceTransformer(str(root/"embedding_model"),device="cpu",local_files_only=True)
    vectors=model.encode([f"{r['title']} {r['section']} {r['passage']} {r['tags']}" for r in rows],
                         normalize_embeddings=True,show_progress_bar=False)
    index=faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index,str(root/"oncology.faiss"))
    (root/"indexed_passages.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(f"Indexed {len(rows)} local oncology passages.")
if __name__=="__main__":main()
