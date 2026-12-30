"""Verify source art, the translated figures, and the released PowerPoint."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from math import isclose
from pathlib import Path, PurePosixPath
from posixpath import normpath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from pypdf import PdfReader
from pypdf.generic import FloatObject

from translate_figures import FILES, SHOW

HERE=Path(__file__).resolve().parent
NS={
    "a":"http://schemas.openxmlformats.org/drawingml/2006/main",
    "p":"http://schemas.openxmlformats.org/presentationml/2006/main",
    "r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
EXHIBITS={
    4:["fig1_overview"],5:["fig2_tree"],11:["fig3_gates"],19:["fig4_loop"],
    31:["fig5_empirical","fig5_a"],32:["fig5_b"],33:["fig5_c"],
}
TABLES=(7,8,9,10,13,15,16,17,18,20,24,26,27,29,34,35,38,39)
SENTINELS={7:["共享发货额度","本次分配"],14:["0.68","0.55","0.48"],17:["0.29"],18:["0.5525"],
           23:["36 个候选","准入 12 条"],27:["+33.75","290/480"],30:["0.0701","7.32%"],
           32:["38.89%","55.56%"],33:["−54.86"],34:["+0.83","+4.12"]}

def compare_operands(a,b):
    if isinstance(a,FloatObject) or isinstance(b,FloatObject):
        return isclose(float(a),float(b),abs_tol=1e-7,rel_tol=2e-8)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(compare_operands(x,y) for x,y in zip(a,b))
    return a==b

def verify_vector_art(source,translated):
    for stem,(sha,labels) in FILES.items():
        original=source/(stem+".pdf")
        assert sha256(original.read_bytes()).hexdigest()==sha, stem
        out=translated/(stem+"-zh.pdf")
        a=PdfReader(original).pages[0]
        b=PdfReader(out).pages[0]
        assert a.mediabox==b.mediabox, stem
        orig=a.get_contents().operations
        merged=b.get_contents().operations
        assert merged[0][1]==b"q" and len(merged)>len(orig), stem
        replaced=0
        for idx,((inputs, op),(newinputs,newop)) in enumerate(zip(orig,merged[1:])):
            if op in SHOW and newop==b"Tj" and newinputs==[""] and inputs!=[""]:
                replaced+=1
                continue
            assert op==newop and compare_operands(inputs,newinputs),(stem,idx,op,newop)
        assert replaced>=len(labels), stem
        translated_text=b.extract_text()
        assert all(label.zh in translated_text for label in labels.values()), stem
    print("PASS: figure dimensions, vector art, math, axes and plot operators match the source PDFs.")

def extract_text(xml):
    return " ".join(el.text or "" for el in ET.fromstring(xml).findall(".//a:t",NS))

def verify_pptx(file,translated):
    with ZipFile(file) as z:
        assert z.testzip() is None
        names=set(z.namelist())
        deck=ET.fromstring(z.read("ppt/presentation.xml"))
        assert len(deck.findall(".//p:sldId",NS))==40
        for part in sorted(p for p in names if p.endswith(".rels")):
            directory=PurePosixPath(part).parent.parent
            for rel in ET.fromstring(z.read(part)):
                target=rel.attrib["Target"]
                assert rel.get("TargetMode")!="External",(part,target)
                resolved=target.lstrip("/") if target.startswith("/") else normpath(str(directory/target))
                assert resolved in names,(part,resolved)
        for i in range(1,41):
            slide=f"ppt/slides/slide{i}.xml"
            raw=z.read(slide)
            notes=extract_text(z.read(f"ppt/notesSlides/notesSlide{i}.xml"))
            assert "Notes" in notes and "Sources" in notes, i
            for token in SENTINELS.get(i,()):
                assert token in extract_text(raw),(i,token)
            root=ET.fromstring(raw)
            if i in TABLES:
                assert root.find(".//a:tbl",NS) is not None,i
            if i in EXHIBITS:
                rels={r.attrib["Id"]:r.attrib["Target"] for r in ET.fromstring(z.read(f"ppt/slides/_rels/slide{i}.xml.rels"))}
                actual=[]
                for image in root.findall(".//p:pic",NS):
                    key=image.find(".//a:blip",NS).attrib["{"+NS["r"]+"}embed"]
                    rel=rels[key]
                    actual.append(z.read(rel.lstrip("/") if rel.startswith("/") else normpath("ppt/slides/"+rel)))
                expected=[(translated/(stem+"-zh.png")).read_bytes() for stem in EXHIBITS[i]]
                assert actual==expected,i
    print("PASS: 40 slides, 40 speaker notes, 18 editable tables, and 8 exact embedded figure assets.")

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("deck",nargs="?",type=Path,default=HERE/"wtt-rsi-fusion-zh.pptx")
    parser.add_argument("--images",type=Path,default=HERE/"figures-zh")
    parser.add_argument("--vector-source",type=Path)
    options=parser.parse_args()
    if options.vector_source:
        verify_vector_art(options.vector_source,options.images)
    verify_pptx(options.deck,options.images)
