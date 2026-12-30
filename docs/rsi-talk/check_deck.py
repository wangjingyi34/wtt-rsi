"""Check the distributed PowerPoint structure and selected teaching content."""

from pathlib import Path
import posixpath
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
}
EXPECTED = {
    3: ("世界任务树", "独立校准", "固定留出集"),
    4: ("库存对账", "实盘批次", "公共祖先"),
    5: ("3/7", "4/7", "27/35"),
    8: ("多视图证据", "扰动探针", "关键子树否决", "片段信用"),
    10: ("预算 0.20", "0.40", "0.50"),
    11: ("0.68", "0.55", "0.48"),
    12: ("0.49", "0.19"),
    13: ("发现缺口", "候选策略", "独立校准", "保留基线"),
    18: ("+32.29", "80%", "25%"),
    19: ("+33.75", "290/480", "27.71"),
    20: ("3,050", "308", "保留固定树"),
    21: ("14.96%", "7.32%", "18.15%"),
    22: ("+31.25", "−2.22", "+4.12"),
}
TABLES = (5, 6, 7, 10, 12, 16, 18, 19, 22, 23, 26)


def get_text(root):
    return " ".join(p.text or "" for p in root.findall(".//a:t", NS))


def inspect(file):
    with ZipFile(file) as archive:
        assert archive.testzip() is None
        parts = set(archive.namelist())
        root = ET.fromstring(archive.read("ppt/presentation.xml"))
        assert len(root.findall(".//p:sldId", NS)) == 27
        for file_name in sorted(part for part in parts if part.endswith(".rels")):
            directory = posixpath.dirname(posixpath.dirname(file_name))
            for relationship in ET.fromstring(archive.read(file_name)):
                if relationship.get("TargetMode") == "External":
                    raise ValueError(f"Unexpected external link in {file_name}")
                path = relationship.attrib["Target"]
                resolved = path.lstrip("/") if path.startswith("/") else posixpath.normpath(posixpath.join(directory, path))
                if resolved not in parts:
                    raise ValueError(f"Broken target {resolved} in {file_name}")
        for n in range(1, 28):
            slide = ET.fromstring(archive.read(f"ppt/slides/slide{n}.xml"))
            notes = ET.fromstring(archive.read(f"ppt/notesSlides/notesSlide{n}.xml"))
            value = get_text(slide)
            assert value and "Sources" in get_text(notes) and "Notes" in get_text(notes), n
            for token in EXPECTED.get(n, ()):
                assert token in value, (n, token)
            if n in TABLES:
                assert slide.find(".//a:tbl", NS) is not None, n
            if n in (3, 4, 8, 13):
                assert len(slide.findall(".//p:sp", NS)) >= 12
                assert not slide.findall(".//p:pic", NS)
    print("PASS PowerPoint: 27 slides, slide notes, native exhibits, key text and package relationships")


if __name__ == "__main__":
    inspect(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("wtt-rsi-deep-dive-zh.pptx"))
