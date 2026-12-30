"""Replace English PDF labels in place. Original vector artwork stays in the PDF."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, TextStringObject
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from PIL import Image

PROJECT = Path(__file__).resolve().parent

@dataclass(frozen=True)
class Label:
    zh: str
    anchor: float | None = None
    align: str = "left"
    bold: bool = False
    max_width: float | None = None
    math: str | None = None

def center(zh, anchor, bold=False, max_width=None):
    return Label(zh, anchor, "center", bold, max_width)

def right(zh, anchor):
    return Label(zh, anchor, "right")

def title(zh, max_width=None):
    return Label(zh, bold=True, max_width=max_width)

FILES = {
    "fig1_overview": ("e480bfa86f37276dc8e6aed97318f3df7d0a708f787b8f63b6640f07a088b2dd", {
        "Tool-using agent: adaptive training and measurement": title("工具型智能体：自适应训练与评估"),
        "Agent rollouts": center("智能体运行轨迹", 66.5, True, 102),
        "Policy + tool calls": center("策略与工具调用", 66.5, max_width=102),
        "Log versioned traces": center("记录带版本的轨迹", 66.5, max_width=102),
        "World-task tree": center("世界任务决策树", 182.5, True, 102),
        "Map exercised leaves": center("映射实际触达的叶", 182.5, max_width=102),
        "Assign path shares": center("分配路径份额", 182.5, max_width=102),
        "GATES score": center("GATES 评分", 298.5, True, 102),
        "Evidence and probes": center("证据与扰动探针", 298.5, max_width=102),
        "Veto and Shapley": center("否决与 Shapley 归因", 298.5, max_width=102),
        "Curriculum": center("课程生成", 414.5, True, 102),
        "Synthesize from deficits": center("根据缺口合成任务", 414.5, max_width=102),
        "Gate · Quantile · Novelty": center("门控、分位、新颖性", 414.5, max_width=102),
        "Policy update": center("策略更新", 530.5, True, 102),
        "Train on admitted S": center("用准入的 S 任务训练", 530.5, max_width=102),
        "Candidate checkpoint": center("候选检查点", 530.5, max_width=102),
        "Next round uses the accepted tree and policy": center("下一轮使用通过校准的任务树和策略", 290, max_width=190),
        "RSI evaluation": title("RSI 评估"),
        "Score calibration": Label("评分校准"),
        "Target gain and retention": Label("目标增益与旧能力保留"),
        "Sealed outcome panel": Label("封存留出集检验结果"),
    }),
    "fig2_tree": ("8b958848aa4d4f3187f568ce7c8d4e2f77ee0e301b772614f72b3fe124f312aa", {
        "(a) Task path": title("(a) 任务路径"),
        "(b) Typed tree edits": title("(b) 树编辑类型"),
        "(c) Composition": title("(c) 任务组合"),
        "Root": Label("根"), "Task": Label("任务"), "Branch": Label("分支"),
        "Step 1": Label("步骤 1"), "Step 2": Label("步骤 2"), "Leaf": Label("叶"),
        "Path weight": center("路径权重", 57, True),
        "Ramify": title("分裂叶"), "Judge dispersion": Label("判分分歧"),
        "Insert-step": title("插入步骤"), "Recurring sub-goal": Label("重复出现的子目标", max_width=68),
        "Sprout": title("补叶"), "Uncovered entity": Label("未覆盖的实体"),
        "Graft": title("嫁接子树"), "Deficit across tasks": Label("跨任务缺口"),
        "Prune": title("裁剪"), "Inactive low mass": Label("低权重且未使用"),
        "Check (I1)–(I5), then commit": center("通过 I1–I5 检查后提交", 180, max_width=118),
        "S · Single": title("S 单任务"), "One leaf": Label("只触达一个叶", max_width=65),
        "J · Joint": title("J 联合任务"), "LCA below root": Label("最近公共祖先在根下", max_width=65),
        "C · Cross-branch": title("C 跨分支任务"), "LCA at root": Label("最近公共祖先是根", max_width=65),
        "Filled leaf = exercised": center("实心叶表示已触达", 308),
        "Dashed ring = LCA": center("虚线圈表示最近公共祖先", 308, max_width=110),
        "Middle nodes hidden": center("图中省略中间节点", 308),
    }),
    "fig3_gates": ("79c293bc88fb272adc5782d1e212dff1cad29db32fb44151f388bc0b9942be50", {
        "Rubric judge · Clean evidence": title("量规判分：原始证据"),
        "Probe replay · Budgeted LP": title("探针重放：预算约束线性规划"),
        "K judgments per rubric leaf": Label("次判分／每个叶节点", math="prefix"),
        "Trajectory score · Mix and weight leaves": title("轨迹评分：混合叶分后按份额加权"),
        "S · Segment credit": title("S 片段信用"),
        "G · Critical-node veto": title("G 关键节点否决"),
        "Entity attribution": title("实体归因"),
        "Shapley over segments": center("片段 Shapley 归因", 57.5, max_width=100),
        "Active critical ": Label("触达的关键节点", max_width=50, math="suffix"),
        "Partition raw deficits": center("分摊原始缺口", 298.5),
    }),
    "fig4_loop": ("bedd4374eb80b8f87e739c942c2830811d4182b2bb46502c4b87c06b089ce18d", {
        "Round state": title("本轮状态"),
        "1  Discover": title("1 发现缺口"),
        "Rank leaf and entity deficits": Label("按叶缺口与实体缺口排序"),
        "Sample the learnability frontier": Label("从可学习区间采样"),
        "2  Synthesize": title("2 合成候选"),
        "Instantiate S, J, C and probes": Label("生成 S、J、C 任务与探针变体"),
        "Propose growth edits": Label("提出树生长编辑"),
        "3  Validate": title("3 验证准入"),
        "Apply gate, quantile and novelty": Label("检查门控、分位和新颖性"),
        "Log all candidates": Label("记录所有候选"),
        "4  Integrate": title("4 整合更新"),
        "S to train; J/C to validation": Label("S 进入训练，J/C 进入适应验证"),
        "Reweight and commit valid edits": Label("更新权重并提交合规编辑"),
        "Updated state": title("更新后的状态"),
        "Sealed holdout · outcome verification": center("封存留出集：验证结果", 119.5),
    }),
    "fig5_empirical": ("16eb1817c886af5a9906bef3b0274a60749619ebc35d8e87a2c7e5b589802565", {
        "Kendall difference (GATES − Tree-mean)": center("Kendall 相关差（GATES − 树加权均值）", 133.36, max_width=165),
        "Inventory": right("库存", 43.1),
        "Tau2": right("τ²", 43.1),
        "(a) Ranking contrast": title("(a) 排序一致性比较"),
        "Round": center("轮次", 133.36),
        "Exact success rate": center("精确成功率", 207.72),
        "(b) Ten-round curriculum replay": title("(b) 十轮课程回放"),
        "Head, Full": Label("分类头，完整", max_width=39),
        "LoRA, Full": Label("LoRA，完整"),
        "Head, Static tree": Label("分类头，固定树"),
        "LoRA, Static tree": Label("LoRA，固定树"),
        "Full − Static tree (percentage points)": center("完整臂 − 固定树（百分点）", 133.36),
        "Seed 13": right("种子 13", 43.1),
        "Seed 29": right("种子 29", 43.1),
        "Seed 47": right("种子 47", 43.1),
        "(c) CUDA endpoints by seed": title("(c) 各种子的 CUDA 末轮差值", 167),
    }),
}

SHOW = (b"Tj", b"TJ")
TRANSFORM_IDENTITY = (1, 0, 0, 1, 0, 0)
EMPTY = [TextStringObject("")]
FONT = "RSIChinese"
PANEL_SPLITS = (0, 106.7, 279.5, 381.6)

def concat(current, incoming):
    a,b,c,d,e,f = current
    A,B,C,D,E,F = map(float, incoming)
    return a*A+c*B,b*A+d*B,a*C+c*D,b*C+d*D,a*E+c*F+e,b*E+d*F+f

def show_text(args, action):
    parts = args[0] if action == b"TJ" else args
    return "".join(item for item in parts if isinstance(item, str))

def draw(canvas_obj, label, matrix, xy, size, color):
    canvas_obj.saveState()
    canvas_obj.transform(*matrix)
    baseline_x, baseline_y = xy
    if label.align == "center":
        baseline_x = label.anchor - (matrix[4] if matrix[1] == 0 else matrix[5])
    elif label.align == "right":
        baseline_x = label.anchor - matrix[4]
    elif label.anchor is not None:
        baseline_x = label.anchor
    text_width = pdfmetrics.stringWidth(label.zh, FONT, size)
    if label.max_width and text_width > label.max_width:
        size *= label.max_width / text_width
        text_width = label.max_width
    if label.align == "center":
        baseline_x -= text_width / 2
    elif label.align == "right":
        baseline_x -= text_width
    txt = canvas_obj.beginText(baseline_x, baseline_y)
    txt.setFont(FONT, size)
    txt.setFillColorRGB(*color)
    if label.bold:
        canvas_obj.setStrokeColorRGB(*color)
        canvas_obj.setLineWidth(size * .024)
        txt.setTextRenderMode(2)
    txt.textOut(label.zh)
    canvas_obj.drawText(txt)
    canvas_obj.restoreState()

def translate(source, destination, translations):
    writer = PdfWriter(clone_from=source)
    page = writer.pages[0]
    stream = page.get_contents()
    ops = list(stream.operations)
    original = ops[:]
    layer = BytesIO()
    overlay = canvas.Canvas(layer, pagesize=tuple(map(float, (page.mediabox.width,page.mediabox.height))), invariant=1)
    matrix, color, stack = TRANSFORM_IDENTITY, (0,0,0), []
    found = set()
    in_text = False
    for idx, (args, action) in enumerate(original):
        if action == b"q":
            stack.append((matrix,color))
        elif action == b"Q":
            matrix,color = stack.pop()
        elif action == b"cm":
            matrix = concat(matrix,args)
        elif action == b"rg":
            color = tuple(map(float,args))
        elif action == b"g":
            color = (float(args[0]),)*3
        elif action == b"BT":
            in_text, start = True, idx
        elif action == b"ET" and in_text:
            in_text = False
            shows = [(i,show_text(a,o)) for i,(a,o) in enumerate(original[start:idx],start) if o in SHOW]
            value = "".join(t for _,t in shows)
            key = "Active critical " if value.startswith("Active critical ") else value
            label = translations.get(key)
            if label is None:
                continue
            assert key not in found, (source,key)
            found.add(key)
            baseline = next((tuple(map(float,a)) for a,o in original[start:idx] if o == b"Td"), (0,0))
            size = next(float(a[1]) for a,o in original[start:idx] if o == b"Tf")
            if label.math == "prefix":
                shows = shows[1:]  # Preserve the original mathematical K glyph and its font.
                baseline = (7.52,baseline[1])
            elif label.math == "suffix":
                # Every glyph switches via Td. Preserve the exact u_v < theta operators.
                assert "".join(t for _,t in shows[:16]) == key
                assert shows[16][1] == "u", shows[16]
                shows = shows[:16]
            for i,_ in shows:
                ops[i] = (EMPTY,b"Tj")
            draw(overlay,label,matrix,baseline,size,color)
    assert found == set(translations), (source,set(translations)-found)
    assert all(o[1] in SHOW and n[1] in SHOW for o,n in zip(original,ops) if o != n)
    stream.operations = ops
    page.replace_contents(stream)
    overlay.save()
    layer.seek(0)
    page.merge_page(PdfReader(layer).pages[0])
    writer.write(destination)
    translated = PdfReader(destination).pages[0]
    text = translated.extract_text()
    assert all(label.zh in text for label in translations.values()), source

def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=PROJECT.parents[2]/"paper"/"figures")
    cli.add_argument("--output",type=Path,default=PROJECT/"figures-zh")
    cli.add_argument("--font",default="/System/Library/Fonts/Supplemental/Arial Unicode.ttf",type=Path)
    options=cli.parse_args()
    pdfmetrics.registerFont(TTFont(FONT,str(options.font)))
    options.output.mkdir(parents=True,exist_ok=True)
    for stem,(sha,labels) in FILES.items():
        source=options.source/(stem+".pdf")
        if sha256(source.read_bytes()).hexdigest()!=sha:
            raise ValueError(f"Source differs from the submission figure: {source}")
        output=options.output/(stem+"-zh")
        translate(source,output.with_suffix(".pdf"),labels)
        subprocess.run(["pdftoppm","-r","260","-png","-singlefile",str(output.with_suffix(".pdf")),str(output)],check=True)
        print(f"{stem}: {len(labels)} labels translated, source vector operators retained")
    fig5=options.output/"fig5_empirical-zh.png"
    with Image.open(fig5) as image:
        for i,name in enumerate("abc"):
            y0,y1=(round(n*image.height/381.6) for n in PANEL_SPLITS[i:i+2])
            image.crop((0,y0,image.width,y1)).save(options.output/f"fig5_{name}-zh.png")

if __name__=="__main__":
    main()
