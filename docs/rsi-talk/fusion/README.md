# RSI 论文深度讲解 · 40 页融合中文版

[下载 40 页 PowerPoint](wtt-rsi-fusion-zh.pptx)

融合版包括世界任务决策树、GATES 和 RSI 评估，使用库存分配、付款校验、账务调整和 Banking77 案例串联。每页包括讲者备注。论文图 1–5 沿用投稿 PDF 的原版式，只替换说明标签。图 5 在第 31 页保留完整三联图，第 31–33 页分别放大三个原面板。

| 论文图 | 幻灯片 | 原 PDF |
| --- | --- | --- |
| 图 1 · 自适应训练与评估 | 4 | [fig1_overview.pdf](../../../paper/figures/fig1_overview.pdf) |
| 图 2 · 世界任务决策树 | 5 | [fig2_tree.pdf](../../../paper/figures/fig2_tree.pdf) |
| 图 3 · GATES 评分 | 11 | [fig3_gates.pdf](../../../paper/figures/fig3_gates.pdf) |
| 图 4 · RSI 课程循环 | 19 | [fig4_loop.pdf](../../../paper/figures/fig4_loop.pdf) |
| 图 5 · 结果对照 | 31–33 | [fig5_empirical.pdf](../../../paper/figures/fig5_empirical.pdf) |

## 复建与校验

PPTX 中的正文、其他示意图和表格可编辑。论文原图以 260 DPI 图像嵌入。翻译在 [translate_figures.py](translate_figures.py) 中维护，保留原版矢量图形、公式、数据与坐标轴。已生成的 [中文图资产](figures-zh) 随版本发布，复建幻灯片时可直接使用。

在仓库根目录运行以下命令。构建使用 Node.js 24 和已经安装的 `@oai/artifact-tool`（验证版本 2.8.268）。PDF 及图像校验使用 [requirements.txt](requirements.txt) 列出的 Python 依赖。

```sh
python3 -m pip install -r docs/rsi-talk/fusion/requirements.txt
node docs/rsi-talk/fusion/build.mjs /tmp/wtt-rsi-fusion-zh.pptx
python3 docs/rsi-talk/fusion/verify.py /tmp/wtt-rsi-fusion-zh.pptx
python3 docs/rsi-talk/examples.py
```

需要重新生成中文图时，使用 Poppler 的 `pdftoppm` 和支持中文的 TrueType 字体。参考生成字体为 Arial Unicode MS。使用其他字体时，字形与字距可能有差异。独立再生成与矢量保真检查示例：

```sh
python3 docs/rsi-talk/fusion/translate_figures.py \
  --font '/System/Library/Fonts/Supplemental/Arial Unicode.ttf' \
  --output /tmp/rsi-figures-zh
python3 docs/rsi-talk/fusion/verify.py \
  --images /tmp/rsi-figures-zh --vector-source paper/figures
```

最后一条命令将重新生成的图与发布版 PPTX 比对。比较字节时需使用相同字体和渲染器。更换环境后，可用生成的图片替换对应资产再构建，并检查新版本。
