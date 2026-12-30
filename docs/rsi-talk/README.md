# RSI 论文深度讲解

[下载 27 页精简版](wtt-rsi-deep-dive-zh.pptx) · [40 页融合中文版与原图翻译源码](fusion/README.md)

讲解从工具轨迹入手，依次介绍世界任务决策树、GATES 评分和 RSI 评估能力体系。演示稿有 27 页，包含讲稿备注、原生 PowerPoint 图形和表格。正文安排如下。

| 页 | 内容 |
| --- | --- |
| 1–4 | 研究问题、总体架构、世界任务决策树 |
| 5–7 | 库存对账的叶份额、任务组合与树编辑 |
| 8–12 | GATES 核心图和付款账户核验演算 |
| 13–16 | RSI 核心图、课程准入、库存续例及独立校准 |
| 17–20 | 受控账务调整与公开 Banking77 的两种决策 |
| 21–24 | APB 否决与稳定性、选样与增长的证据、使用流程 |
| 25–27 | 种子树和评分配置、缺口与奖励、十轮回放 |

库存对账和付款核验使用教学数据。账务调整是论文中的受控验证。Banking77 和 APB 使用公开基准的冻结记录。讲稿备注给出了相应论文小节和证据位置。

## 验算

在仓库根目录运行：

```sh
python3 docs/rsi-talk/examples.py
python3 docs/rsi-talk/check_deck.py
```

前一条命令使用仓库的参考实现及冻结记录核查主要案例和数值。后一条检查 PPTX 包关系、四张核心图、11 张原生表格、27 页讲稿备注及关键内容。

## 修改与构建

可直接编辑 PowerPoint 中的图形、文字和表格。也可在提供 Node.js 与 `@oai/artifact-tool` 的环境中修改 `build.mjs`，再执行：

```sh
node docs/rsi-talk/build.mjs docs/rsi-talk/wtt-rsi-deep-dive-zh.pptx
python3 docs/rsi-talk/check_deck.py
```

字体默认为 Arial Unicode MS。可通过 `RSI_SLIDE_FONT` 指定已安装并覆盖中文和数学符号的字体。更换字体后重新检查渲染效果。
