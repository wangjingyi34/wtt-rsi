import { Presentation, PresentationFile } from '@oai/artifact-tool';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const deck = Presentation.create({slideSize:{width:1280,height:720}});
const font = process.env.RSI_SLIDE_FONT || 'Arial Unicode MS';
const c = {paper:'#F8FAFD',white:'#FFFFFF',ink:'#152746',muted:'#465C77',blue:'#2054A5',blueBg:'#EAF1FC',teal:'#13756D',tealBg:'#E6F4F0',gold:'#8C5416',goldBg:'#FFF2DB',red:'#A43936',redBg:'#FCECE9',rule:'#C9D6E7',dark:'#101F3C',light:'#CFDDF5'};
const no = {style:'solid',fill:'none',width:0};
const p = (left,top,width,height)=>({left,top,width,height});
function shape(s,name,x,y,w,h,fill='none',stroke='none',geometry='rect') {
  return s.shapes.add({name,geometry,position:p(x,y,w,h),fill,line:stroke==='none'?no:{style:'solid',fill:stroke,width:1}});
}
const figureRoot = fileURLToPath(new URL('./figures-zh/', import.meta.url));
function originalFigure(slide, file, label, x, y, w, h) {
  const bytes=readFileSync(resolve(figureRoot,file+'-zh.png'));
  return slide.images.add({
    blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:'image/png',alt:label,fit:'contain',position:p(x,y,w,h),
  });
}
function type(s,name,value,x,y,w,h,pt=20,color=c.ink,bold=false,align='left',background='none') {
  const o=shape(s,name,x,y,w,h,background,'none','textbox');
  o.text=value;
  o.text.style={typeface:font,fontSize:pt+'pt',color,bold,alignment:align,verticalAlignment:'middle',wrap:'none',insets:0,autoFit:'none'};
  return o;
}
function text(s,value,x,y,w,h,pt=19,color=c.ink,bold=false,align='left') {
  return type(s,'Text',value,x,y,w,h,pt,color,bold,align);
}
function lines(s,rows,x,y,w,{pt=19,color=c.muted,dy=42,bold=false}={}) {
  rows.forEach((line,i)=>text(s,line,x,y+i*dy,w,dy,pt,color,bold));
}
function rule(s,x,y,w,color=c.rule){shape(s,'Rule',x,y,w,1.5,color);}
function note(s,cues,source) {
  const block=(label,items)=>[{runs:[{run:label,textStyle:{bold:true}}]},...items.map(run=>({bulletCharacter:'•',marginLeft:24,indent:-14,runs:[{run}]}))];
  s.speakerNotes.text=[...block('Notes',cues),{runs:[]},{runs:[]},...block('Sources',source)];
}
function page(section,title,subtitle,footer='WTT-RSI 论文讲解') {
  const s=deck.slides.add();s.background.fill=c.paper;
  shape(s,'Header accent',0,0,1280,8,c.blue);
  type(s,'Section',section,64,28,1152,30,13,c.blue,true);
  type(s,'Title',title,64,66,1152,59,32,c.ink,true);
  type(s,'Subtitle',subtitle,64,134,1152,42,17,c.muted);
  rule(s,64,650,1152);
  text(s,footer,64,656,1095,35,11,c.muted);
  text(s,String(deck.slides.items.length).padStart(2,'0'),1165,656,51,35,12,c.blue,true,'right');
  return s;
}
function heading(s,label,x,y,w,color=c.ink) {
  type(s,'Panel heading',label,x,y,w,37,18,color,true);
  rule(s,x,y+43,w);
}
function pair(s,left,right) {
  [left,right].forEach(([name,rows],i)=>{
    const x=64+i*590;
    heading(s,name,x,216,562,i?c.teal:c.blue);
    lines(s,rows,x,282,562,{dy:51});
  });
}
function box(s,label,detail,x,y,w,h,t='blue') {
  const bg={blue:c.blueBg,teal:c.tealBg,gold:c.goldBg,red:c.redBg}[t];
  const color={blue:c.blue,teal:c.teal,gold:c.gold,red:c.red}[t];
  const b=shape(s,label,x,y,w,h,bg);
  shape(s,'Group accent',x,y,4,h,color);
  type(s,'Panel heading',label,x+16,y+10,w-30,34,17,color,true);
  detail.forEach((l,i)=>text(s,l,x+16,y+47+i*28,w-30,27,13.5,c.ink));
  return b;
}
function link(s,a,b,fromSide='right',toSide='left',color=c.blue,tip=true) {
  return s.shapes.connect(a,b,{kind:'straight',fromSide,toSide,
    line:{style:'solid',fill:color,width:1.8},tail:{type:tip?'triangle':'none',width:'med',length:'sm'}});
}
function stem(s,x1,y1,x2,y2,color=c.rule) {
  const x=Math.min(x1,x2),y=Math.min(y1,y2);
  if(x1!==x2 && y1!==y2) throw new Error('Use orthogonal stems');
  shape(s,'Branch edge',x,y,Math.max(2,Math.abs(x2-x1)),Math.max(2,Math.abs(y2-y1)),color);
}
function strip(s,value,y=569,t='blue'){
  const tint=t==='red'?c.redBg:t==='teal'?c.tealBg:c.blueBg;
  shape(s,'Explanation band',64,y,1152,60,tint);
  text(s,value,84,y+4,1110,50,17,c.ink,true);
}
function seq(s,items,y=238,h=132) {
  const gap=25,w=(1152-gap*(items.length-1))/items.length;
  const bs=items.map(([lbl,rows,t],i)=>box(s,lbl,rows,64+i*(w+gap),y,w,h,t));
  bs.slice(1).forEach((b,i)=>link(s,bs[i],b));
  return bs;
}
function table(s,headers,rows,widths,{x=64,y=221,row=54}={}) {
  const values=[headers,...rows];
  const t=s.tables.add({rows:values.length,columns:headers.length,left:x,top:y,
    width:widths.reduce((a,b)=>a+b,0),height:row*values.length,columnWidths:widths,values});
  t.borders.assign({style:'solid',fill:c.rule,width:0.7});
  values.forEach((rr,r)=>{
    t.rows[r].height=row;
    rr.forEach((_,i)=>{
      const cell=t.getCell(r,i);
      cell.fill=r===0?c.blueBg:r%2===0?c.white:c.paper;
      cell.text.style={typeface:font,fontSize:(r===0?'15pt':'16pt'),color:r===0?c.blue:c.ink,
        bold:r===0,alignment:i===0?'left':'center',verticalAlignment:'middle',wrap:'none'};
    });
  });
  return t;
}

const src={
  tree:'论文 Growable World-Task Decision Tree，公式 Tree weights 与 Attribution',
  gate:'论文 GATES: Trajectory-Grounded Scoring，算法 GATES scoring',
  loop:'论文 Self-Growing RSI Loop，算法 Reference self-growing RSI round',
  data:'论文 Trajectory Data Lake 与 Admission and isolation',
  ledger:'论文附录 Policy-gated growth in ledger reconciliation。证据 evidence/analysis/ledger-growth-v3-{guard,confirm}-result.json',
  banking:'论文附录 Matched Growth on Banking77。证据 evidence/analysis/banking77-growth-{plan,confirmation}.json',
  apb:'论文 Results 与附录 Isolating the GATES veto。证据 evidence/analysis/gates-veto-ablation-v1.json',
  qa:'论文附录 Matched 35B policy updates on open-response QA。证据 evidence/analysis/open-qa-factorial-v1.json',
  replay:'论文附录 Tree-guided selection under matched updates。证据 evidence/analysis/matched-tree-replay-v1.json',
  teaching:'讲解构造，数值可用 examples.py 复算',
};
{
 const s=deck.slides.add();s.background.fill=c.dark;
 shape(s,'Accent',64,82,78,6,'#70AEFD');
 type(s,'Section','WTT-RSI  论文深度讲解',64,109,710,45,19,c.light,true);
 type(s,'Title','如何衡量智能体\n的递归自改进',64,194,740,200,55,c.white,true);
 type(s,'Subtitle','世界任务决策树、GATES 评分与 RSI 评估体系',68,443,770,60,21,c.light);
 const treeColor='#5177AB';
 [[1000,199,1000,263],[866,263,1134,263],[866,263,866,330],[1000,263,1000,330],[1134,263,1134,330],
  [866,330,866,421],[1000,330,1000,421],[1134,330,1134,421],[820,421,912,421],[954,421,1046,421],
  [1088,421,1180,421],[820,421,820,487],[912,421,912,487],[954,421,954,487],[1046,421,1046,487],[1088,421,1088,487],[1180,421,1180,487]]
  .forEach(a=>stem(s,...a,treeColor));
 [[1000,195,24],[866,330,15],[1000,330,15],[1134,330,15],...[820,912,954,1046,1088,1180].map(x=>[x,487,12])]
  .forEach(([x,y,r],i)=>shape(s,'Tree node',x-r,y-r,r*2,r*2,i%2?'#8CC1FE':'#59D4C0','none','ellipse'));
 note(s,['开场用一个问题：助手输出正确后，怎样知道它真的按要求用了工具？再追问一次更新后如何保持同一把尺子。'],[src.tree,src.gate,src.loop]);
}
{
 const s=page('讲解路线','先跑案例，再看实验','从库存助手的一次调用开始，理解一次更新如何被验证。');
 seq(s,[['测什么',['任务树界定核查项','库存例子带入 S/J/C'],'blue'],['怎么算',['付款例子逐步验算','再看探针和片段信用'],'gold'],['何时更新',['库存走完一轮课程','对照账务与 Banking77'],'teal']],243,133);
 heading(s,'怎样阅读结果页',64,420,1152,c.blue);
 text(s,'先看基线、样本和分母，再看效应和区间。论文图 5 的三个面板分开解读。',64,480,1152,54,19,c.muted);
 note(s,['30–35 分钟讲解可把三张进阶算例放在听众提问时。一页只回答一个问题。重点讲两个决定：付款是否复核和候选树是否采用。'],['原版与优化版讲解；论文图 1–5']);
}

{
 const s=page('研究问题','同一答案可能来自不同过程','库存助手提交分配结果后，复核者还要核对库存、优先级和调用记录。');
 pair(s,['业务执行',['查到可用库存后分配给订单','一条轨迹保留输入、调用、返回与结果','正确结果也可能缺少关键工具证据']],
 ['版本更新',['给弱项补案例，再训练或改路由','新版本可能改善一个任务族','要用同一验证器复测原有任务族']]);
 strip(s,'研究问题：怎样定位弱项，并验证一次更新确实改善了目标能力？');
 note(s,['请听众举一个仅看最终回复会遗漏的业务错误。接下来先看测量链，再解释候选更新怎样接受独立检验。'],[src.data,src.loop]);
}
{
 const s=page('总览','一条轨迹如何进入下一轮','论文图 1 中文版  自适应训练与独立评估','来源：投稿论文图 1');
 originalFigure(s,'fig1_overview','图 1 工具型智能体的自适应训练与评估',64,205,1152,231);
 heading(s,'先读上方课程流程',64,460,551,c.blue);
 heading(s,'再读下方评估',665,460,551,c.teal);
 text(s,'轨迹落树、评分，再用评估缺口提出训练候选。',64,511,551,52,15,c.ink);
 text(s,'比较目标增益和旧能力，冻结决定后做留出验证。',665,511,551,52,15,c.ink);
 note(s,['上排保留原图五级。下排解释校准和留出。虚线表示下一轮沿用经批准的树和策略。'],[src.tree,src.gate,src.loop,'投稿 PDF 图 1，fig1_overview.pdf']);
}
{
 const s=page('核心技术一','世界任务决策树怎样组织核查事项','论文图 2 中文版  任务路径、树编辑类型与任务组合','来源：投稿论文图 2');
 originalFigure(s,'fig2_tree','图 2 任务路径、五种树编辑与 S/J/C 组合',155,190,970,443);
 note(s,['从左看路径质量：将从根到叶的边权连乘。中栏五种编辑各有一个小型前后对照。右栏实心叶表示本次触达，虚线圈标出最近公共祖先。'],[src.tree,'投稿 PDF 图 2，fig2_tree.pdf']);
}
{
 const s=page('核心技术一','种子树怎样从三个业务域建起来','树的叶存可检验的准则 crit，并绑定工具、能力或业务实体 μ。','来源：论文世界任务树与参考实现 wttrsi/seed.py');
 seq(s,[['3 个根',['生产数据、评测、运维','分别有 4、4、3 类任务'],'blue'],['11 类任务',['每个任务建 2 条分支','共 22 条分支'],'teal'],['44 个步骤',['每分支 2 个相连步骤','每步挂 1 个叶'],'gold'],['44 片叶',['连同上层共 124 节点','最长路径 6 层'],'blue']],230,140);
 lines(s,['W：从根到叶逐边相乘。生产数据和评测域的叶 W = 1/16，运维域 W = 1/12。','M：把节点下的叶质量相加。π：只在当前实际触达的叶之间重新归一。'],64,417,1152,{pt:18,dy:55});
 strip(s,'第 12 轮的 18 层、308 叶来自统一插步推演，和后面的实际回放分开看。');
 note(s,['根不计入路径乘积。以运维域为例，任务权重 1/3，分支 1/2，两个叶分别取分支的 1/2。节点数为 3+11+22+44+44。冻结树和评分树可能不同，必须记录版本。'],[src.tree,'论文附录 Reference Seed Tree and Scorer Profiles；参考实现 wttrsi/seed.py']);
}
{
 const s=page('案例一  库存分配','一批订单怎样查库存、分配并验收','教学数字，执行规则取自论文开放式库存任务。共享发货额度为 8 件。','来源：论文开放式库存任务与 experiments/toolinv_env.py');
 table(s,['订单行','优先级','申请量','可用库存','本次分配'],[
 ['I1  冷链商品','1','6','5','5'],['I2  普通商品','2','7','7','3'],['I3  仅供目录展示','无','无','不查询','不进入结果']], [315,160,180,225,272],{y:215,row:62});
 text(s,'先用 check_stock 查询 I1、I2，只读 stock 字段。每次分配后扣减剩余额度。',65,485,1150,45,17,c.ink);
 strip(s,'验证器检查查询对象、SKU、数量与优先级。第一条发 5 件，第二条只能发 3 件。');
 note(s,['共享预算模型中，按优先级升序处理，平级按数字 ID。I1 取 min(6,5,8)=5，I2 取 min(7,7,3)=3。保留在途、预留、仅目录行作为干扰条件的概念。每项部分分 g=0.5×SKU 正确+0.5×数量正确，精确通过要求两个都对。'],[src.teaching,'参考实现 experiments/toolinv_env.py，oracle_allocation 与分项验证']);
}
{
 const s=page('案例一  库存对账','只给本次触达的叶分配份额','教学演算。助手查库存两次、查工单一次，形成两个有效叶。');
 seq(s,[['查账面库存',['第一次查询，同一证据链'],'teal'],['重试库存查询',['合并到 A 的证据列表'],'blue'],['查差异工单',['事件关联同一商品，命中 C'],'gold']],215,103);
 table(s,['实际触达','叶质量 W','归一份额 π','叶分数 s','缺口 π(1−s)'],[['A 账面数量','0.30','3/7','0.60','6/35'],['C 差异工单','0.40','4/7','0.90','2/35']], [296,214,214,214,214],{y:354,row:55});
 strip(s,'两叶最近公共祖先是根，归为 C 类。轨迹总分 27/35，缺口 8/35。');
 note(s,['W 是整棵树的路径质量。π 的分母只含本条轨迹的 A 和 C，合计 0.70。重复调用多保留一条证据引用，A 的质量不重复入账。若 A 关联两实体，它的 6/35 可平分为 3/35 和 3/35。'],[src.tree,src.teaching]);
}
{
 const s=page('核心技术一','同为两项核查，组合难度为何不同','S/J/C 由叶数和最近公共祖先共同决定。');
 table(s,['类型','实际触达','最近公共祖先','业务含义'],[
 ['S 单任务','A','单叶，无需比较','查一项账面库存'],['J 树内联合','A + B','库存核对','在一个任务内比对账面与实盘'],['C 跨分支','A + C','根','跨库存和差异工单对齐商品']], [240,200,287,425],{y:236,row:70});
 strip(s,'同为两个叶，A+B 属于 J，A+C 属于 C。');
 note(s,['让听众先猜 A+C 的类型，再沿两条路径向上找共同节点。定义只在同一根下使用。'],[src.tree,src.teaching]);
}
{
 const s=page('核心技术一','树编辑先过结构检查','树可细化已有准则，也可为新对象增加可评价的任务。');
 table(s,['算子','候选变更','例子'],[
 ['拆分叶','让旧叶的质量分到子叶','扫码实盘与人工实盘'],['插入步骤','保留原步骤并补一个可核验子目标','增设批次复核'],['补叶或嫁接','在步骤下补叶，或在根下接入任务子树','新增未覆盖对象或跨任务实体'],['裁剪','将长期未触达的低质量子树折叠','将废弃分支缩成一个叶']], [230,392,530],{y:204,row:60});
 strip(s,'I1–I5 检查深度、叶数、权重归一、质量预算和提交原子性。');
 note(s,['补叶 sprout 和嫁接 graft 是两种算子，表中合并说明。拆分保留原局部质量，仍需独立检查新增叶质量预算。若 B 质量为 0.30，按 25% 与 75% 拆成 0.075 与 0.225。结构可提交和策略获益是两道不同检查。'],[src.tree,src.loop,src.teaching]);
}
{
 const s=page('核心技术二','GATES 怎样把轨迹证据变成三个输出','论文图 3 中文版  证据分与预算约束下的对抗分','来源：投稿论文图 3');
 originalFigure(s,'fig3_gates','图 3 GATES 评分、片段信用、关键节点否决和实体归因',163,186,954,440);
 note(s,['先读上层两种叶分，再读中间的混合和加权。底层片段信用与实体缺口用门控前的全轨迹分。门控对触达且不达标的关键子树生效。'],[src.gate,src.tree,'投稿 PDF 图 3，fig3_gates.pdf']);
}
{
 const s=page('案例二  付款审核','金额正确时，账户仍需要独立核验','教学演算。助手检查发票和付款指令，再查验收款账户。');
 pair(s,['P1  核对金额和币种',['取发票与付款指令','核对两个字段并保存工具证据','叶 A 的份额是 0.60']],
 ['P2  核验收款账户',['取供应商档案与签约账户','核对付款指令与账户的关联','叶 B 的份额是 0.40，属于关键项']]);
 strip(s,'本例用评分决定进入样本池还是人工复核，实际付款由审批系统管理。');
 note(s,['同一份轨迹允许基于不同量规视图重复判断。示例只用两个一致的评分。APB 大实验用六个量规视图，不能把两套参数混报。'],[src.gate,src.teaching]);
}
{
 const s=page('案例二  付款审核','预算允许多大程度的证据变化','教学演算。变更只在评分测试副本中发生，原付款记录保留。');
 table(s,['扰动状态','成本','A 金额评分','B 账户评分'],[
 ['原记录','0','0.80','0.60'],['遮蔽账户关联证据','0.40','0.80','0.20'],['预算 0.20 下各取一半','0.20','0.80','0.40']], [390,220,270,272],{y:221,row:66});
 strip(s,'B 的预算内最低期望为 0.40。按 λ=0.50 混合后，B 得 0.50。');
 note(s,['只有 B 受扰，因此成本等于 B 的份额 0.40。单个遮蔽状态超预算，但可用 50% 的遮蔽和 50% 空扰动。混合概率是模型中的压力测试权重，不是历史缺失概率。'],[src.gate,src.teaching]);
}
{
 const s=page('案例二  付款审核','总分达标，账户门仍会否决','教学演算。账户核验的底线单独设为 0.55。');
 pair(s,['门控前分数 S',['金额项贡献 0.60 × 0.80 = 0.48','账户项贡献 0.40 × 0.50 = 0.20','总分 0.68，高于总分门槛 0.60']],
 ['关键账户门与 Sᴳ',['账户子树分 0.50，低于 0.55','账户项贡献归零，原份额保留','Sᴳ = 0.48，G = 0，进入复核']]);
 strip(s,'否决定位于账户子树，金额项已有的 0.48 贡献仍可查。',569,'red');
 note(s,['比较 0.50 与 0.55 时用严格小于。恰好等于阈值通过该子树判断。通过门控并不自动满足 RSI 样本准入的另外两项。'],[src.gate,src.teaching]);
}
{
 const s=page('案例二  付款审核','片段信用解释门控前的 0.68','教学演算。把两个片段加入证据集合的顺序都算一遍。');
 table(s,['加入顺序','P1 金额的边际贡献','P2 账户的边际贡献','合计'],[
 ['先金额，后账户','0.80','−0.12','0.68'],['先账户，后金额','0.18','0.50','0.68'],['平均，即 Shapley 信用','0.49','0.19','0.68']], [342,292,292,226],{y:228,row:67});
 strip(s,'信用解释分数如何形成。复核时另查否决节点和对应的工具证据。');
 note(s,['联盟值使用该联盟覆盖叶的归一化得分。单独使用 P1 为 0.8，单独使用 P2 为 0.5。加上低于当前平均的片段可能产生负边际。片段信用和 S 守恒。'],[src.gate,src.teaching]);
}
{
 const s=page('GATES 进阶  库存算例','六次量规判断怎样合成证据分','原版算例。以同一检查项为例，判分角度不同会产生分歧。');
 table(s,['视图','1','2','3','4','5','6'],[['共享额度检查','1.0','0.6','0.4','0.8','0.2','0.6']], [312,140,140,140,140,140,140],{y:217,row:60});
 pairBelow();
 function pairBelow(){
   heading(s,'先求均值与分歧',64,365,542,c.blue);
   heading(s,'再扣掉分歧罚项',658,365,558,c.teal);
   lines(s,['均值 0.600，样本标准差 0.283'],64,420,535,{pt:19});
   lines(s,['β = 0.50 时，sᴱ ≈ 0.459'],658,420,544,{pt:19});
 }
 strip(s,'均值相同的两组意见，较分散的一组会得到更保守的证据分。');
 note(s,['样本标准差分母是 K−1。准确结果为 sqrt(0.08)，证据分 0.4585786。教学判分不取自 APB。下一页为另一组探针数据，独立展示预算求解。'],[src.gate,src.teaching,'原 29 页深度讲解，第 12 页']);
}
{
 const s=page('GATES 进阶  独立探针算例','两种算法复算同一个预算最坏分','本页的探针分与付款案例分别计算。空扰动计价为 0。');
 table(s,['状态','空扰动','改述','干扰','截断'],[['成本','0.00','0.25','0.50','0.75'],['扰动后叶分','0.90','0.62','0.35','0.20']], [300,213,213,213,213],{y:207,row:51});
 heading(s,'直接构造预算内组合',64,374,542,c.blue);
 heading(s,'用成本罚项核对下界',658,374,558,c.teal);
 lines(s,['B = 0.60，干扰占 60%，截断占 40%','混合成本 0.60，最低叶分 0.29'],64,423,542,{pt:16.5,dy:39});
 lines(s,['取 γ = 0.60，各点分数加 γ×成本','最小值 0.65，扣去 γ×B 后等于 0.29'],658,423,558,{pt:16.5,dy:39});
 strip(s,'两个答案一致。预算是对混合后的期望成本设限。');
 note(s,['空扰动为明示补齐的教学取值 0.90。四个罚后分依次为 0.90、0.77、0.65、0.65。任何可行分布的原分期望不低于 0.29，而前述混合达到它。B=0.50 时干扰点取得 0.35。原演算中用于后续混合的 0.19 来自另一组示意。'],[src.gate,src.teaching,'原 29 页深度讲解，第 14 页；补入空扰动']);
}
{
 const s=page('GATES 进阶  三片段算例','片段的边际贡献可以为负','三个片段各覆盖一叶，路径份额为 0.50、0.30、0.20。');
 table(s,['片段集合','∅','1','2','3','1+2','1+3','2+3','全体'],[
 ['按集合内权重重新归一','0','0.900','0.300','0.200','0.675','0.700','0.260','0.580']], [280,109,109,109,109,109,109,109,109],{y:216,row:62});
 const data=[['片段 1','0.5525',c.blue],['片段 2','0.0325',c.teal],['片段 3','−0.0050',c.red]];
 data.forEach(([label,value,color],i)=>{
   const x=64+i*393;
   rule(s,x,373,365,color);
   text(s,label,x,383,365,43,16,color,true);
   text(s,value,x,431,365,63,34,color,true);
 });
 strip(s,'对六种加入次序取平均，三个片段的信用之和为 0.5800，等于门控前总分。');
 note(s,['叶分分别为 0.9、0.3、0.2。联盟值按联盟覆盖叶重新归一。以第 3 段为例，单独加入为空时有正贡献，加入已有高分组合时可能拉低均值。原稿四舍五入三项在不同位次，改为四位小数后可逐项精确核对。'],[src.gate,src.teaching,'原 29 页深度讲解，第 17 页']);
}
{
 const s=page('核心技术三','RSI 怎样跑完一轮课程更新','论文图 4 中文版  发现缺口、合成候选、验证准入、整合更新','来源：投稿论文图 4 与参考 RSI 算法');
 originalFigure(s,'fig4_loop','图 4 RSI 课程循环和封存留出集',64,188,543,437);
 heading(s,'沿图从上往下读',663,226,553,c.teal);
 lines(s,['先从适应验证定位缺口，再合成候选。','通过门控、分位与新颖性后按类型分流。','结构检查通过后提交编辑，更新下一轮状态。','底部封存留出集用于独立验证结果。'],663,284,553,{pt:16.5,dy:56});
 note(s,['图 4 是课程参考算法。候选策略是否采用还有独立校准，详见后续账务和 Banking77 案例。'],[src.loop,src.data,'投稿 PDF 图 4，fig4_loop.pdf']);
}
{
 const s=page('核心技术三','五类生成器怎样针对弱项出题','先查缺口和对应证据，再决定需要补单项、补组合，还是改树。','来源：论文 Discovery and synthesis');
 table(s,['生成器','构造方式','库存例子'],[
 ['ΣS 单任务','选择一个弱叶','校验一个订单行的分配'],['ΣJ 联合','同枝叶组成联合题','同时查同类库存和实盘'],['ΣC 跨分支','组合各自已过门的叶','对齐库存记录与差异工单'],['ΣA 扰动变体','将已准入轨迹的高难探针转成任务','插入仅供目录的干扰行'],['ΣG 生长提议','将缺口映射为对应的树编辑','把共享额度充足与耗尽拆开']], [256,446,450],{y:198,row:54});
 strip(s,'ΣG 产出编辑提议。其他四类产出进入评分与准入的任务候选。');
 note(s,['前沿采样用 δ×4s(1−s)，并限制在预设得分区间。实体缺口把它落到真实 SKU 或工具。原始实体缺口 ΣA(e)=1−S 与平均门控后叶分形成的课程缺口是两个口径。'],[src.tree,src.loop]);
}
{
 const s=page('核心技术三','课程准入的三项检查','准入判断作用于候选样本。策略校准作用于整个候选版本。');
 seq(s,[['关键门控',['G = 1：必核项达标'],'teal'],['轮次分位',['Sᴳ 达到本轮候选门槛'],'gold'],['谱系新颖性',['防止同源样本反复入池'],'blue']],250,125);
 pairBottom();
 function pairBottom(){
   heading(s,'训练池',64,422,535,c.blue);
   heading(s,'适应验证池',654,422,562,c.teal);
   lines(s,['通过准入的 S 单任务'],64,474,535,{pt:17});
   lines(s,['通过准入的 J 联合任务和 C 跨分支任务'],654,474,562,{pt:17});
 }
 strip(s,'固定留出集通过独立访问路径读取，避免本轮课程或阈值使用留出结果。');
 note(s,['分位从当前评分池计算。新颖性采用任务谱系与重复键。课程中的五类提案用于单叶、联合、跨分支、探针变体与树生长，落盘仍遵循用途和权限。'],[src.loop,src.data]);
}
{
 const s=page('案例一  库存对账','一次库存弱项如何变成下一轮候选','教学流程沿用库存 A/B/C。训练和评估样本按任务谱系冻结。');
 seq(s,[['定位缺口',['A/C 已复核','另测 B 的实盘表现'],'blue'],['提出任务',['实盘单题 S','同环节联合题 J'],'teal'],['匹配预算',['同起点、同样本数','同工具和验证器'],'gold'],['检查新旧策略',['目标：实盘批次','保护：账面和工单'],'teal']],234,130);
 pairBottom();
 function pairBottom(){
   text(s,'候选方案',64,415,185,53,16,c.blue,true);
   text(s,'把实盘叶拆成扫码与人工录入两个准则，保留旧路径可追查。',252,415,950,53,18,c.ink);
   text(s,'确认办法',64,475,185,53,16,c.teal,true);
   text(s,'用未参与选题的新对账任务复测目标组和原有任务组。',252,475,950,53,18,c.ink);
 }
 strip(s,'实际库存选样证据见后文的等更新预算回放。');
 note(s,['A/C 一条轨迹未触发 B，无法据此断言 B 表现差，所以先补独立的实盘测量。这里演示流程，不宣称该 B 拆分已在库存实验验证。'],[src.loop,src.teaching,src.replay]);
}
{
 const s=page('案例一  库存完整一轮','从 36 个候选走到受控版本更新','教学场景。以下数字用于说明队列、分流与版本提交。');
 seq(s,[['定位弱项',['共享额度误用','按适应验证缺口抽样'],'blue'],['生成 36 条',['S 20，J 8，C 6','另有 2 个探针变体'],'teal'],['准入 12 条',['7 条 S 供训练','5 条 J/C 供适应验证'],'gold'],['提交候选',['分裂一个共享额度叶','通过结构检查后再校准'],'teal']],226,128);
 lines(s,['训练可以先监督微调，再使用论文奖励。原有树、数据快照和评分证据均可回查。','若新策略目标改善且旧能力保留，则冻结新版本。留出由独立验证器复核。'],64,398,1152,{pt:18,dy:55});
 strip(s,'若编辑获准，叶数可从 36 增到 37。未获准就保留基线并登记原因。');
 note(s,['36 候选、12 准入与 36→37 是原版教学设定，不能与历史实际十轮中的 16 候选/轮混用。课程准入同时要求关键门、分位门和新颖性，不能把 12 条归因给分位一个环节。'],[src.loop,src.teaching,'原 29 页深度讲解，第 23 页']);
}
{
 const s=page('核心技术三','独立校准如何决定采用哪一版','比较新旧策略对同一案例的正确性，保护组逐组检查。');
 table(s,['阶段','输入','动作','产出'],[
 ['候选选择','训练与适应验证','选择候选编辑和预设规则','候选及基线版本'],['独立校准','隔离的同案例配对','目标下界大于预设门槛','目标与保护组判定'],['能力保留','同一校准面板','每个保护组达到保留标准','批准或保留基线'],['留出确认','冻结后首次评估','报告目标及各保护组结果','留出报告或影子报告']], [215,280,365,292],{y:209,row:62});
 strip(s,'固定树、同信号平面路由和自适应树可用于区分选样收益的来源。');
 note(s,['能力保留可要求配对差下界至少达到指定非劣界，也可在具体研究中要求输入和结果逐对一致。未批准候选若跑留出，标注为影子比较。'],[src.loop,src.ledger,src.banking]);
}
{
 const s=page('案例三  账务调整','按退回和出库拆分调整任务','受控账务实验，冻结 35B 权重，每题均使用两条例子。','来源：论文账务对账实验与 ledger-growth-v3 归档');
 pair(s,['调整任务怎样变化',['输入：24 件、单价 6、准备项 3','退回按件数扣减，结果 126','出库按金额扣减，结果 141']],
 ['实际运行怎样校验',['按真实案例类型检索两条例子','余额核对和发票核对作为保护组','规则验证器重算标准答案']]);
 strip(s,'候选改变示例路由。固定树与候选共用模型权重、示例数和生成上限。');
 note(s,['教学算术对应受控规则：退回 (24−3)×6 = 126，出库 24×6−3 = 141。实验同时比较基于办公地点的拆分等候选。任务来自受控构造，区分于真实公司账务。'],[src.ledger]);
}
{
 const s=page('案例三  账务调整','账务独立门控批准了按类型拆分','三个种子 13、29、47。选择、门控和留出面板分别冻结。','来源：论文账务对账实验与 ledger-growth-v3 归档');
 seq(s,[['72 条选择题',['挑选拆分提案','锁定各保护组底线'],'blue'],['96 条独立门控题',['目标 64 条，保护各 16 条','目标单侧下界 +32.29 点'],'gold'],['240 条确认题',['目标 160 条，保护各 40 条','新题由同一规则验证'],'teal']],220,138);
 table(s,['保护能力','独立门控底线','门控集结果','留出集结果'],[['余额核对','80%','输入与结果逐对保留','逐对保留'],['发票核对','25%','输入与结果逐对保留','逐对保留']], [244,226,341,341],{y:384,row:49});
 strip(s,'门控集目标增益下界为正，两组均满足各自的账务保留规则。');
 note(s,['门控集调整组有 64 条。两个保护组分别 16 条。选择阶段以固定臂分数确定绝对保留底线，配对的提示示例和结果都须保留。'],[src.ledger]);
}
{
 const s=page('案例三  账务调整','留出调整题准确率提高 33.75 个百分点','160 道调整题，每个种子都比较相同案例。','来源：论文账务对账实验与 ledger-growth-v3 确认归档');
 table(s,['种子','固定树正确数','候选树正确数','差值'],[
 ['13','42/160','94/160','+32.50 点'],['29','39/160','104/160','+40.63 点'],['47','47/160','92/160','+28.13 点'],['合计','128/480','290/480','+33.75 点']], [236,290,306,320],{y:209,row:59});
 strip(s,'配对 95% 区间 +27.71 至 +40.42 点。同信号平面路由复现了选样。');
 note(s,['两组保护能力各 40 题，三个种子的配对正确性均保留。平面案例类型过滤复现全部 720 个题目与种子配对的树路由选样，因此该结果支持受控场景中的规则筛选收益。'],[src.ledger]);
}
{
 const s=page('案例四  Banking77','取款意图没有触发版本切换','公开意图分类任务，五个种子，每臂每个种子新增 308 条训练样本。','来源：论文 Banking77 三臂实验与 banking77-growth 归档');
 pair(s,['校准配置',['目标：现金取款','保护：卡片、转账、充值、其他','对固定树和平面路由都做配对']],
 ['冻结后的影子测试',['3,050 条去重留出语句','318 条取款语句，候选相对固定树为 0','相对平面路由 −0.25 点，区间跨 0']]);
 strip(s,'五个种子中，候选与固定树选中同样的 308 条，活动方案保留固定树。');
 note(s,['平面路由使用同样的优先级与候选顺序。相对平面路由的目标 95% 区间为 −0.82 至 +0.25 个百分点。四个保护组通过 2 个百分点的保留规则。'],[src.banking]);
}
{
 const s=page('实验解释','独立校准可以保留原有策略','下列研究按各自冻结的验证器、目标组和保护规则执行。','来源：论文 Results 与政策级增长验证附录');
 table(s,['实验','检查对象','冻结决定'],[
 ['受控账务','调整按退回／出库拆分，保护余额与发票','批准按类型拆分'],['Banking77','取款意图，对固定树和平面路由配对','保留固定树'],['GSM8K','按解题子型拆分，验证数值答案','保留种子树'],['ASDiv','结构编辑候选，比较目标与保留表现','保留固定结构']], [240,586,326],{y:207,row:65});
 strip(s,'留出集验证已冻结的决定。候选未获批时，可按预先规定报告影子结果。');
 note(s,['“保留”说明门控按设计工作，不代表所有任务都不适合增长。受控账务中的增益在同信号平面路由中也可复制。'],[src.ledger,src.banking,'论文附录 Policy-gated growth on GSM8K 与 Policy-level growth gate on ASDiv']);
}
{
 const s=page('实验结果','APB 把稳定性与准入取舍分开测','615 条测试轨迹。翻转指同一轨迹改述或重排后，准入结果发生变化。','来源：论文 APB Results 与否决消融');
 const x=305, max=398, scale=20;
 heading(s,'改述或重排的准入翻转率',64,203,650,c.blue);
 [['Tree-mean',14.96,c.blue],['无否决稳健均值',8.29,c.teal],['GATES',7.32,c.gold]].forEach(([name,v,color],i)=>{
  const y=274+i*72;
  text(s,name,64,y,230,38,16,c.ink);
  shape(s,'Bar for '+name,x,y+7,max*v/scale,25,color);
  text(s,v.toFixed(2)+'%',x+max*v/scale+9,y,94,38,15,color,true);
 });
 heading(s,'固定同一总分截止值',760,203,456,c.teal);
 lines(s,['误接收率 22.29% 降至 18.15%','灵敏度 52.49% 降至 47.84%','另做独立门槛校准时','校准误差 ECE 从 0.0918 降至 0.0701'],760,260,456,{pt:16.5,dy:53});
 strip(s,'报告稳定性时，同时注明验证面板、比较器和门槛口径。');
 note(s,['翻转率 GATES 对 Tree-mean 的配对变化 −7.64 点，95% 区间 −11.54 至 −3.74 点。无否决稳健均值翻转率为 8.3%（约数）。固定截止值消融共享稳健分，只切换关键子树否决。较少误接收同时伴随灵敏度变化。'],[src.apb,'论文 Results 及附录 Admission stability and capability profiles']);
}
{
 const s=page('论文结果图','从三组比较读懂论文结果图','论文图 5 中文版  排序对照、十轮回放与种子差异','来源：投稿论文图 5，受控库存与 APB 迁移实验');
 originalFigure(s,'fig5_empirical','图 5 原版式完整中文图',907,188,243,422);
 originalFigure(s,'fig5_a','图 5(a) 原面板放大',64,187,791,384);
 text(s,'左侧放大 (a)。圆点是差值，横线是配对 95% 区间。',64,564,807,55,16,c.ink);
 text(s,'图 5 全览',907,617,243,22,12,c.muted,true,'center');
 note(s,['库存、HotpotQA、τ² 的实际配对差分别为 −0.0444、−0.0113、−0.0071。库存区间低于零，其余两个跨零。右侧完整保留原三面板。'],['投稿 PDF 图 5(a)，fig5_empirical.pdf；论文 Controlled Experiment Details']);
}
{
 const s=page('论文结果图','同一训练方法内比较完整臂与固定树','论文图 5(b) 原面板放大  144 个固定库存状态，三个种子取平均','来源：投稿论文图 5(b)，受控库存十轮回放');
 originalFigure(s,'fig5_b','图 5(b) 十轮课程回放原面板',64,181,605,451);
 heading(s,'怎么看这四条曲线',719,235,497,c.blue);
 lines(s,['横轴是迭代轮次。','纵轴是固定留出上的精确成功率。','第 10 轮 LoRA 完整臂 38.89%。','同轮 LoRA 固定树臂 55.56%。'],719,291,497,{pt:17,dy:51});
 note(s,['分母是 144 项乘三种子。原图同种训练方法使用同色，实线为完整，虚线为固定树。图 5 与部署近似实验的十轮留出集合不同。'],['投稿 PDF 图 5(b)，fig5_empirical.pdf；固定证据 report.json 与 cuda/curriculum-summary.json']);
}
{
 const s=page('论文结果图','CUDA LoRA 的末轮效应因种子而异','论文图 5(c) 原面板放大  横轴为完整臂减固定树的百分点差','来源：投稿论文图 5(c)，CUDA LoRA 受控库存回放');
 originalFigure(s,'fig5_c','图 5(c) CUDA 各种子的末轮差值原面板',64,225,675,315);
 heading(s,'第 10 轮正确数',796,218,420,c.blue);
 lines(s,['种子 13：78 对 79，−0.69 点','种子 29：45 对 37，+5.56 点','种子 47：45 对 124，−54.86 点'],796,284,420,{pt:16.5,dy:54});
 strip(s,'每个种子每个臂的分母均为 144。零线表示完整臂与固定树相同。');
 note(s,['三颗圆点及其所在轴是原图。右列以准确的配对正确数重算。种子 29 为正，另外两个为负。同名方法在其他试验有不同训练和留出配置。'],['投稿 PDF 图 5(c)，fig5_empirical.pdf；cuda/curriculum-summary.json']);
}
{
 const s=page('实验结果','哪些结果支持选样，哪些支持增长','不同对照回答不同问题。优先核对训练预算、任务范围及区间。','来源：论文 Results、受控回放和开放问答配对验证');
 table(s,['实验','对照与范围','配对结果','可解释到哪一层'],[
 ['库存选样回放','固定树引导对均匀选样','+31.25 点','等更新预算的受控选样'],['受控账务调整','按类型拆分对固定树','+33.75 点','平面路由可复现选样'],['开放问答 35B','完整臂对固定树','+0.83 点','95% 区间 −2.22 至 +4.12']], [212,322,228,390],{y:227,row:70});
 strip(s,'实际应用按目标子类和旧能力逐类验证，再决定是否采用增长。');
 note(s,['受控库存的 +31.25 点是论文摘要所报告的相同更新预算选样效应，同样实验有不同分母与后续口径。开放问答配对区间条件于观察到的种子，区间跨 0。'],[src.replay,src.ledger,src.qa]);
}
{
 const s=page('复现与使用','从一条日志复跑到一次版本决策','工作入口遵循公开仓库的模块划分。例子脚本用教学数据现场验算。');
 table(s,['步骤','准备的对象','核对的输出'],[
 ['记录','任务事件、工具观察、结果及版本','可追查的轨迹快照'],['投影和评分','任务树、叶证据、扰动面板','叶份额、S、Sᴳ、G、片段信用'],['定规则并校准','训练/校准/留出清单、配对计划','目标差值和各保护组决定'],['回放','冻结决定、验证器及结果记录','历史分数和版本选择可重算']], [225,540,387],{y:205,row:62});
 strip(s,'examples.py 检查库存份额、付款否决、校准用例和冻结实验的关键数值。');
 note(s,['运行 python3 docs/rsi-talk/examples.py。脚本先用 wttrsi 实现验算，再读仓库证据。采用的证据相对仓库根目录定位，无需把私有数据湖样本提供给听众。'],['公开代码 wttrsi/tree.py、wttrsi/scorer.py、wttrsi/growth.py、wttrsi/templates.py',src.ledger,src.banking]);
}
{
 const s=page('结论','一次更新需要留下三类证据','把这三项输出放在一起，才能解释新版本改了什么。');
 const tiles=[['任务树','做了哪些核查','叶、路径、任务组合与树版本',c.blue],
 ['GATES','为什么得到这个分数','原始证据、探针、触发节点与片段信用',c.gold],
 ['RSI 评估','候选何时可以采用','目标配对增益、旧能力保留与独立留出报告',c.teal]];
 tiles.forEach(([h,q,content,color],i)=>{
  const y=220+i*120;
  rule(s,64,y+99,1152);
  text(s,h,64,y,196,85,23,color,true);
  text(s,q,264,y,280,85,22,c.ink,true);
  text(s,content,551,y,665,85,18,c.muted);
 });
 note(s,['收尾可让听众选择一个业务任务，用这三类输出说出最小的复现材料。三个技术点分别回答测什么、怎么评分、何时更新。'],[src.tree,src.gate,src.loop]);
}
{
 const s=page('技术附录','种子树与稳健评分的复核口径','参数取决于实验配置。教学案例单独给出假设。','来源：论文种子树、GATES 与 Configuration');
 pair(s,['种子树与守恒',['3 个根、11 类任务、22 个分支','6 层、124 个节点、44 个叶','分裂时各新叶质量之和等于原叶']],
 ['APB 冻结评分配置',['6 个量规视图，β = λ = B = 0.50','保守证据 = max(0, 均值 − β×标准差)','初始子树阈值 0.40，校准后按配置读取']]);
 strip(s,'固定叶份额时，单次扰动的成本给出其对加权分数变化的上界。');
 note(s,['证明依赖分数位于 [0,1] 且仅受扰叶变化。对于硬门控，保存门槛状态需要比较子树到阈值的裕量与受扰份额。没有这个条件，低成本扰动也可能触发大范围否决。'],[src.tree,src.gate,'论文 Configuration 与附录 Proofs']);
}
{
 const s=page('技术附录','缺口、重权和奖励信号分别用在哪里','参考 RSI 循环以适应验证定位弱项，并将准入结果用于后训练。','来源：论文 Discovery and synthesis 与 Integration');
 table(s,['机制','计算或做法','作用'],[
 ['缺口 δ','叶质量 W × (1 − 平均门控后叶分)','在适应验证中排序并筛选前沿叶'],
 ['同胞重权','原权重 × (1 + η×分支缺口)，同胞重新归一','保持权重和为 1'],
 ['策略奖励','门控后总分加上获准轨迹的片段奖励','独立验证器衡量实际任务结果']], [216,499,437],{y:231,row:68});
 strip(s,'目标校准比较实际策略输出。结构约束和课程评分提供候选与检查依据。');
 note(s,['重权项中的分支缺口是质量加权平均，需要同胞均有支持。片段奖励为 GκΣφᵢgᵢ。原始公式见论文 Integration。未测到的叶不参加缺口估计。'],[src.loop,src.tree,src.gate]);
}
{
 const s=page('技术附录','判分精度、调用成本和实体定位','分开报告分段设置、样本数和指标，避免横跨配置直接比较。','来源：论文附录 Compute–Fidelity Cost Sweep、Entity Attribution');
 table(s,['场景','判分次数或样本','指标','说明'],[
 ['逐叶，1 个视图','242 次','τᵦ = 0.3334','80 条 APB，B=0'],['逐叶，3 个视图','930 次','τᵦ = 0.4247','80 条 APB，B=0.50'],['实体 Top-5','45 个校准错例','P@5 0.8800 对 0.8444','两种选法覆盖相同订单行']], [286,240,300,326],{y:218,row:67});
 strip(s,'原始归因指标与实际修复结果要分别读。更高的排序分也对应更多判分调用。');
 note(s,['前两行是同一逐叶设置下的对照；2146 次、τᵦ 0.4285 的记录属于 4 组设置，如作比较要用同组 216 次基线。实体 Top-5 的配对区间跨 0，覆盖条目完全一致，不能从这里推断修复效果更高。'],['论文附录 Compute–Fidelity Cost Sweep 与 Entity Attribution and Entity-Directed Repair']);
}
{
 const s=page('技术附录','十轮回放怎样读表','受控设置报告准入、策略结果和固定测量树上的评分。','来源：论文 Ten-Round Self-Growing Loop');
 pair(s,['结构与课程',['十轮中每轮增加一个叶','准入分位由 0.671 升至 0.727','比较须沿用同一固定测量面板']],
 ['结果与边界',['完整闭环 C 类通过率 0.9236','固定结构臂 C 类通过率 0.9653','两臂自同一 SFT 检查点开始']]);
 strip(s,'准入门槛上升说明训练池变化。留出表现须通过独立结果指标核验。');
 note(s,['97% 一类口径容易将工具使用率与 C 类精确通过率混淆。这里保留论文十轮配对表的原始指标。两条结论合起来解释为什么需要独立策略校准。'],['论文附录 Ten-Round Self-Growing Loop，Table Leave-One-Module-Out']);
}
const output=resolve(process.argv[2] || 'wtt-rsi-fusion-zh.pptx');
await (await PresentationFile.exportPptx(deck)).save(output);
console.log(output+' ('+deck.slides.items.length+' slides)');
