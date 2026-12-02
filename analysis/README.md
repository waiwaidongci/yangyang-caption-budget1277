# 字幕入点提前 A/B 退修分析

回答的问题：**字幕入点提前（新规则）后，哪些语速的片段会少退修？**

按原片抽签把片单分为新/旧两组，同片片段同组；结合新规则停用、领单、退修与回执事件，
还原每张渲染单**实际生效**的规则，再按语速分箱估计新−旧退修率差，
置信区间按原片聚类；超出两组共有语速范围的箱不报差值。

## 目录约定

```
analysis/
├── ab_lead/
│   ├── events.py       # JSONL 事件日志读取与校验
│   ├── assignment.py   # 抽签分组与规则归属状态机（停用/并发/重试/回执）
│   ├── fitting.py      # 语速分箱、原片聚类 bootstrap、logistic GLM 平滑曲线
│   ├── cli.py          # analyze / synth 子命令
│   └── scripts/synth_events.py  # 确定性合成事件（仅演示与自检）
├── tests/              # 28 条 pytest，覆盖每条业务约定
├── data/               # 事件日志与报告的落地目录（git 忽略，不放任何代码）
└── run_analysis.py     # 隔离模式入口
```

数据目录与代码严格分开。读取不可信来源的事件日志时使用隔离模式，
数据文件只以路径参数传入：

```bash
python3 -I run_analysis.py analyze /path/to/events.jsonl --out /path/to/report.json
```

`-I` 下 `sys.path` 不含当前工作目录且忽略 `PYTHONPATH`，数据目录中被植入的
同名模块（如假 `json.py`）不会被导入。

## 事件日志格式（JSON Lines，每行一个事件）

| type | 必需字段 | 含义 |
|---|---|---|
| `draw` | `source_id, group(new/old)` | 原片抽签，每片至多一次，同片片段同组 |
| `order_created` | `order_id, source_id, segment_id, speech_rate` | 渲染单创建（0–22） |
| `rule_disabled` | `effective_at` | 新规则停用生效时刻（全局至多一次） |
| `order_claimed` | `order_id, claim_id, attempt` | 领取；同 `claim_id` 重发或换发均为重试 |
| `order_finished` | `order_id` | 渲染完成（终态） |
| `recut_received` | `order_id, recut_id` | 退修记录，可晚于渲染完成 |
| `receipt` | `order_id, recut_id` | 退修回执，每条退修记录都要有回执 |

所有事件带毫秒整数 `ts`（送达时间）。`rule_disabled` 另有 `effective_at`，
晚送达时仍按 `effective_at` 生效；同毫秒并列按日志行序（送达顺序）打破。

## 归属规则（与业务约定逐条对应）

1. **抽签分组**：每部原片抽一次，new/old；同片渲染单同组。缺抽签、重复抽签直接报错。
2. **停用**：停用生效后未领取的渲染单走旧规则；已领取的照单做，规则在首次领取时定格。
3. **并发**：首次领单生效点 `(ts, 行序)` 早于停用生效点 → 新规则，否则旧规则；
   停用事件晚送达也以 `effective_at` 为准（两遍扫描，先定位停用点再回放）。
4. **重试领单**：不重复派活，不改变首次领取确定的规则，只更新 attempt。
5. **晚到退修**：退修记录按渲染单实际生效规则归属，与送达时间无关。
6. **回执门槛**：已完成且全部退修记录都有回执的渲染单才进入统计；
   无退修记录视为退修 0；回执不齐或未完成的单整体剔除并在报告中列出原因。

## 统计口径

- 单元：一张就绪渲染单；退修记录 ≥1 记 `recut=1`。
- 主口径 `actual_rule`：按实际生效规则对比（停用后新抽签组的单归入旧规则）。
  另有 `lottery`（ITT）口径：始终按抽签组对比，用 `--scope lottery` 切换。
- 语速等宽分箱（默认 8 箱，`--bins` 可调）；每箱给两组样本量、原片数、退修率、
  新−旧率差。
- **置信区间按原片聚类**：对原片做 bootstrap 重抽样（同片片段整体进出），
  默认 2000 次（`--boot`），取 2.5%/97.5% 分位数；不把片段当独立样本。
- **共同语速范围**：两组语速支撑域的交集；交集之外、或某组在该箱无观测的箱，
  只做单组描述，不报率差与区间。
- 平滑对照：`logit P(退修) ~ 语速 × 新规则`，原片聚类稳健协方差，delta 法给箱中心
  率差区间；完全分离时自动跳过并在 `glm.error` 说明，分箱结果不受影响。

## 使用

```bash
pip install -r requirements.txt
python3 run_analysis.py synth data/demo_events.jsonl     # 合成演示日志
python3 run_analysis.py analyze data/demo_events.jsonl \
    --out data/demo_report.json --bins 8 --boot 2000
python3 -m pytest -q                                     # 28 条测试
```

合成数据是带已知信号的假数据（新规则在高语速段降低退修），只用于验证管线，
不代表真实结论。接入真实日志后直接对真实文件运行 `analyze` 即可。
