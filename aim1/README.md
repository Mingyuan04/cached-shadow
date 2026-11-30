# aim1：Aim 1 的分析代码（v2，注册后版本）

配合《Aim 1 注册后操作手册：从冻结清单到结论》使用。把整个 `aim1/` 文件夹放到 cached-shadow 仓库根目录下，所有命令都在仓库根目录运行。依赖与仓库相同（numpy、pandas、scipy），测试另需 pytest。

v2 只补上注册文本里写了、但 v1（标签 aim1-prereg-v1）还没有实现的部分，没有改动任何判定规则。改动清单与注册条目的对应见 `CHANGES_v2.md`。v2 必须在第一次读选择数据（fkr-convert）之前提交到仓库并打标签。

## 文件

| 文件 | 作用 |
|---|---|
| `run_aim1.py` | 子命令：fkr-structure、fkr-convert、combine、prep、h1、fit、h3、robust、conclude、ppc、explore |
| `registered_rules.json` | 从注册文本抄来的常数：起点数、积分节点、收敛检查、升级办法、H3 下限 N_min、问题局比例等。只能改成与注册一致的值 |
| `fkr_package.py` | 读 FKR (2024) 复现包的 one_step_ahead_data.csv，分两步：先只读设计列（结构检查、纳入清单草稿），清单冻结后再读选择；可选读 DBF (2019) 包的设计列，截取 phase 1、识别 DF2011 |
| `aim1_tools.py` | 各步用到的函数，包括注册的缺失数据规则、H1 稳健性、收敛检查与升级、方向规则和结论 |
| `h3_recovery.py` | 七个模型、带被试随机截距的似然、H3 统计量，以及判定规则的模拟 |
| `make_mock_rounds.py` | 生成逐轮格式的模拟数据（仓库标准列 + paper） |
| `configs.example.json` | 合并 FKR 包以外的数据时用的配置示例 |
| `tests/test_aim1.py` | 收益与局长序列、与仓库模型代码一致、积分退化、整条流程能找回生成模型 |
| `tests/test_fkr_example.py` | FKR (2024) 第 IV.B 节的数例：表 4 参数得 43.3%、65.5%、30.7%（原文 43.3%、65.6%、30.6%，差别来自参数舍入） |
| `tests/test_fkr_package.py` | 两步读取：结构检查不读选择列；DF2011、δ 中途改变、DBF 两个版本重复、phase 1 截取；转换前后逐格一致；标准化收益提示 |
| `tests/test_registered_rules.py` | v2 新增：缺失数据规则 1–3、H1 三项稳健性、收敛检查（literal 与 clarified）、未收敛模型的比较记为不确定、方向规则与结论、冻结清单的 cluster 列与 session 编号检查 |
| `CHANGES_v2.md` | v2 的每处改动对应注册里的哪一条，以及注册文本没写死、在读数据前定下的实现细节（英文，可上传 OSF） |
| `templates/` | data_access.md 模板、冻结清单注册的 Summary 模板、deviations.csv 表头、payoffs.csv 表头 |

全部 25 项测试应通过：`python -m pytest -q aim1/tests`（约 20 秒）。

## 先在模拟数据上试跑（约 2 分钟）

```bash
python aim1/make_mock_rounds.py out_mock/rounds.csv --gen prediction_cache
python aim1/run_aim1.py prep     --rounds out_mock/rounds.csv --out out_mock
python aim1/run_aim1.py h1       --out out_mock
python aim1/run_aim1.py fit      --out out_mock --starts 3 --nodes 15
python aim1/run_aim1.py h3       --out out_mock
python aim1/run_aim1.py robust   --out out_mock --nodes-check --by-paper --cv --max-folds 3 --pooled
python aim1/run_aim1.py conclude --out out_mock
```

试跑时 `--starts 3 --nodes 15` 只为省时间；若收敛检查不过，程序会按注册的办法升级到 50 个起点、60 个节点，试跑会慢一些。正式分析不加这两个参数，用 `registered_rules.json` 里的注册值。

## 正式数据（顺序不能变）

```bash
# 阶段 1：只读设计列，不读 c、opp_c
python aim1/run_aim1.py fkr-structure --fkr data/raw/one_step_ahead_data.csv \
       --dbf2019 data/raw/dat_strat_oac.dta --out out
# 按原文核对 out/inclusion_draft.csv，另存为 out/inclusion_frozen.csv，
# 在 OSF 另做一份注册冻结它（手册第 5 步），之后才进入阶段 2
python aim1/run_aim1.py fkr-convert --fkr data/raw/one_step_ahead_data.csv \
       --frozen out/inclusion_frozen.csv --out out [--payoffs data/payoffs.csv]
python aim1/run_aim1.py prep     --rounds out/rounds.csv --out out --exclude-papers DF2011
python aim1/run_aim1.py h1       --out out
python aim1/run_aim1.py fit      --out out
python aim1/run_aim1.py h3       --out out
python aim1/run_aim1.py robust   --out out --nodes-check --by-paper --cv --pooled
python aim1/run_aim1.py conclude --out out
```

冻结清单可选一列 `cluster`：某篇论文的局长是逐对抽取、无法识别局长序列时，在该论文各 session 填 `session`（注册的 Missing data 规则 3）。`--payoffs` 只在包里的收益是标准化的（r = 1、p = 0）时需要：每个 paper_treat 一行，写原文的 R、T、S、P。
