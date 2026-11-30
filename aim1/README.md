# aim1：Aim 1 的分析代码

配合《Aim 1 操作手册：从预注册到建模分析》使用。把整个 `aim1/` 文件夹放到 cached-shadow 仓库根目录下，所有命令都在仓库根目录运行。依赖与仓库相同（numpy、pandas、scipy），测试另需 pytest。

## 文件

| 文件 | 作用 |
|---|---|
| `run_aim1.py` | 按手册第 10–19 步分成子命令：fkr-structure、fkr-convert、combine、prep、h1、fit、h3、robust、ppc、explore |
| `fkr_package.py` | 读 FKR (2024) 复现包的 one_step_ahead_data.csv，分两步：先只读设计列（结构检查、纳入清单草稿），清单冻结后再读选择；可选读 DBF (2019) 包的设计列，截取 phase 1、识别 DF2011 |
| `aim1_tools.py` | 各步用到的函数 |
| `h3_recovery.py` | 七个模型、带被试随机截距的似然、H3 统计量，以及判定规则的模拟。与 simulations_v2 中的版本相同，另加 `--exclude-papers` 和 `--params-json` |
| `make_mock_rounds.py` | 生成逐轮格式的模拟数据（仓库标准列 + paper） |
| `configs.example.json` | 第 11 步合并各篇论文时用的配置示例 |
| `tests/test_aim1.py` | 收益与局长序列的计算、与仓库模型代码一致、积分在 σ = 0 时退化为普通似然、整条流程能找回生成模型（约 20 秒） |
| `tests/test_fkr_example.py` | FKR (2024) 第 IV.B 节的数例（g = l = 2、δ = 0.8）走一遍分析代码：表 4 参数得 43.3%、65.5%、30.7%（原文 43.3%、65.6%、30.6%，差别来自参数舍入）；α = −0.2691、λ = 0.1825 时三个数全部吻合 |
| `tests/test_fkr_package.py` | 按 FKR 变量表做的模拟文件：结构检查在选择列无法读取时照样运行；DF2011、δ 中途改变、DBF 两个版本重复、phase 1 截取都被标出；转换后与原数据逐格一致；标准化收益会提示 |

## 先在模拟数据上试跑（约 4 分钟）

```bash
python -m pytest -q aim1/tests
python aim1/make_mock_rounds.py out_mock/rounds.csv --gen prediction_cache
python aim1/run_aim1.py prep   --rounds out_mock/rounds.csv --out out_mock
python aim1/run_aim1.py h1     --out out_mock
python aim1/run_aim1.py fit    --out out_mock --starts 3 --nodes 15
python aim1/run_aim1.py h3     --out out_mock
python aim1/run_aim1.py robust --out out_mock --pooled --by-paper --cv --max-folds 3
python aim1/run_aim1.py ppc    --out out_mock --sims 20
```

换 `--gen value_plus` 再跑一次，H3 应该不判为支持。正式分析用默认值：`fit` 10 个起点、40 个积分节点；`robust --cv` 不限折数；`ppc --sims 100`。

## 正式数据（OSF 注册生效之后）

FKR 复现包是主数据，分两步读，选择要等纳入清单冻结之后才读：

```bash
# 阶段 1：只读设计列（论文、处理、session、被试、局号、轮次、δ、收益），不读 c、opp_c
python aim1/run_aim1.py fkr-structure --fkr data/raw/one_step_ahead_data.csv \
       --dbf2019 data/raw/dat_strat_oac.dta --out out
# 按原文核对 out/inclusion_draft.csv（看 check_before_freezing 一列），
# 另存为 out/inclusion_frozen.csv，连同 structure_manifest.json 上传 OSF
# 阶段 2：读选择，只保留冻结清单中的 session 和局
python aim1/run_aim1.py fkr-convert --fkr data/raw/one_step_ahead_data.csv \
       --frozen out/inclusion_frozen.csv --out out [--payoffs data/payoffs.csv]
python aim1/run_aim1.py prep --rounds out/rounds.csv --out out --exclude-papers DF2011
```

`--payoffs` 只在包里的收益是标准化的（r = 1、p = 0）时需要：每个 paper_treat 一行，写原文的 R、T、S、P。FKR 包以外的数据仍用 `combine` 和 `configs.json`（见 configs.example.json）。之后的命令同上，把 `out_mock` 换成 `out`。每一步的输出文件都写在 `--out` 指定的文件夹里，名字见手册。

试跑两步读取（不需要真实数据）：

```bash
python -m pytest -q aim1/tests/test_fkr_package.py
```
