# V2.1d 第五章标准敏感性分析汇总（1:1 复刻原第五章方案）

- **基准模型**：`V2.1d`（净资产缓冲、毛利率 V2、稀疏骨干网、全下游按权下传、同步更新、双重早停）
- **复现命令**：`python 01_核心代码/run_chapter5_sensitivity_v2.py --workers 8`
- **运行记录**：`commit=3bcaf7e`，总耗时 `6225.8s`
- **双口径目录**：`Main29_不含金融/`（29 个实体主样本）与 `All31_含金融/`（31 全行业对照），每套内均含 `论文定稿6图/`、`中文版/`、`English/`、`表格/`。

## 论文定稿6图（`论文定稿6图/`，文件名含参数标注）
复现渲染命令：`python 01_核心代码/plot_ch5_paper_6figs.py`（分别位于 `Main29_不含金融/论文定稿6图/` 与 `All31_含金融/论文定稿6图/`，`<scope>` 取 `Main29` 或 `All31`）：
1. **5.1 外部冲击 γ 扫描 2D 折线图**（固定参数：`V2.1d`，`p=0.5`，`phi=0.5`，扫描 `gamma=0.05-1.00` 共 20 档）：
   - `Fig5-1_Secondary_Conditional_Penetration_Rate__V2.1d_<scope>_gamma0.05-1.00_p0.5_phi0.5.png`（次生条件穿透率 $\bar{\lambda}$）
   - `Fig5-2_Steady_State_Convergence_Steps__V2.1d_<scope>_gamma0.05-1.00_p0.5_phi0.5.png`（稳态收敛步长 $\bar{T}_{conv}$）
   - `Fig5-3_Industry_Discrimination_Ratio__V2.1d_<scope>_gamma0.05-1.00_p0.5_phi0.5.png`（行业结构区分度 $\eta^2_{industry}$）
   - `Fig5-7_Initial_and_Final_Bankruptcy_Rate__V2.1d_<scope>_gamma0.05-1.00_p0.5_phi0.5.png`（初始与最终破产比例 $BR_0$ & $BR_T$）
   - `Fig5-8_Secondary_Bankruptcy_Rate_dBR__V2.1d_<scope>_gamma0.05-1.00_p0.5_phi0.5.png`（二次/次生破产比例 $\Delta BR = BR_T - BR_0$）
2. **5.2 传导参数 (p, φ) 联合扫描 3D 散点图**（固定参数：`V2.1d`，`gamma=0.45`，联合扫描 `p=0.3-0.7` × `phi=0.3-0.7` 共 25 组）：
   - `Fig5-4_3D_Sensitivity_Lambda__V2.1d_<scope>_gamma0.45_p0.3-0.7_phi0.3-0.7.png`（次生条件穿透率 $\bar{\lambda}$）
   - `Fig5-5_3D_Sensitivity_Tconv__V2.1d_<scope>_gamma0.45_p0.3-0.7_phi0.3-0.7.png`（稳态收敛步长 $\bar{T}_{conv}$）
   - `Fig5-6_3D_Sensitivity_Eta2__V2.1d_<scope>_gamma0.45_p0.3-0.7_phi0.3-0.7.png`（行业结构区分度 $\eta^2_{industry}$）

## 图表目录（共 13 张核心图 + 4 张汇总表）
1. **5.1 外部冲击强度 γ 的四相态演化（图 5-1 ~ 图 5-5）**
   - `图5-1_γ四相态演化总览.png`（`λ̄ / T̄conv / η² / BR0 & BRT` 2×2 总览）
   - `图5-2_次生条件穿透率.png`、`图5-3_稳态收敛步长.png`、`图5-4_行业结构区分度.png`
   - `图5-5_初始与期末破产率.png`（同时绘出初始破产率 `BR0` 与期末破产率 `BRT`）
   - 汇总表：`table_51_gamma_phases.csv`（含 `Direct_Loss_Ratio / Total_Loss_Ratio / Prop_Added_Loss_Ratio`）
2. **5.2 传导参数 p × φ 敏感性：结构不变性与趋势一致性（图 5-6 ~ 图 5-13）**
   - `图5-6_行业位序秩相关矩阵.png`、`图5-7_肯德尔和谐系数检验.png`、`图5-8_头尾行业集合不变性.png`
   - `图5-9_多情景SRI演化轨迹.png`、`图5-10_单参数扫描SRI.png`、`图5-11_SRI时序相关性.png`
   - `图5-12_拐点匹配检验.png`、`图5-13_振幅响应面.png`
   - 汇总表：`table_52_scenarios.csv`、`table_52_kendall_W.csv`、`table_52_sri_concordance.csv`
