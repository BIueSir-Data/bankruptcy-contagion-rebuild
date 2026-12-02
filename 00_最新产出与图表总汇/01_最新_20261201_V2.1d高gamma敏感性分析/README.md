# V2.1d 高 γ (0.45) 与多参数敏感性分析

- **基准模型**：`V2.1d`（净资产缓冲、毛利率 V2、稀疏骨干网、全下游按权下传、同步更新、双重早停）
- **复现命令**：`python src/run_sensitivity_v2.py --workers 8`
- **配置文件**：`v2_1d_sensitivity_g045.yaml`（共 `27` 组参数设定，总耗时 `2923.0s`）
- **两套独立产出目录**：
  - `Main29_不含金融/`：严格剔除银行与非银金融后的 29 个实体主样本行业结果与图表
  - `All31_含金融/`：包含银行与非银金融在内的 31 个全行业对照结果与图表
- **每套目录包含 4 组扫描 CSV 与 4 张学术图**：
  1. `sens_gamma_sweep.csv` & `1_Gamma_Sweep.png`：`γ ∈ [0.15, 0.25, 0.35, 0.45, 0.55]`（附 `γ=0.45` 逐行业汇总 `industry_summary_v21d_g045.csv`）
  2. `sens_p_phi_grid_g045.csv` & `2_P_Phi_Heatmap_g045.png`：`γ = 0.45` 下 `p0 × φ`（3×3 网格）
  3. `sens_vis_grid_g045.csv` & `3_Vis_Heatmap_g045.png`：`γ = 0.45` 下可视度 `α × γ_v`（3×3 网格）
  4. `sens_delta_sweep_g045.csv` & `4_Delta_Stress_g045.png`：`γ = 0.45` 下外生缓冲扣减 `δ ∈ [0.0, 0.25, 0.50, 0.75]`
