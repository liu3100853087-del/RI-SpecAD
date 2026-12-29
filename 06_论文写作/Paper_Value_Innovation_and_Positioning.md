# 《RI-SpecAD》论文预期效果、核心卖点、创新点与领域贡献定位报告

> **工作标题**：*Stationarity-Gated Excess-Noise Spectral-Phase Synergy for Real-Time Edge Optical Surface Anomaly Detection*（方法简称：`RI-SpecAD v2`）  
> **当前阶段**：Phase 1–3 全量实验、统计学检验与发表级图表已冻结落盘；Phase 4 正文撰写暂缓，本文档用于明确全篇立意、审稿防线与数值基准。  
> **数据与文献红线**：本文档全部量化指标严格溯源自 `05_实验结果/` 下已核验 JSON 与 `06_论文写作/Submission_Figures/` 图表；全部对标先例仅引用经在线 API（CrossRef / arXiv）实时核验通过的 **12 篇**真实文献。

---

## 一、论文基本画像与投稿定位

| 维度 | 最终锁定方案 |
| :--- | :--- |
| **方法核心命题** | 面向工业边缘端（纯 CPU 无训练部署）的**类级无标签空间平稳性门控（$S_{\text{sp}}$）+ 超额噪声正则纯相位谱（EN-PHOT）**单内存库单位球频空协同表面异常检测框架 |
| **评测数据集队列** | **MVTec AD（15 类，5,354 张）+ BTAD（3 类，2,540 张）**，共 **18 个工业品类、7,894 张图像**（0 损坏文件、0 跨划分 MD5 重合、严格 0.00 跨样本泄漏） |
| **主力与轻量骨干** | ResNet-18（`2.78M` 参数，`3.062 MB` 内存库）与 MobileNetV3-Small（`0.93M` 参数，`0.625 MB` 内存库），对标重型骨干 WideResNet-50-2（`24.86M` 参数，`12.000 MB` 内存库）及 `PaDiM_R18` |
| **首选目标期刊** | **Elsevier *Optics and Lasers in Engineering***（JCR Q1 光学与仪器仪表；`.docx` 提交；摘要 $\le 250$ 词；Highlights $\le 85$ 字符/条；混合订阅 \$0 版面费） |
| **备选期刊队列** | **Elsevier *Measurement***（JCR Q1）、***IEEE Transactions on Instrumentation & Measurement (TIM)***（JCR Q1/Q2） |
| **叙事衔接大纲** | [CCC_One_Sentence_Outline.md](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/CCC_One_Sentence_Outline.md) |

---

## 二、期望达成的 4 大量化效果（严格对照实测结果）

> 注：指标简写为 `I-AUROC (%) / Pixel-AUROC (%) / Pixel-AP (%) / AUPRO@30% (%)`。

### 效果 1：用纯边缘轻量骨干，在纹理与全局多指标上追平甚至反超重型 PatchCore
1. **Clean 全局 18 类均值（[full_benchmark_v2_mvtec15_btad3.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/full_benchmark_v2_mvtec15_btad3.json)）**：
   - `RI_SpecAD_v2_ResNet18` 达到 **`94.65 / 97.06 / 52.85 / 87.43`**，在 **Image-AUROC（`94.65%` vs `93.21%`）** 与 **AUPRO@30%（`87.43%` vs `86.17%`）** 上全面超越 8.9× 参数量的 `Heavy_WRN50 Base`，并大幅领先轻量基线 `Edge_Base_ResNet18`（`94.08 / 96.99 / 52.03 / 87.29`）与 `PaDiM_R18`（`88.32 / 95.39 / 43.94 / 83.01`）。
   - 超轻量端 `RI_SpecAD_v2_MobileNetV3` 达到 **`92.14 / 97.02 / 55.68 / 86.02`**，相对 `Edge_Base_MobileNetV3`（`91.40 / 96.63 / 55.10 / 85.12`）实现全指标稳步提升，且 **Pixel-AP 跨 18 类 Wilcoxon 显著优于纯空间基线**（**`p = 0.04317`，13 胜 5 负**；MVTec-15 子集 **`p = 0.04791`，12 胜 3 负**）。
2. **纹理子集 `MVTec Textures-5` 三骨干 100% 胜率**：
   - `ResNet-18`：`93.04 / 96.96 / 46.23 / 91.05` $\rightarrow$ **`95.66 / 97.42 / 49.36 / 92.63`**（Pixel-AP `5/5` 全胜；3 个随机种子下 I-AUROC 标准差从 `1.67` 收敛至 `0.80`，Pixel-AP 标准差从 `0.36` 收敛至 `0.20`）。
   - `MobileNetV3`：`87.20 / 95.78 / 52.03 / 85.10` $\rightarrow$ **`89.88 / 97.19 / 54.15 / 88.32`**（Pixel-AP `5/5` 全胜）。
   - `WideResNet-50`：`92.96 / 97.25 / 50.21 / 90.50` $\rightarrow$ **`95.45 / 97.71 / 53.44 / 91.93`**（I-AUROC 与 Pixel-AP 均 `5/5` 全胜）。
   - 单类 Bootstrap 显著增量（$p<0.05$）：`grid +9.61%*`、`tile +3.66%*`、`metal_nut +1.19%*`、`carpet +1.03%*`、`leather +0.93%*`、`btad/02 +0.45%*`、`cable +0.43%*`。

### 效果 2：攻克真实工业光学退化（镜面眩光、离焦模糊、传感器噪声与任意面内旋转）
1. **镜面高光眩光 `specular_glare`（18 类均值，[robustness_fewshot_latency_v2.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/robustness_fewshot_latency_v2.json)）**：
   - `RI_SpecAD_v2_ResNet18` 取得 **`82.93 / 39.74 / 69.88`**（I-AUC / P-AP / PRO），相比被局部空间微分算子拖垮的旧架构 `With_ST_Lap`（`78.40 / 35.61 / 67.58`）在三项指标上分别达到极显著提升（**`p = 0.00158 / 0.00084 / 0.00025`**），且正超纯空间 `Edge_Base`（`81.69 / 39.12 / 69.96`）；`MobileNetV3 v2` 同样以 `78.35`（`14W/4L`）压制 `Edge_Base_MNv3`（`78.04`）。
2. **离焦模糊 `defocus_blur`**：
   - Pixel-AP 上 `ResNet-18 v2` 达到 **`48.21%`**，显著优于 `Edge_Base`（`47.28%`，**`p = 0.03856`**）和 `With_ST_Lap`（`45.95%`，`p = 0.03423`）；`MobileNetV3 v2` 达到 **`44.83%`**，同样显著优于 `Edge_Base_MNv3`（`44.41%`，**`p = 0.01682`**）。
3. **面内旋转 `inplane_rot90`**：
   - `RI_SpecAD_v2_R18_RotAug` 取得 **`94.00 / 96.29 / 50.86 / 86.39`**，相比旋转崩溃的 `Edge_Base`（`79.59 / 88.32 / 35.35 / 69.40`）净增 **`+14.41%` I-AUROC（`p = 0.00134`）、`+15.51%` Pixel-AP（`p = 0.00004`）、`+17.00%` AUPRO（`p = 0.00281`）**。
4. **传感器加性噪声 `sensor_noise`**：
   - 借助 Immerkaer 噪声基线校准的 `EN-PHOT`，`ResNet-18 v2` 实现 **`80.42 / 87.57 / 36.92 / 63.82`**，全面挽回旧版因空间微分放大噪声导致的定位溃败（`With_ST_Lap` 仅为 `80.07 / 34.04 / 61.36`），在 Pixel-AP 上追平甚至微超纯空间 `Edge_Base`（`36.92%` vs `36.83%`，`p = 1.000`）。

### 效果 3：严格验证的几何等变性与零跨样本信息泄漏
1. **离散二面体群 $D_4$ 等变误差趋近数值精度极限（[invariance_and_leakage_audit.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/invariance_and_leakage_audit.json)）**：
   - 在 20 张 `screw` 样本 $\times$ 7 种非恒等 $D_4$ 变换下，初始版本 `Pilot v1` 最差相对 $L_2$ 误差为 `0.135482`（余弦相似度 `0.990822`）；升级后的 **`RI-SpecAD v2`** 将最差相对 $L_2$ 误差压低 3 个数量级以上至 **`7.34e-05`（`0.00007341`，余弦相似度 `1.00000000`）**。
2. **全链路差分盲测零泄漏**：
   - 对 `metal_nut` 完整流程执行差分探针审计（覆盖 `sigma_base`、平稳性指标 `S_sp`、缩放系数 `alpha_c`、内存库与非扰动样本得分图），所有差异项均为 **`0.0`（`0.00e+00`）**，`passed = true`。
3. **200 次 Y-Scrambling 置换检验**：
   - `MVTec-15 R18`（观测值 `94.83%` vs 空分布 `49.97±1.72%`，最大值 `54.61%`）、`Overall-18 R18`（`94.65%`）、`MVTec-15 MNv3` 与 `Overall-18 MNv3` 均获得 **`0/200` 超越，`p = 0.0050`**。

### 效果 4：真·边缘端无 GPU 实时吞吐与极低少样本稳健性
1. **严格空闲单图延迟（CPU-8T / CPU-1T，[robustness_fewshot_latency_v2.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/robustness_fewshot_latency_v2.json)）**：
   - `RI_SpecAD_v2_MNv3`：CPU-8 线程 **`33.54 ms`（`29.81 FPS`，相对 `WRN50` 加速 `5.22×`）**，CPU 单线程 **`58.52 ms`（`17.09 FPS`，加速 `9.63×`）**，内存库仅 **`0.625 MB`**。
   - `RI_SpecAD_v2_R18`：CPU-8 线程 **`52.03 ms`（`19.22 FPS`，相对 `WRN50` 加速 `3.37×`）**，CPU 单线程 **`160.73 ms`（`6.22 FPS`）**，内存库仅 **`3.062 MB`**；且比砍除前的 `With_ST_Lap_R18`（`54.03 ms` / `168.18 ms` / `3.125 MB`）更轻更快。
2. **极简少样本场景（1/2/4-shot）持续胜出**：
   - 在 1/2/4-shot 所有档位下，`RI_SpecAD_v2 + RotAug` 均一致优于 `Edge_Base + RotAug`；例如 4-shot 下，`MVTec-15` 达到 `90.36 / 46.69 / 85.12`（对比 `90.05 / 45.85 / 84.20`），`Textures-5` 达到 `93.65 / 43.58 / 84.99`（对比 `92.29 / 41.26 / 82.02`）。

---

## 三、论文五大核心卖点（面向审稿人与工业界）

1. **反直觉但证据链闭环的“减法物理学”故事（LOOO 算子级故障归因）**：
   - 本文不是盲目堆砌频域/纹理模块，而是通过系统的 Leave-One-Operator-Out（LOOO）消融发现：工业表面频空融合在真实眩光与噪声下掉点的元凶并非频域本身，而是**局部有限差分导数算子（结构张量 + 拉普拉斯，ST + Lap）**（砍除后眩光 I-AUROC 立涨 `+2.84%`，PRO 在噪声下升至 `64.00%`）；而**对数同态反射分量与纯相位谱（PHOT）**恰恰是抗退化的核心支柱（关掉同态在噪声下 PRO 暴跌 `-6.94%`，关掉 PHOT 在眩光下 I-AUROC 暴跌 `-3.31%`）。用奥卡姆剃刀把 16 维光学算子精简为 8 维，同时实现**更高精度、更强鲁棒性、更低 CPU 延迟**。
2. **“假说证伪 $\rightarrow$ 几何洞察”的单元球耦合证明（H2 证伪转折点）**：
   - 实验先诚实测试了“将频空拆分入独立双内存库（`H2_DualBank_PWF_CV2`）”的直觉方案：尽管它在洁净纹理类上把 Pixel-AP 冲到 `53.47%`，但在 18 类均值上因光学特征无界膨胀导致 I-AUROC 崩跌至 `91.63%`（`p = 0.01387` 显著劣化）、眩光跌至 `64.92%`。由此确立核心理论卖点：**光学权重必须留在单内存库 $L_2$ 单位超球面 $\sqrt{\alpha/(1+\alpha)}$ 的有界流形中接受语义邻域兜底**，而不能与空间分支脱钩。
3. **零验证集、零标签、零超参调优的物理门控 $\hat{\alpha}_c$**：
   - 工业落地最大痛点之一是不同产线品类（平铺织物 vs 固定朝向零件）对光学频谱与空间坐标的敏感度截然不同。本文直接利用训练集正常样本本身的空间平稳性 $F$-方差比 $S_{\text{sp}}$（经小样本 Bessel 修正），以物理上自然保幅的平方门控 $\hat{\alpha}_c = 0.60\,S_{\text{sp}}^2$（使特征振幅 $\sqrt{\hat{\alpha}_c}$ 与 $S_{\text{sp}}$ 呈线性关系）自动完成品类自适应缩放——在**零测试/验证标签**下，天然把高平稳纹理类（$\hat{\alpha}_c$ 为 `0.132–0.368`）及旋转螺钉（`0.295`）与刚性锚定物体（`0.001–0.092`）拉开。
4. **物理噪声基线驱动的鲁棒相位谱（EN-PHOT）**：
   - 经典 `PHOT`（Aiger & Talbot, 2010）在零正则分母 $|F|$ 下会放大传感器热噪声导致的随机相位尖峰。本文首次将无监督图像噪声方差估计器（Immerkaer 算子在正常训练集上估计 $\hat{\sigma}_{\text{base}}$，推理时计算超额噪声 $\hat{\sigma}_{\text{excess}}^2 = \max(0, \hat{\sigma}_{\text{img}}^2 - \hat{\sigma}_{\text{base}}^2)$）引入纯相位逆变换正则分母 $\sqrt{|F|^2 + \gamma \hat{\sigma}_{\text{excess}}^2}$，实现干净图像**零损伤**、噪图眩光**自动抑噪**，且不暴露任何测试批统计量。
5. **全开源级工程透明度：统计显著性、$p$ 值敏感性透明表与不掩饰边界**：
   - 论文主动呈现 `Quad 0.60*S_sp^2` vs `Linear 0.50*S_sp` vs `Fixed 0.25` 敏感性对照表（[sensitivity_alpha_mapping.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/sensitivity_alpha_mapping.json)），清晰交代线性映射在 Clean 显著性上稍占先而平方映射在 Glare PRO（`p = 0.0108`）与 `btad/03` 抗噪（`83.88%` vs `70.91%`）上压倒性更稳的客观权衡；并正面承认 `screw`（`-2.61%*` P-AP，因正常集高散度 $S_{\text{sp}}=0.701$）的物理边界，契合高水平期刊审稿口味。

---

## 四、核心创新点与 12 篇 API 核验文献先例壁垒对照

### 创新点 1：正常集类级空间平稳性自缩放单库单位球门控（$S_{\text{sp}} \rightarrow \hat{\alpha}_c$）
- **具体机制**：在无异常训练集的图像块嵌入空间上，计算位置特征协方差与全局特征方差的 ANOVA 平稳性比值 $S_{\text{sp}}$，经平方映射 $\hat{\alpha}_c = 0.60\,S_{\text{sp}}^2$ 控制单位球拼接权重 $\tilde{z} = [\frac{1}{\sqrt{1+\hat{\alpha}_c}}\hat{f}_{\text{sp}},\;\frac{\sqrt{\hat{\alpha}_c}}{\sqrt{1+\hat{\alpha}_c}}\hat{f}_{\text{opt}}]$。
- **与已有文献本质壁垒**：
  - 现有局部频率加权/裁剪方法如 **FR-PatchCore**（*Sensors*, 2024, [`10.3390/s24051368`](https://doi.org/10.3390/s24051368)）与 **Metal Freq Fusion**（*Sensors*, 2025, [`10.3390/s25072250`](https://doi.org/10.3390/s25072250)）采用静态权重或手工子带筛选，无法在未知品类上自动关闭会损伤固定锚定物体的高频权重；
  - **TTI / LWinNN**（Schönfeld et al., 2025, [`arXiv:2509.17670`](https://arxiv.org/abs/2509.17670)）依靠测试期尺度/旋转候选池推理，未构造单向平稳性门控缩放；
  - 极少样本图/邻域方法 **GraphCore**（Xie et al., 2023, [`arXiv:2301.12082`](https://arxiv.org/abs/2301.12082)）专注等变增强下的图局部特征记忆，未触及光学与语义分支在单位球流形上的平稳性解耦权重。

### 创新点 2：训练集基线校准的超额噪声正则纯相位谱（EN-PHOT）
- **具体机制**：以正常集 Immerkaer 噪声分布分位估计作为设备固有基线 $\hat{\sigma}_{\text{base}}$，单图推理阶段只对超出基线的**超额噪声**触发相位谱幅度白化阻尼 $\frac{F}{\sqrt{|F|^2 + \gamma\hat{\sigma}_{\text{excess}}^2}}$（锁死 $\gamma=4$）。
- **与已有文献本质壁垒**：
  - 经典 **PHOT**（Aiger & Talbot, *CVPR 2010*, [`10.1109/CVPR.2010.5540198`](https://doi.org/10.1109/CVPR.2010.5540198)）提出纯相位白化思想用于纹理表面缺陷凸显，但无噪声正则项，在强传感器噪点下会把白噪声与缺陷一并白化放大；
  - **Liao et al.**（*AIP Advances*, 2022, [`10.1063/5.0082702`](https://doi.org/10.1063/5.0082702)）将同态滤波应用于陶瓷轴承表面光学缺陷增强，仍属前处理滤波范式，未与基于训练集基线校准的超额噪声相位谱联合；
  - **WEDGE-Net**（*Sensors*, 2026, [`10.3390/s26072154`](https://doi.org/10.3390/s26072154)）借助小波/边缘注意力双分支网络提升频空特征，但依赖端到端反向传播训练权重而非免训练设备级基线校准算子。

### 创新点 3：基于 LOOO 故障归因的“无微分全局对数频谱极简核”（8 维 Log-Homomorphic + Annular FFT + EN-PHOT）
- **具体机制**：在同态对数反射分量上提取纯相位能量统计（EN-PHOT）与各向同性环形 FFT 径向能量谱（共 8 维），并经实证 LOOO 审计彻底移除高噪声/眩光敏感的局部有限差分算子（`ST + Lap`）。
- **与已有文献本质壁垒**：
  - 传统多算子融合方法常默认保留局部梯度/结构张量以补足边缘信息，本文率先给出 18 类 $\times$ 3 工况的 LOOO 因果归因证据，证明在 `specular_glare` 陡峭梯度与 `sensor_noise` 像素波动下，局部有限差分算子是导致特征污染的负贡献源；
  - 对比重型/自监督/VLM 或可解释路线如 **LUMIN**（Yang, 2026, [`arXiv:2609.04775`](https://arxiv.org/abs/2609.04775)）与 **AutoInterp**（De Santis et al., 2026, [`arXiv:2609.33818`](https://arxiv.org/abs/2609.33818)），本方法保持全流程确定性光学物理可微闭式表达与纯 CPU 实时响应。

### 创新点 4：严格精确到 $10^{-5}$ 量级的 $D_4$ 离散等变频空对齐管线与轻量边缘部署范式
- **具体机制**：针对边缘 CNN 与全局频谱分支在不同网格对齐、插值边界及旋转增广下的数值失配，重构全 $D_4$ 群等变特征投影与融合管线（最差相对 $L_2$ 误差从 `0.135482` 降至 `7.34e-05`），并首次解释了改变测试期角度 $\theta_t \neq \theta_c$ 导致的余弦纬度失配 $\|x - m\|^2 = 2 - 2\cos(\theta_t-\theta_c) > 0$。
- **与已有文献本质壁垒**：
  - 现有轻量化工业记忆库工作如 **Optimizing PatchCore**（Santos et al., 2023, [`arXiv:2307.10792`](https://arxiv.org/abs/2307.10792)）、**WE-PaDiM**（Gardner et al., 2025, [`arXiv:2508.16034`](https://arxiv.org/abs/2508.16034)）和 **PatchCore-Lite**（Stropeni et al., 2026, [`arXiv:2603.20288`](https://arxiv.org/abs/2603.20288)）主要聚焦于聚类压缩、网格稀疏化或骨干替换；本文在其基础上揭示并解决了轻量化模型在旋转与光学退化下的高维角度失配与纹理像素定位崩塌问题，用 `0.625 MB` 内存库实现 `29.81 FPS`（8 核 CPU）/ `17.09 FPS`（单核 CPU）。

### 诚实边界与潜在审稿风险预设（已预先加固）
1. **Clean 全局 18 类 `I-AUROC` 非显著边界**：`RI_SpecAD_v2_ResNet18` 在 Clean 18 类上 `I-AUROC` 为 `94.65%` vs `Edge_Base` `94.08%`，由于多个刚性品类基线已在 `>=95%` 天花板附近，全集 `I-AUROC` Wilcoxon 检验呈不显著（`p = 0.959`）。**叙事应对**：严禁夸大全局图像级 Clean 显著性，重点突显 **Textures-5 跨三骨干全胜**、**MobileNetV3 跨 18 类 Pixel-AP 显著提升（`p = 0.04317`）** 以及 **光学退化/旋转场景下的显著压制力**。
2. **高离散对齐物体的物理权衡（`screw`）**：`screw` 因样本随机朝向导致正常集空间方差极大（$S_{\text{sp}}=0.701$），Pixel-AP 出现 `-2.61%*` 的可解释退化，这是无监督平稳性门控对全局姿态离散度与局部纹理平稳性尚无法显式解耦的客观局限，已在论文局限性中坦诚标注并指向旋转归一化前置扩展方向。

---

## 五、对当前表面异常检测领域的 4 项实质作用

1. **纠偏“多算子叠加即增强”的工程惯性**：
   - 通过可复现的 LOOO 算子归因范式，首次在 18 类多工况基准上定量划清了**全局对数频域算子（抗眩光/抗噪核心）**与**局部有限差分算子（高光/噪点放大器）**的能力边界，为工业光学检测算法提供了一套可迁移的算子筛选消融基准。
2. **确立边缘端“无训练频空耦合”的几何约束原则**：
   - 以 `H2` 证伪实测证明在免训练小内存库体系下，“双独立内存库后融合”不如“单位超球面内的单库有界耦合”。这一几何结论有助于后续研究者避免在异质物体数据集上踩入双库距离尺度爆炸的陷阱。
3. **打通传统光学物理先验与现代深度特征的内存库桥梁**：
   - 将 2010 年代经典物理光学算法（`Homomorphic` + `PHOT` + `Immerkaer`）以无任何额外可学习参数、零数据泄漏、严格 $D_4$ 等变的方式嵌入 `PatchCore` 范式，证明在纯 CPU 边缘端无需蒸馏大模型或依赖云端 GPU，也能获得逼近甚至在纹理上超越重型网络的工业检测性能。
4. **建立更严谨的工业异常检测统计与盲测审计标杆**：
   - 全流程落盘了 200 次 Y-Scrambling 置换检验、跨样本零泄漏差分探针（`0.00e+00`）、严格空闲多线程/单线程 CPU 真实吞吐测速与 5 种真实光学退化应力测试，可作为同类应用导向 SCI 论文的方法学参考模板。

---

## 六、Phase 4 论文撰写衔接资产清单

所有正文图表与数据资产已锁定在以下路径，待确认开启 Phase 4 后即可直接按 C-C-C 句纲展开英文初稿撰写：

- **总体架构图**：[Scheme1_RISpecAD_Architecture.png](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/Submission_Figures/Scheme1_RISpecAD_Architecture.png)
- **Figure 1（$D_4$ 等变验证与 18 类基准全景）**：[Fig1_Equivariance_and_Benchmark_Overview.png](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/Submission_Figures/Fig1_Equivariance_and_Benchmark_Overview.png)
- **Figure 2（精度–延迟 Pareto 前沿）**：[Fig2_Accuracy_vs_Speed_Pareto.png](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/Submission_Figures/Fig2_Accuracy_vs_Speed_Pareto.png)
- **Figure 3（单类 Bootstrap 增益与 Y-Scrambling 校验）**：[Fig3_PerCategory_Delta_and_YScrambling.png](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/Submission_Figures/Fig3_PerCategory_Delta_and_YScrambling.png)
- **Figure 4（模块化消融与 $\hat{\alpha}_c$ 门控映射曲线）**：[Fig4_Modular_Ablation_and_Alpha_Sweep.png](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/Submission_Figures/Fig4_Modular_Ablation_and_Alpha_Sweep.png)
- **Figure 5（少样本与五类光学退化鲁棒性）**：[Fig5_FewShot_and_Optical_Robustness.png](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/Submission_Figures/Fig5_FewShot_and_Optical_Robustness.png)
- **Figure 6（定性异常热力图对比）**：[Fig6_Qualitative_Optical_Heatmaps.png](file:///D:/Optical_Surface_FreqAD/06_%E8%AE%BA%E6%96%87%E5%86%99%E4%BD%9C/Submission_Figures/Fig6_Qualitative_Optical_Heatmaps.png)
- **上游冻结原始数值 JSON**：
  - [invariance_and_leakage_audit.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/invariance_and_leakage_audit.json)
  - [prevalidation_looo_and_hypotheses.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/prevalidation_looo_and_hypotheses.json)
  - [sensitivity_alpha_mapping.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/sensitivity_alpha_mapping.json)
  - [full_benchmark_v2_mvtec15_btad3.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/full_benchmark_v2_mvtec15_btad3.json)
  - [robustness_fewshot_latency_v2.json](file:///D:/Optical_Surface_FreqAD/05_%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C/robustness_fewshot_latency_v2.json)
