> 代码采用两层结构：根目录保留 train.py、evaluate.py、benchmark.py；mbrl/ 包含模型、算法和工具；envs/ 包含环境与飞机资产；configs/、docs/、tests/ 分别保存配置、文档和测试。本页保留原论文公式与归属；可选原机制不等于当前实现的全部功能。运行协议以README.md为准。

# DSSDL、TILT 与 CLF：原论文公式、代码定位及本工作接法

**当前实施选择**：见 [当前实现索引](../README.md)。首版只选各原工作的核心思想：固定维任务坐标、可训练二次型 CLF、候选硬筛选和最终复检。本文的完整原机制/凸盒路线作为出处、推导与可选升级保留。

核对日期：2026-11-19。本文替代“缺原论文而采用通用原型”的说明。**原方法、选取的核心思想、本工作新增适配**逐项区分；不要求把三篇所有贡献重新实现一遍。

## 0. 实际核对的来源与阅读顺序

| 编号 | 实际阅读的材料 | 关键定位 | 使用范围 |
| --- | --- | --- | --- |
| D | *Disentangled Shared-Specific Dynamics Learning for Cross-System Identification*，用户稿 `main(20261108-121826).pdf` | pp.9—11，式 (11)—(18)、Algorithm 1；p.2 框架 | DSSDL 原结构和三阶段算法 |
| DS | DSSDL `SI(4).pdf` | Supplementary Notes 3、3.5、5、6 | 网络、符号发现/回填、固定预算适应及证据边界 |
| DC | [DSSDL 作者仓库](https://github.com/PaoShou-China/DSSDL) | `DSSDL_mask.py`、`fast_adapt.py`；`revision_2026_11/README.md` 与 `SYMBOLIC_WORKFLOW.md` | 代码定位；新复现协议优先于历史 query 停止逻辑 |
| T | *Risk-Tilted Domain Randomization on a Scale-Coupled Parameter Family for Robust Quadrotor Control*，用户稿 `ICRA27_root(1).pdf` | Sec.III，式 (3)、(6)、(9)、(11)、(13)—(17)、Algorithm 1、Table I | TILT 原机制；不将旧版本参数混入 |
| C | *Safe Reinforcement Learning for Aerospace Control via Model-Relaxed Lyapunov Stability*，用户稿 `jasr-template(2).pdf` | Sec.2.3/3，式 (6)—(10)、(18)、(19) | SAC-CLF 的 CLF、模型裕量和约束内平滑 |
| CP | [SAC-CLF 正式发表页](https://doi.org/10.1016/j.asr.2026.02.032) | Advances in Space Research 77(10), 10691—10706, 2026 | 已核验书目信息与摘要；原刊全文未逐式取得，不能假定与作者稿完全同版 |
| L | [Zhang & Fan, LYGE, L4DC 2024](https://proceedings.mlr.press/v242/zhang24a/zhang24a.pdf) | p.5，式 (3)—(5) | 学习型 CLF 的额外依据；不是 SAC-CLF 原方法 |

当前仓库阅读顺序：README.md（运行和代码索引）→本文件（论文归属与公式）→mbrl/models.py、mbrl/algorithm.py、train.py（实际实现）。全文不把作者稿视为正式发表定理的自动副本。

三个最重要的更正：

1. DSSDL 不是“共享网络＋线性专属头”这个通用结构。**共享**指函数/权重在任务之间复用；**专属**指任务坐标。符号函数和神经修正本身都共享，二者都能依赖专属坐标。
2. TILT 不是将失败率、模型误差等随意加权后 softmax。原机制是**工况条件期望回报的指数倾斜＋经验 KL 温度反馈**。模型误差与证书失败可先做诊断，不混入原 TILT 权重。
3. SAC-CLF 的原 CLF 是 **LQR/CARE 给出的二次型**，不是直接学出来的神经 CLF。当前要学 CLF，需明确借鉴 LYGE 等工作，并将非仿射离散约束作为本工作的改造。

## 1. DSSDL 原论文究竟做什么

### 1.1 任务坐标不是物理参数标签

给定 N 个相关系统的数据集 D_i={(s,y)}，训练知道系统 ID i，但不用真实质量、惯量等参数监督任务表示。用 z_i 代替原文 θ_{μ,i}，避免与网络参数重名：

$$v_i=\Phi e_i,\qquad z_i=v_i\odot g,\qquad
\widehat y=f_s(s,z_i;\theta_s)+f_n(s,z_i;\theta_n).\tag{D1}$$

Φ∈R^(pmax×N) 是 embedding 表，e_i 为 one-hot ID，g 为全任务共用的二值门。f_s 是符号响应，f_n 是神经修正；θ_s、θ_n 对所有任务共享。z_i 不要求等于真实参数，也不要求每个维度有唯一物理含义。[D: (11),(15)]

**代码接口**：`predict_response(state_action_features, task_code)`，不允许测试时把未见 ID 或真实故障参数当作 z 输入。

### 1.2 Stage I：先选维度，不先拟合符号式

原稿前向门和反向 surrogate 是：

$$g_j=\mathbf1\{\omega_j\ge0\},\qquad
\frac{\partial g_j}{\partial\omega_j}\approx\sigma(\omega_j)(1-\sigma(\omega_j)).\tag{D2}$$

可直接写成 PyTorch：

```python
prob = torch.sigmoid(gate_logits)
hard = (gate_logits >= 0).to(prob.dtype)
gate = hard.detach() - prob.detach() + prob
z = embedding(task_id) * gate
loss = mse(neural_response(features, z), response) + lambda_ste * gate.sum()
```

此时 f_s=0，目标为：

$$L_I=\operatorname{MSE}(f_n(s,z_i),y)+\lambda_{STE}\sum_jg_j.\tag{D3}$$

原稿 gate penalty 是 gate 的和，保留 inactive 项 surrogate 梯度。不要改成 `abs(gate).sum()` 后默认在 g=0 的次梯度仍等价。[D: (12)—(14)、Algorithm 1]

原稿选择法：各源任务留出 20% validation；保存非零 mask 检查点；计算 task-wise RMSE 的均值 m 与标准误 s。选活跃维最少且 m≤m_best+s_best 的候选；再以更低 m、较晚 epoch 打破平局。若所有 mask 均为空，报告失败。恢复选中模型后**冻结 g**，再稳定训练 embedding 和神经权重。[D: Algorithm 1]

本任务建议 pmax=8 与原稿成对控制一致，不能预设四旋翼必然只需三个坐标。原稿惯量姿态模型选三维，不推出质量、阻力、电机迟滞和故障扩展后仍为三维。

### 1.3 Stage II：符号发现 B → 回填训练 A

原稿实际顺序每轮先 B 后 A，A/B 是步骤名而不是执行次序。

**B：冻结当前模型和源任务坐标，生成 teacher 响应** ỹ=f̂_old(s,z_i)。PySR 搜索输入 (s,z_i) 到该响应的表达式：

$$L_B=\operatorname{MSE}(f_s(s,z_i;\theta_s),\widetilde y)+\gamma C(f_s).\tag{D4}$$

C 是表达式复杂度；按源 validation 误差和 size 选候选。搜索完的表达式做显式系数归并；精确等价代换用代数和数值检查验证，删项/绑系数属于近似，另存误差。原记录的 LLM 辅助与作者确认，不应被包装成全自动符号化简器。[D: (17)、DS: Note 3.5、DC: SYMBOLIC_WORKFLOW]

**A：固定符号结构，更新共享数值系数、共享神经权重和源任务坐标**：

$$L_A=\operatorname{MSE}(f_s+f_n,y)+\lambda_{rec}\operatorname{MSE}(f_s,y).\tag{D5}$$

第二项约束符号部分单独解释响应。只有第一项时，f_n 可以补偿 f_s 的错误。因此记录 `symbolic_mse` 与 `complete_mse`，不能只报两者和的误差。g 始终固定。[D: (16)]

原 SI 示例为 MetaNet MLP hidden=[128,128]、SiLU，具体原实验与新增对照设置分开。当前工程为控制梯度和有效界改 tanh、加多步损失，必须标作**本工作适配**，不能称原结构逐项复现。[DS: Note 3]

### 1.4 Stage III：共享部分全部冻结，只调目标坐标

$$z_0^{init}=\frac1N\sum_i z_i,\qquad
\min_{z\in\mathcal A(g^*)}\operatorname{MSE}(f_s(s,z;\theta_s^*)+f_n(s,z;\theta_n^*),y),$$
$$\mathcal A(g^*)=\{z:z\odot(1-g^*)=0\}.\tag{D6}$$

只更新 active z；不更新符号结构、共享系数、神经网络、gate 或归一化。原稿用 support 拟合，query 只评估。根目录历史 `fast_adapt.py` 将 query loader 传给 trainer，不能直接把旧脚本的停止/选点逻辑搬到新任务；以 2026-11 复现包的固定预算、support-only 协议核对。[D: (18)、Algorithm 1；DC: revision README]

在线实施是将 support 换成因果滑窗 W_t={(s_k,y_k):k≤t−1}，每拍预算 K_z 次梯度：

$$z^{(k+1)}=\Pi_\mathcal Z\!\left[(z^{(k)}-\eta_z\nabla_zL_{W_t})\odot g^*\right],\qquad k=0,\ldots,K_z-1.\tag{D7}$$

这是本工作对 support-only 拟合的因果/有界适配，投影 Z 为新增；原 DSSDL 的核心更新是低维坐标优化，不是此前给出的 RLS。若用户另有指定 A，再用它替换 D7。非线性 f_s/f_n 下不能默认使用线性头 RLS 的闭式更新。

原稿 Lorenz/FHN 在线案例用过去 0.5 s 的窗口；50 Hz 对应 25 个转移可作先导起点，**不是四旋翼的已验证窗口长度**。原文几百至上万 support 更新是离线评估预算，不可直接塞进 20 ms 控制周期。先测 K_z=1 的耗时和恢复，再调。

## 2. DSSDL 怎么成为当前世界模型

### 2.1 本工作选取的核心：共享响应＋受门控坐标适应

直接选择的可实施接口是：

$$\widehat r=f_s(s(x,u),z;\theta_s)+f_n(s(x,u),z;\theta_n),\qquad
\widehat x^+=F_{nom}(x,u)\boxplus(S_r\widehat r).\tag{D8}$$

原论文 y 是 system response，含导数等任务；本方案明确改成**固定控制周期的局部残差响应**，使用实施指南式 (9)/(11) 的 26 维输入、16 维标签。D8 是接口适配；D1—D6 的共享/专属组织、门控和符号回填保持可对应。不要把自己已有 F_nom 称为“PySR 发现的 f_s”。

若先采用原稿的连续响应形式，则训练 [v̇,ω̇,ṅ] 等通道并积分预测。**一个 run 只能选一种响应语义**，数据标签、损失、在线更新与 CLF 预测必须统一，不能训练导数、推理时当状态增量。

首轮可令 f_s=0 跑通门控和适应，但命名 `DSSDL-inspired neural shared-specific model`。完成搜索和 D5 回填才命名含符号的适配版。若论文只继承共享/专属核心思想，这个神经版可以作为最小实现，但不能声称继承了完整符号发现贡献。

### 2.2 与策略和 CLF 的真正连接

$$u_c=\pi_\phi(x,r,z_t,u_{t-1}),\qquad
\widehat e^+=E(\widehat F(x,u;z_t),r^+),$$
$$h_t(u)=V_\psi(\widehat e^+)+b_V(\chi,u,z_t)-\max\{\lambda_VV_\psi(e),v_\star\}.\tag{D9}$$

同一 z_t 必须同时进入模型、策略条件和 h 的预测计算，且本拍冻结版本。这里将模型裕量记 b_V，TILT 逆温度记 β_T，避免旧文档两个 β 混用。z 更新后重算中心与动作盒；“模型更准”不自动代表旧 CLF 证书仍有效。

### 2.3 实施检查

- 同一状态动作切换源 ID：改变 z、复用 θ_s/θ_n。
- 冻结共享权重，有限差分核对 ∂f̂/∂z，确保符号实现对 z 可微。
- 适应前/后对比相同 query，不用 query 选迭代。
- 零 gate、零 active 维、缺失窗口、reset、故障突变都显式处理。
- 比较 ordinary model / gated shared-specific / symbolic hybrid；再比较 frozen / updated z。不要求每个组合都进入最终主表，但需隔离主张。

## 3. TILT 原论文究竟做什么

### 3.1 风险对象是工况平均回报，而非一次偶然低回报

原稿物理工况 ζ=(λ_scale,ξ)，给定工况下还有初值、参考与扰动随机性：

$$G_{ij}=\sum_t\gamma^tr_t,\qquad
R_\phi(\zeta)=\mathbb E[G\mid\zeta],\qquad
\widehat R_i=\frac1M\sum_{j=1}^M G_{ij}.\tag{T1}$$

原稿 M=10；采样倾斜依据 R̂_i，而非从所有单回合里挑最差几个。[T: (5),(6)]

### 3.2 目标和指数倾斜来自同一个 KL-DRO 问题

$$\max_\phi\min_{q\ll p_0}\left\{\mathbb E_q[R_\phi(\zeta)]+\frac1{\beta_T}D_{KL}(q\|p_0)\right\},$$
$$q_{\beta_T}(\zeta)=\frac{p_0(\zeta)e^{-\beta_T R_\phi(\zeta)}}{Z(\beta_T)},\quad
Z=\mathbb E_{p_0}e^{-\beta_T R_\phi}.\tag{T2}$$

β_T>0 越大，对低回报越集中。负号不能写反；若代码使用 cost J=−G，则应让权重随 cost 上升。[T: (3),(13)]

每轮从 p₀ 抽一批新工况，原稿用 scrambled Sobol。计算该轮均值 μ_R、标准差 σ_R，实际权重：

$$a_i=\beta_T\frac{\mu_R-\widehat R_i}{\sigma_R},\quad
w_i=\frac{e^{a_i-a_{max}}}{\sum_j e^{a_j-a_{max}}}.\tag{T3}$$

与非标准化形式的有效逆温度关系为 β_eff=β_T/σ_R。[T: (15)] σ_R≈0 时当前 batch 无可靠回报区分，建议均匀权重且本轮不追涨 β_T；这是新增数值分支，不是论文中已证明的温度规则。记录 SD 的 ddof；新工程默认总体 SD(ddof=0)，若复现原代码则核对其实现。

### 3.3 KL 的对象与温度更新

这是相对于**同一批离散均匀经验先验**的 KL：

$$p_{0,N}=\frac1N\sum_i\delta_{\zeta_i},\quad q_N=\sum_iw_i\delta_{\zeta_i},\quad
D_{KL}(q_N\|p_{0,N})=\sum_iw_i\log(Nw_i)=\log N-H(w),$$
$$\beta_T^{next}=\operatorname{clip}\!\left[\beta_T\exp\{\eta_\beta(KL_{tar}-KL_{emp})\},10^{-3},10\right].\tag{T4}$$

若 KL 太小，下轮提高 β_T，KL 太大则降低。该反馈**不是每轮都严格满足 KL≤KL_tar 的求解器**。经验离散分布相对连续 p₀ 的 KL 不能直接用这条有限公式替代。[T: (16)]

**明确时间顺序**：用 β_T^round 算 T3、用该 w 算 KL、更新 next β；本轮训练固定使用刚刚算出的 w。不能更新 β 后偷偷重算另一套权重却继续报告旧 KL。TILT 原 Algorithm 1 的可实施解释按此存档。

### 3.4 原文的尺度耦合与可观测信息

原稿在自相似假设下使用：

$$m=m_0\lambda_s^3\xi_m,\quad I_{kk}=I_{kk,0}\lambda_s^5\xi_{I_{kk}},\quad
k_f=k_{f,0}\lambda_s^4\xi_{k_f},\quad d_c=\lambda_s d_{c,0}^{max}\xi_{dc}.\tag{T5}$$

λ_s=L/L₀ 为几何尺度，ξ 为残差；这些是训练仿真的工况，不是要传播的参数概率后验。原稿 λ_s∈[0.75,1.25]，标量 ξ∈[0.85,1.15]，‖ξ_dc‖≤1。[T: (10)—(12)] p₀ 是由这些随机变量生成的分布，不应不加说明改称物理参数空间欧氏体积上的“均匀分布”。

原策略只额外读可测尺度，不读 ξ：

$$\widetilde s=m_{drop}\log\lambda_s,\quad m_{drop}\sim\operatorname{Bernoulli}(p),\qquad m_{drop}=1\text{ at evaluation}.\tag{T6}$$

当前核对稿 p=0.7、每隐藏层拼接 log scale；原稿有 PPO actor/critic，新工作可只保留 actor 条件化或只继承倾斜采样。不要因借鉴 TILT 就加入额外 critic。[T: (17)、Table I]

### 3.5 尾部指标及与熵风险的区别

$$\operatorname{CVaR}_\alpha(R)=\max_\eta\left[\eta-\frac1\alpha\mathbb E_{p_0}(\eta-R)_+\right],\quad
\rho_{\beta_T}(R)=-\frac1{\beta_T}\log\mathbb E_{p_0}e^{-\beta_T R}.\tag{T7}$$

TILT 用平滑熵风险倾斜训练，独立评估工况回报的低尾 CVaR；二者不等同。原稿报告“最小 ceil(αN) 个回报的均值”，αN 非整数时与精确经验 CVaR 存边界权重差异。新代码同时提供 `fractional`（精确经验式 T7）和 `ceil`（匹配稿中报告），结果注明口径，不混用。[T: (9),(14) 后说明]

## 4. TILT 在当前 MBRL 中怎么接

选择 **T1—T4 的尾部倾斜机制** 即可，不必重做全部尺度条件化。固定单机型时可令 λ_s=1，随机质量、惯量、部分电机效率、阻力、迟滞等，先做物理可行检查；这是改变了原论文工况支持的适配。飞行中故障应把故障时刻与强度作为完整 episode scenario 描述的一部分，而不是假称原文已研究 episode 内参数跳变。

探测的控制器必须是**实际执行的整个闭环** C=(model,adaptation,actor,V,MPPI)，每个 episode 初始化 z。令：

$$R_\mathcal C(\zeta)=\mathbb E[G\mid\zeta;\mathcal C].\tag{T8}$$

用 T8 代替只评 actor 的回报进入 T3。本轮冻结用于探测的检查点，探测后固定工况权重，开展世界模型/策略/CLF 的预定训练块，再重探测。模型误差、中心失败和恢复时间作为**解释尾部的日志**，不默认加入 T3 打分。这样保留 TILT 原理论动机，避免上一版任意综合分数。

可选为防过度集中加入：

$$w_i^{train}=\eta_{mix}/N+(1-\eta_{mix})w_i,\quad0<\eta_{mix}<1.\tag{T9}$$

这是本工作可选扩展，**不是原 TILT 原式**，且混合后不是原问题 T2 的精确最优分布。主实验先不用；若使用必须列消融、区分混合前/后的 KL 和 ESS。

```python
for round_id in rounds:
    scenarios = fresh_training_scenarios(prior_seed[round_id])
    snapshot = freeze_actual_closed_loop()
    returns = probe(snapshot, scenarios, episodes_per_scenario=M).mean(axis=1)
    w, kl, beta_next = tilt(returns, beta_round, kl_target)
    for block in fixed_training_blocks:
        scenario = categorical_sample(scenarios, w)
        collect_causal_data_and_train_selected_modules(scenario)
    beta_round = beta_next
# 最终评估用独立先验工况，不用训练 w
```

原稿每轮 4096×10 回合探测是额外仿真开销，20 轮共 819200 次 probe episode；不能只匹配梯度步而声称等交互预算。先导可用 32/64 工况、每工况 3 次探测排错，正式预算按资源与估计方差决定，清楚标作适配而非原结果复现。

## 5. SAC-CLF 原论文：CLF 来自哪里

### 5.1 自动 LQR 构造，而非任意手填二次型

对名义平衡点 (x_d,u_d) 线性化：

$$\dot e=Ae+B\delta u,\quad \delta u=u-u_d,\quad
J=\int_0^\infty(e^TQe+\delta u^TR\delta u)dt,$$
$$A^TP+PA-PBR^{-1}B^TP+Q=0,\quad V_{LQR}(e)=e^TPe.\tag{C1}$$

这是作者稿式 (7)—(10)。实现用 CARE solver，并核查 stabilizability/detectability 或采用充分条件 Q≻0 与 (A,B) stabilizable，检查 P 对称正定和 Riccati 残差。Q/R 仍是任务设计，不是完全消除人为选择。

原稿为控制仿射系统 ẋ=f(x)+g(x)u+d(x)。固定目标时 CLF 方向为：

$$\dot V=\nabla V(e)^T[f(x)+g(x)u+d(x)].\tag{C2}$$

移动参考需加入 −ẋ_d；原平衡点构造不能直接假定适用于任意轨迹及执行器状态。线性系统的 LQR 结论不等于有饱和/故障的非线性全局保证。

### 5.2 原方法怎样使用 V：约束修正动作

原方法先生成 u_RL，再求最接近参考动作的 QP，并保留输入界与 CLF 条件。去掉不确定项仅写其骨架：

$$\min_{u,\epsilon\ge0}\|u-u_{ref}\|^2+k_\epsilon\epsilon,\quad
\nabla V^T(\widehat f+gu)+\gamma_VV\le\epsilon,\quad u\in\mathcal U.\tag{C3}$$

**重要边界**：ε>0 会放松下降，故“有 slack 且罚很大”不等于严格 CLF 下降；硬要求需 ε=0 且可行。不能把作者稿的措辞当成省略这些条件的依据。

### 5.3 不确定项的方向必须重新核查

所读作者稿式 (6)/(18) 出现 `−k_delta * grad(V)^T * sigma_d`，且 σ_d 被定义为逐元素标准差。该表达式**不能作为一般最坏情形上界直接复制**；这里指出的是所读稿的实现风险，不声称已核对正式排版版每一处符号。

若真实误差满足 |d_j−μ_{d,j}|≤kδ σ_{d,j}，则按支持函数直接推导：

$$\sup_d\nabla V^T(d-\mu_d)=k_\delta\sum_j|\partial_jV|\sigma_{d,j}\ge0.\tag{C4}$$

所以稳健充分条件应在预测 V̇ **加上**非负最坏误差上界，而不是减去一个可能变号的梯度点乘。GP 标准差本身也不自动给确定性误差集，还需额外置信或界条件。新工作使用离散 b_V≥0，不引入 RGPSSM/参数概率传播，符合当前范围。

### 5.4 原方法平滑思想如何继承

原作者稿式 (19)：

$$\|u-u_{RL}\|^2+\alpha_s\|u-u_{prev}\|^2
=(1+\alpha_s)\|u-u_{ref}\|^2+\text{const},\quad
u_{ref}=\frac{u_{RL}+\alpha_su_{prev}}{1+\alpha_s}.\tag{C5}$$

继承的是“**平滑目标放在约束选择内部**”，不是执行完再低通。若含 slack penalty，把整个目标除以 1+α_s 时 kε 也需同比缩放，才严格等价。当前可用 MPPI 代价 ‖u_k−u_{k−1}‖² 和动作变化率盒，最后动作仍过 CLF 检查，不必照搬 QP。

## 6. 当前工作不想手工造 CLF，该怎么办

主路线选 **学习型 CLF**。SAC-CLF 提供“稳定性条件约束动作＋约束内平滑”的联系；CLF 的学习结构另参考 LYGE，而非假称 SAC-CLF 原来就在学习神经 V。

LYGE 在离散未知动力学上联合学习局部模型、控制器和 V，采用二次项加非线性平方项，并惩罚 V(f̂(x,π(x)))−λV(x) 的正部分与相邻轮策略变化。[L: p.5，(3)—(5)] 它的采样/局部域条件与当前任务不同，不能直接移用其定理。

### 6.1 本工作采用的严格正定版本

$$V_\psi(e)=e^TPe+\gamma_g\|g_\psi(e)-g_\psi(0)\|^2,$$
$$P=p_{min}I+(1-d_ep_{min})\frac{LL^T+\delta I}{\operatorname{tr}(LL^T+\delta I)},\quad0<p_{min}<1/d_e.\tag{C6}$$

这是**本工作对 LYGE 结构的适配**：加 g(0) 锚点、P 下界与尺度固定，保证 V(0)=0 和严格正定；不直接宣称 LYGE 原式已经满足这些额外性质。当前 d_e=12，电机不在 V 内则须在模型/有效域额外约束。

可选用 C1 自动生成的 P_LQR 作初始化/对照，不是必备。若含四个电机动态，应对增广局部系统 CARE；其 P 维度通常不同于 12，不能把 16×16 结果随意截成 12×12 后沿用保证。主路线从 C6 的 SPD 初始化开始，免去必须有物理 CLF 的前提。

### 6.2 训练数据和损失写清楚

先用经典控制器和基础 actor 收集可控区域转移，再固定世界模型，交替学 actor 与 V。初版固定参考，后扩展平滑跟踪：

$$q_V(e)=\max\{\lambda_VV(e),v_\star\},\quad
\widehat e^+=E(\widehat F(x,u_c;z),r^+),$$
$$h_c=V(\widehat e^+)+b_V-q_V(e),\quad
L_{dec}=\mathbb E\,[h_c+\zeta(e)]_+^2,$$
$$L_\phi=L_{task}+\mu_cL_{dec}+\mu_{trust}\mathbb E\|\pi_\phi(o)-\pi_{old}(o)\|^2,\quad
L_\psi=\mu_VL_{dec}+R_{shape}.\tag{C7}$$

以上为新工作的损失，不是 LYGE 原公式逐项抄写。ζ 为训练裕量，实际执行用 h≤0。b_V 若暂为经验裕量，训练/报告都标 empirical；有效界未建立不能声称三维认证。β_T 与 b_V 的调参、单位、更新完全分开。

每轮从实际仿真轨迹和独立初始状态搜索正残差反例，再补充训练；测试集不回灌。训练 actor 时冻结 V 参数但保留 V 的输入梯度；训练 V 时冻结 actor，q_V 与 b_V 的 V 相关部分也要一致处理。最终部署冻结一个 V，模型和 z 的更新必须符合共同界或重新检查规则。

### 6.3 V 学到了以后真正怎么用

第一步，策略给 u_c；第二步，检查 h_c≤0；第三步，根据中心裕量和**区域**方向上界构造动作盒：

$$\sigma_c=-h_c-\delta_{num}\ge0,\quad
b_j=\min\{R_j,\rho_j\sigma_c/\ell_j\},\quad \sum_j\rho_j<1,$$
$$\mathcal C=\prod_j[\max(l_j,u_{c,j}-b_j),\min(h_j,u_{c,j}+b_j)].\tag{C8}$$

零方向/零宽和数值分支见实施指南。有效 b_V 覆盖预测误差、有效 ℓ_j 覆盖整个候选区域时，盒内动作满足真实一步下降。V 本身不“输出高斯分布”；它与模型一起定义允许支持 C，策略定义 C 内采样密度，MPPI 做成本加权。

本拍各样本的第一动作在同一 C 内，非负归一化权重的均值仍在 C 内。非仿射性不要求转成 QP。无合格中心时不能靠无限采样补上不存在的可行性；标失败或另作明确不在保证内的应急路径。

## 7. 三者有机结合的最小执行版本

| 部分 | 原论文保留的核心 | 本工作具体接法 | 不自动继承的主张 |
| --- | --- | --- | --- |
| DSSDL | 共享响应、稀疏任务坐标、只调目标坐标 | D8 的可微预测供 actor/CLF/MPPI，因果 D7 更新 z | 物理参数可辨识、任意故障收敛、原符号发现已复现 |
| SAC-CLF 思想 | 用 V 的下降条件组织动作、在约束内考虑平滑 | 学 C6 的 V，离散 C7/C8，替换 QP 为凸支持上的 MPPI | 原 CARE 候选对当前全部非仿射工况有效；松弛就是强约束 |
| TILT | 工况条件回报的指数倾斜与 KL 温度反馈 | 对完整闭环探测 T8，用 T3/T4 分配下一轮训练工况 | 原 PPO 更新公式、原尺度输入全部必需、零额外采样成本 |

**推荐首轮开发顺序**：神经共享/专属模型＋active z 适应 → 基础模型内策略 → 学习 CLF 与真实残差先导 → 动作盒/MPPI → 原回报型 TILT 倾斜。符号发现可并行离线做，确认收益后接 D5；不把 PySR 和 Julia 放进在线控制环。

## 8. 精确到接口的任务清单与验收

| 接口 | 输入/输出 | 必做检查 |
| --- | --- | --- |
| `task_gate(logits)` | pmax → binary gate；反向 sigmoid surrogate | hard forward、inactive surrogate、非零 mask 选择 |
| `shared_response(s,z)` | 26+p_eff → 16，返回 f_s 与 f_n 两部分 | shared 参数身份、符号值/导数、complete/symbolic 两种误差 |
| `fit_target_code(window,z)` | 因果窗口 → 新 active z | 只改 z、固定预算、reset、query 不参与 |
| `probe_controller(scenarios)` | 工况 batch → [N,M] 回报 | 实际完整闭环、每回合重置 z、独立种子 |
| `tilt_returns(R,beta)` | N 个平均回报 → w,KL,beta_next | 低回报权重大、标准化、近常数分支、温度先后顺序 |
| `clf(e)` / `clf_loss(batch)` | 归一化误差 → V / C7 | 正定、原点、模型反传、真实正残差、域外状态 |
| `build_allowed_box` | h_c,b_V,ℓ,l,h → C 或失败 | 原始依据与条件、饱和、零宽、失效分支 |
| `sample_mppi(C)` | 首拍共同 C → 实际最终动作 | 密度/权重一致、最后动作复查、时延 |

当前机制与回归测试集中在tests/test_core.py；TILT参考核只用于测试核对，不是原论文全实验复现。

## 9. 原论文与本工作必须分开的实验

1. **DSSDL**：普通模型/共享专属；冻结/只调 z；可选神经/符号混合。先看模型误差，再看故障恢复，不用原 Lorenz 或姿态误差替本三维跟踪结果。
2. **TILT**：统一工况支持和控制器观测，先 Uniform 对比 tilt，再测 adaptive β；若加入尺度输入，单独对照。报告额外探测交互和总时间。
3. **CLF**：LQR 候选（可用时）/学习 V；无约束/软罚/显式支持；同 V 下 policy 对比 MPPI。分清预测下降、真实下降和域内条件。
4. **联合**：同检查点 frozen/updated z × 有/无 CLF，用相同变化时刻和初始条件检查“模型更新是否使约束判断及恢复同时改善”。TILT 用全闭环性能重新选择薄弱工况，不能只挑模型差的工况当作性能差。

以上内容是已阅读的原文与明确适配的对应；后续若提供不同正式版本，以实际原文逐式比较后更新，不隐去版本差异。
