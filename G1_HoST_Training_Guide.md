# Unitree G1 跌倒起立 (HoST) 训练方案与算法原理全解析

## 1. 任务概述 (Overview)
本任务 (`Isaac-Stand-G1-v0`) 旨在训练 Unitree G1 人形机器人在任意跌倒姿态（仰面、俯卧、侧躺、坐姿等）下，能够自主探索出利用四肢撑地、翻身并最终稳定直立的控制策略。这在强化学习中被称为 **HoST (Humanoid Standing Training)**。

对于初级强化学习（RL）工程师而言，这是一个经典的**高难度、长视野（Long-horizon）、稀疏奖励**任务。经过多轮调优，本方案彻底解决了模型陷入“局部最优（倒立作弊、躺平不挨骂）”、“动作僵化（PD过硬）”以及“底层多线程崩溃”的问题。

---

## 2. HoST 算法逻辑与训练架构原理

### 2.1 强化学习架构图 (Architecture Diagram)

以下是 G1 机器人 HoST 任务在 Isaac Lab 中的闭环控制与强化学习训练架构图：

```mermaid
graph TD
    subgraph Environment [Isaac Sim / Isaac Lab Environment]
        direction TB
        Physics[物理引擎 PhysX<br>模拟重力/碰撞/关节动力学]
        Sensors[传感器<br>IMU / 关节编码器 / 接触力]
        StateGen[状态生成器<br>Domain Randomization]
    end

    subgraph RL_Agent [RSL_RL PPO Agent]
        direction TB
        Actor[Actor Network<br>策略网络: 决定动作]
        Critic[Critic Network<br>价值网络: 评估状态]
    end

    subgraph Reward_System [Reward Shaping Module]
        direction TB
        Carrots[核心目标<br>Base Height / Orientation]
        Guides[形态约束<br>Shank / Joint Deviation]
        Smoothers[稳定约束<br>Action Rate / Feet Stumble]
    end

    %% Data Flow
    StateGen -- 1. Reset: 全向随机/跌倒姿态 --> Physics
    Physics -- 物理模拟 --> Sensors
    Sensors -- 2. Observation: 关节状态/IMU姿态 --> Actor
    Sensors -- 2. Observation --> Critic
    
    Actor -- 3. Action: 关节目标角度偏移 --> PD_Control[PD 控制器<br>软化 Stiffness]
    PD_Control -- 转化为力矩 (Torques) --> Physics
    
    Sensors -.-> Reward_System
    Reward_System -. 4. 计算综合 Reward .-> Critic
    Critic -. 5. 计算 Advantage 更新策略 .-> Actor

    classDef env fill:#e3f2fd,stroke:#3182bd,stroke-width:2px;
    classDef agent fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef reward fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef control fill:#fce4ec,stroke:#c2185b,stroke-width:2px;

    class Environment env;
    class RL_Agent agent;
    class Reward_System reward;
    class PD_Control control;
```

### 2.2 强化学习基本框架
HoST 任务被建模为一个**马尔可夫决策过程 (MDP)**。
*   **状态/观测空间 (Observation Space)**：机器人的“感官”。包括各个关节的角度（`dof_pos`）、角速度（`dof_vel`）、IMU传感器读取的躯干姿态（重力投影）、接触力传感器（脚底是否踩实）以及上一帧的动作。
*   **动作空间 (Action Space)**：神经网络的输出。在这里，网络输出的是所有 29 个自由度（DOF）的**目标关节角度偏差 (Position Targets)**，底层通过 PD 控制器将这些偏差转化为实际的电机力矩（Torques）。
*   **算法选择**：使用 **PPO (Proximal Policy Optimization)** 算法。PPO 包含一个 Actor（策略网络，决定怎么动）和一个 Critic（价值网络，评价当前姿势离站起来还有多远）。

### 2.2 为什么 HoST 这么难？
因为这是一个**探索空间极其庞大**的任务。机器人在地上瞎扑腾的姿势有几百万种，但能成功站起来的路径只有几条。如果不加干预，它极容易掉进“局部最优”的陷阱：
*   *陷阱 A*：为了不被扣“乱动”的分，干脆趴在地上装死。
*   *陷阱 B*：为了拿到“腰部抬高”的奖励，学会了用头顶着地“倒立”。
*   *陷阱 C*：为了拿到“站立”瞬间的奖励，像弹簧一样蹦起来，然后立刻狠狠摔碎。

因此，我们需要通过**初始姿态随机化**和**精心设计的奖励函数 (Reward Shaping)** 来引导它。

---

## 3. 状态空间与初始姿态随机化策略 (Initial State Randomization)

在 RL 中，如果每次都让机器人以标准的“脸朝下”姿势趴着开始训练，网络就会“背板”（过拟合），它只会生成一段固定的开环动作序列，一旦在真机上稍微被推歪一点，它就不知道怎么站了。

为此，我们使用了**状态空间多样性初始化（Domain Randomization）**，让它“见多识广”：

### 3.1 基座全向随机 (`reset_base`)
```python
"pose_range": {"yaw": (-3.14, 3.14), "pitch": (-3.14, 3.14), "roll": (-3.14, 3.14)}
```
*   **逻辑**：每次回合开始（环境重置）时，机器人的基座姿态在三维空间中 $360^\circ$ 完全随机。
*   **意义**：迫使神经网络学习一个真正的**闭环反馈策略**——“无论我现在是仰面朝天还是侧躺，我都要先根据 IMU 知道我的姿态，然后决定下一步该怎么翻身”。

### 3.2 关节大范围随机 (`reset_robot_joints`)
```python
"position_range": (-1.5, 1.5) # 弧度偏移
```
*   **逻辑**：给所有的关节（手臂、腿部）加上巨大的初始随机偏移量。
*   **意义**：模拟现实中跌倒时的各种惨状（比如手被压在身下、腿劈叉了、蜷缩成一团）。这让模型学会如何从死锁状态中“解开”四肢，去寻找撑地点。

### 3.3 高空掉落初始化
将初始高度 (`fall_height`) 设定为 `0.6m`。如果直接在地面生成扭曲的关节，很容易穿模导致物理引擎爆炸（NaN）。从空中掉落可以让物理引擎在它落地时自然结算碰撞，形成最真实的跌倒初态。

---

## 4. 奖励函数设计详解 (Reward Design)

这是整个 HoST 的灵魂。我们采用“胡萝卜加大棒”的策略（代码位于 `rewards.py` 和 `stand_env_cfg.py`）：

### 4.1 🎯 核心驱动奖励 (The "Carrots" - 终极目标)
这是指引大方向的奖励，权重极大。
*   **`target_base_height` (权重: +30.0)**
    *   **数学逻辑**：`exp(-square(base_height - 0.75) / 0.1)`
    *   **解释**：鼓励骨盆（Base）高度达到 `0.75m`（正常站立腰高）。越高奖励越大。
*   **`target_orientation` (权重: +20.0)**
    *   **数学逻辑**：`exp(-5.0 * square(1.0 - torso_up_z))`
    *   **解释**：鼓励躯干 Z 轴严格垂直向上（`torso_up_z = 1.0`）。
    *   **避坑指南**：绝对不能用 `square(torso_up_z)`！因为倒立时 `z = -1.0`，平方后也是 1.0，会导致机器人疯狂学习“铁头功”倒立作弊。必须用单调指数函数严厉惩罚负值。
*   **`style_ground_parallel` (权重: +2.0)**
    *   **解释**：早期辅助奖励。鼓励在刚落地不知所措时，先将躯干翻转成平趴或平躺（Z轴平行地面），这比斜着侧躺更容易发力。

### 4.2 🛡️ 动作形态约束 (The "Guides" - 教你怎么像人)
防止机器人做出非人类的诡异姿势（权重适中，以不阻碍探索为前提）。
*   **`style_waist/knee/hip_deviation` (权重: -0.5)**
    *   **解释**：惩罚关节严重偏离自然角度。**注意**：在起立任务中权重不能给太高（原本是 -10.0），因为起立必然需要极度弯腰和蜷腿，过早严厉惩罚会扼杀探索，让它“躺平装死”。
*   **`style_shank_orientation` (权重: +2.0)**
    *   **解释**：鼓励小腿垂直于重力方向。因为双足机器人在成功站立后，小腿一定是垂直于地面的。
*   **`target_upper_dof_pos` (权重: -0.5)**
    *   **解释**：惩罚上半身关节偏离0度。鼓励机器人在撑地站起来之后，乖乖把双手放下垂在两侧，而不是像僵尸一样一直高举着手。
*   **`left_right_asymmetry` (权重: -1.0)**
    *   **解释**：左右对称惩罚。人类通常双手双脚对称发力起立，惩罚单侧过度发力导致的不平衡。

### 4.3 ⚖️ 稳定性与平滑性约束 (The "Smoothers" - 防止抽搐)
保证策略能部署到真机（Sim2Real）的关键。
*   **`regu_action_rate` (权重: -0.05)**
    *   **解释**：加大对相邻帧动作剧烈变化的惩罚。**这是防止机器人在地上高频抽搐的最关键惩罚**。抽搐会损坏真机电机。
*   **`style_feet_stumble` (权重: -2.0)**
    *   **解释**：脚步绊倒/乱蹭惩罚。如果脚部在极低的高度（贴地）还在高速滑动，就会扣分。鼓励“要动就抬脚，不动就踩稳”。
*   **`lin_vel_z_l2` / `ang_vel_xy_l2` (权重: -0.1)**
    *   **解释**：消除晃动。惩罚重心上下乱跳和身体的摇晃，让它站起来之后能像木桩一样稳住。

---

## 5. 终止条件与底层控制 (Terminations & Control)

### 5.1 终止条件 (Episode Length & Dones)
*   **移除成功终止 (`standing_up = None`)**：取消了“一旦站起就结束回合”的设定。如果站起来就结束，模型会认为“站起来意味着失去未来所有的生存奖励”。取消后，机器人明白：**保持站立才能源源不断地白嫖高分**。
*   **缩短超时时间 (`episode_length_s = 12.0`)**：从 30s 缩短至 12s。如果在地上挣扎了 12 秒还没爬起来，大概率是卡在物理死角了。立刻重置（Reset），极大提高有效数据的采样率。

### 5.2 PD 控制器参数柔化 (Sim2Real)
在 `unitree.py` 中，如果关节刚度（Stiffness）太高，机器人在地上会像一块钢板一样无法翻身。必须软化参数使其能够做出柔性撑地动作：
*   **腰部 (Waist)**：Stiffness 从死硬的 `5000.0` 降至 `100.0`，允许弯腰借力。
*   **手臂 (Arms)**：Stiffness 从 `3000.0` 降至 `40.0`，使双臂可以灵活挥动和撑地。
*   **腿部 (Legs)**：髋/膝关节 Stiffness 从 `[100, 200]` 下调至 `[60, 100]`。

---

## 6. 环境底层崩溃修复 (MKL / Numpy Crash Fix)
在 4096 大规模并行训练时，极易触发 `mkl_intel_thread.2.dll!mkl_serv_free` 内存越界崩溃（静默闪退）。这是由于 Intel MKL 和 PyTorch底层的 OpenMP 发生了多线程抢占冲突。
在所有启动脚本（`.ps1`）中，已强制加入以下环境变量，将 CPU 端的矩阵数学库锁死为单线程（因为计算主力在 GPU）：
```powershell
$env:MKL_THREADING_LAYER = "sequential"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
```

---

## 7. 启动与复现指南

所有相关的运行脚本均存放在 `E:\Robot\IsaacLab` 目录下。

### 7.1 全新开始无头训练 (Start Headless Training)
使用 4096 个并行环境进行全速训练，目标 30,000 次迭代。
*   **执行**: 在 PowerShell 中运行 `.\run_g1_host_headless.ps1`

### 7.2 恢复断点训练 (Resume Training)
如果训练中断，或者想在已有模型基础上继续训练。它会自动读取 `logs/rsl_rl/g1_flat/` 下最新的 checkpoint 继续训练。
*   **执行**: 在 PowerShell 中运行 `.\resume_g1_host_headless.ps1`

### 7.3 结果验证与播放 (Play Results in GUI)
想查看当前训练进度下机器人的实际表现（弹窗显示实时渲染）。
*   **执行**: 在 PowerShell 中运行 `.\play_g1_host_gui.ps1`

---
> **💡 训练预期阶段观察指南**：
> 对于初学者，请不要在训练刚开始时就认为算法失败了。强化学习需要时间“顿悟”：
> *   **0 - 2,000 Iterations**: 在地上随机抽搐、乱蹬，偶尔能翻个身。Mean Reward 在负数或低分（如 100 左右）徘徊，处于**局部最优陷阱期**。
> *   **3,000 - 5,000 Iterations**: 探索噪声（Action Noise）偶然发现了手撑地或屈膝能抬高重心的甜头，Reward 曲线开始**陡峭飙升**，机器人能够半蹲/跪姿。
> *   **10,000 - 30,000 Iterations**: 策略完全收敛。动作逐渐平滑，能够从任意极限姿态快速翻身，双脚踩实地面，躯干直立并像真人一样保持平衡。
