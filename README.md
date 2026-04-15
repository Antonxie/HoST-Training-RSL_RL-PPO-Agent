# HoST-Training-RSL_RL-PPO-Agent

This repository contains the reinforcement learning configurations, reward shaping logic, and training scripts for the **Unitree G1 Humanoid Robot** to perform **HoST (Humanoid Standing Training)** from arbitrary fall postures using **Isaac Lab** and the **RSL_RL** PPO Agent.

## 🚀 Overview

Training a humanoid robot to recover from a fall and stand up stably is a classic **high-difficulty, long-horizon, sparse-reward** task. Without proper intervention, reinforcement learning models easily fall into local optima (e.g., doing a "headstand" to cheat the height reward, or lying flat to avoid joint deviation penalties).

This project provides a fully tuned and robust training pipeline that solves these issues through:
1.  **Domain Randomization (Initial State Randomization)**: The robot is initialized falling from the air with fully randomized base orientations ($[-180^\circ, 180^\circ]$ for roll, pitch, and yaw) and massive joint offsets to simulate realistic and extreme fall postures (e.g., sprawling, sitting, curled up).
2.  **Anti-Exploit Reward Shaping**: Carefully crafted reward functions that use monotonic exponential penalties to strictly enforce upright torso orientation, preventing the classic "headstand cheat".
3.  **Sim2Real Considerations**: Softened PD controller parameters (stiffness/damping) for the waist and arms to allow flexible ground-pushing, along with action rate penalties to prevent high-frequency twitching that could damage physical motors.

---

## 📂 Repository Structure

*   `G1_HoST_Training_Guide.md`: **[Highly Recommended]** A comprehensive, step-by-step tutorial explaining the algorithmic logic, MDP formulation, detailed reward functions, and how to avoid common RL pitfalls.
*   `config/stand_env_cfg.py`: The core environment configuration file containing the Domain Randomization events, termination conditions, and the complete Reward shaping setup.
*   `mdp/rewards.py`: Custom PyTorch reward functions used by the environment, including the anti-cheat orientation evaluation.
*   `robots/unitree.py`: Modified robot asset configuration with softened PD controller stiffness for Sim2Real transfer.
*   `scripts/`: PowerShell scripts for launching headless training, resuming from checkpoints, and playing back trained policies with GUI.

---

## 🛠️ Key Algorithm Features

### 1. Initial State Randomization
To prevent the policy from overfitting to a specific fall posture (like face-down), the environment utilizes:
*   **Base Randomization**: $360^\circ$ random rotations in all axes.
*   **Joint Randomization**: Large offset noise added to all 29 DOFs to simulate tangled limbs.

### 2. Reward Shaping Strategy ("Carrots & Sticks")
*   **🎯 Carrots (Core Drives)**: 
    *   `target_base_height` (+30.0): Encourages lifting the pelvis to $0.75m$.
    *   `target_orientation` (+20.0): Exponential penalty for non-upright Z-axis to prevent headstands.
*   **🛡️ Guides (Posture Constraints)**: 
    *   Weakened penalties for `waist/knee deviation` (-0.5) to allow necessary bending during the stand-up phase.
    *   Encourages vertical `shank_orientation` (+2.0).
*   **⚖️ Smoothers (Stability)**: 
    *   `regu_action_rate` (-0.05): Heavily penalizes jerky, high-frequency actions to protect real-world motors.
    *   Disabled all movement velocity commands (set to $0.0$) to focus purely on standing.

### 3. Termination Adjustments
*   **No "Success" Termination**: The episode does *not* terminate when the robot successfully stands up. This teaches the agent that maintaining the standing posture yields continuous high rewards.
*   **Shortened Timeout**: Episode length is reduced to 12s. If the robot is stuck in a physical deadlock, it resets quickly to improve data sampling efficiency.

---

## ⚙️ Environment Setup & Crash Fixes

When running large-scale parallel environments (e.g., 4096 envs), you might encounter silent crashes related to `mkl_serv_free` due to Intel MKL and OpenMP multi-threading conflicts. 
All provided `.ps1` scripts include the necessary environment variable locks to force single-threaded execution on the CPU (offloading math to the GPU):
```powershell
$env:MKL_THREADING_LAYER = "sequential"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
```

---

## 🏃 How to Run

1. **Start Headless Training** (4096 envs, 30k iterations):
   ```powershell
   .\scripts\run_g1_host_headless.ps1
   ```
2. **Resume Training** from latest checkpoint:
   ```powershell
   .\scripts\resume_g1_host_headless.ps1
   ```
3. **Play / Evaluate** trained policy in GUI:
   ```powershell
   .\scripts\play_g1_host_gui.ps1
   ```

*Note: You must have Isaac Lab installed and the `env_isaaclab` conda environment activated.*

---

## 📈 Expected Training Progression

*   **0 - 2,000 Iterations**: The robot twitches randomly on the ground. Mean reward is low or negative. This is the normal exploration phase.
*   **3,000 - 5,000 Iterations**: Action noise discovers how to push against the ground. The reward curve spikes steeply as it learns to transition into a kneeling or half-squat pose.
*   **10,000 - 30,000 Iterations**: The policy converges. The robot smoothly untangles its limbs from any random initial posture, pushes up, and balances in a stable, upright stance.
