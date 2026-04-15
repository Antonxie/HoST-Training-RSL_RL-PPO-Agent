$env:ACCEPT_EULA = "Yes"
$env:OMNI_KIT_ACCEPT_EULA = "y"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# Disable Trae Sandbox for this execution
$env:TRAE_SANDBOX_DISABLE = "1"
$env:TRAE_SANDBOX_DISABLE_STRICT = "1"

# Force current directory to IsaacLab
Set-Location "E:\Robot\IsaacLab"

Write-Host "Starting REAL headless training with 4096 environments..."
Write-Host "This will run for 30000 iterations and take significant time."
& "C:\Users\MechX\miniconda3\envs\env_isaaclab\python.exe" "E:\Robot\IsaacLab\scripts\reinforcement_learning\rsl_rl\train.py" "--task=Isaac-Stand-G1-v0" "--headless" "--num_envs=4096" "--max_iterations=30000"