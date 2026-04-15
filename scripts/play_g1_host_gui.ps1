$env:ACCEPT_EULA = "Yes"
$env:OMNI_KIT_ACCEPT_EULA = "y"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# Disable Trae Sandbox for this execution
$env:TRAE_SANDBOX_DISABLE = "1"
$env:TRAE_SANDBOX_DISABLE_STRICT = "1"

# Force current directory to IsaacLab
Set-Location "E:\Robot\IsaacLab"

Write-Host "Playing the latest trained G1 HoST model in GUI mode..."
& "C:\Users\MechX\miniconda3\envs\env_isaaclab\python.exe" "E:\Robot\IsaacLab\scripts\reinforcement_learning\rsl_rl\play.py" "--task=Isaac-Stand-G1-v0" "--num_envs=8"