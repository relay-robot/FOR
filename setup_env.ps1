# Builds the Python environment for lekiwi_dock in .venv (needs uv: https://docs.astral.sh/uv/).
# Run once from this folder:  powershell -ExecutionPolicy Bypass -File setup_env.ps1
$ErrorActionPreference = "Stop"
$lerobot = "lerobot[feetech] @ git+https://github.com/huggingface/lerobot.git@1bc0bdfb20ad4f4f76dc8a68a0e0746d54f50de9"
uv venv --python 3.12 .venv
uv pip install --python .venv $lerobot
# LeRobot installs the window-less OpenCV build. The dock window needs the normal one.
uv pip uninstall --python .venv opencv-python-headless
uv pip install --python .venv --reinstall-package opencv-python "opencv-python==4.13.*"
.venv\Scripts\python -c "import cv2, lerobot; print('opencv', cv2.__version__, 'lerobot', lerobot.__version__)"
