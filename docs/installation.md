# Installation Instruction
```bash
# Install system deps
sudo apt update
sudo apt install git python3-venv libegl1 libgl1 -y

# Create python .venv
python3 -m venv .venv
# Activate python .venv
. .venv/bin/activate
pip install -r requirements.txt

# Check setup
python utils/check_setup.py
```