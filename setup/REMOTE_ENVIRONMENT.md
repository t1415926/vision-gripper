# Dts remote environment

- SSH alias: ai-lab
- Host: user-PR4904W
- Project directory: /aidata/Dts/vison-arm
- Conda installation: /home/anaconda3
- Dedicated environment: /home/Dts/.conda/envs/Dts
- Private package cache used for creation: /home/Dts/.conda/pkgs
- Python: 3.11
- Scope: initial directory and environment setup. Project code, simulation dependencies, and data pipeline are not installed yet.
- This directory is not yet a Git repository.

## Remote execution

Explicitly select the working directory and environment on every invocation:

~~~bash
ssh ai-lab 'cd /aidata/Dts/vison-arm && /home/anaconda3/bin/conda run --no-capture-output -p /home/Dts/.conda/envs/Dts python --version'
~~~

Install future project dependencies only through this environment's Python. Keep code, datasets, and outputs in separate subdirectories under this project. Check project instructions and Git status before modifying existing code.

Environment creation logs and verification reports are in outputs/setup/.
