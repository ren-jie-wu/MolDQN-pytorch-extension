mamba create -n 7920 python=3.7
mamba activate 7920
# baselines requires tensorflow<=1.14, so fix it first
pip install tensorflow==1.14
pip install "git+https://github.com/openai/baselines.git"
mamba install rdkit
pip install torch
