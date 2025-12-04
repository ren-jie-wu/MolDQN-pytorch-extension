#!/bin/bash
#SBATCH -J MolDQN-pytorch
#SBATCH -p serial_requeue
#SBATCH -c 1             
#SBATCH -t 0-4:00       
#SBATCH --mem=16000      
#SBATCH -o log_%j.out    
#SBATCH -e log_%j.err    

############################################################################
## BEFORE RUNNING, CHECK hyp.py TO ENSURE THE HYPERPARAMETERS ARE CORRECT ##
############################################################################

module load python
mamba activate 7920
cd /n/home04/rwu/workplace/7920project/MolDQN-pytorch
export PYTHONWARNINGS="ignore::FutureWarning"

mkdir -p Results/runs/archived/
mv Results/runs/*_* Results/runs/archived/

# run repetitions
for i in {1..4}; do
    echo "Time: $(date)   Experiment: $i"
    python main.py
done

python eval.py --plots_root Results/plots/DQN

mkdir -p Results/runs/archived/DQN
mv Results/runs/* Results/runs/archived/DQN/

for i in {1..4}; do
    echo "Time: $(date)   Experiment: $i"
    python main_ppo.py
done

python eval.py --plots_root Results/plots/PPO

mkdir -p Results/runs/archived/PPO
mv Results/runs/* Results/runs/archived/PPO/