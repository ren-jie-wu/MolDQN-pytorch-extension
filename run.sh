#!/bin/bash
#SBATCH -J MolDQN-pytorch
#SBATCH -p serial_requeue
#SBATCH -c 1             
#SBATCH -t 0-15:00       
#SBATCH --mem=32000      
#SBATCH -o log_%j.out    
#SBATCH -e log_%j.err    

############################################################################
## BEFORE RUNNING, CHECK hyp.py TO ENSURE THE HYPERPARAMETERS ARE CORRECT ##
############################################################################

module load python
mamba activate 7920
cd /n/home04/rwu/workplace/7920project/MolDQN-pytorch
export PYTHONWARNINGS="ignore::FutureWarning"

mv Results/runs/*_* Results/runs/archived/

# run 5 experiments
for i in {1..5}; do
    echo "Time: $(date)   Experiment: $i"
    python main.py
done

python eval.py