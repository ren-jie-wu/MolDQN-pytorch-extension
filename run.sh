#!/bin/bash
#SBATCH -J MolDQN-pytorch
#SBATCH -p serial_requeue
#SBATCH -c 1             
#SBATCH -t 0-8:00       
#SBATCH --mem=16000      
#SBATCH -o log_%j.out    
#SBATCH -e log_%j.err    

############################################################################
## BEFORE RUNNING, CHECK hyp.py TO ENSURE THE HYPERPARAMETERS ARE CORRECT ##
############################################################################

module load python
mamba activate 7920
cd /n/home04/rwu/workspace/7920project/MolDQN-pytorch
export PYTHONWARNINGS="ignore::FutureWarning"

mkdir -p Results/runs/archived/
mv Results/runs/*_* Results/runs/archived/ 2>/dev/null # clear old runs


# # STAGE 1: DQN vs PPO with fixed and similar hyperparameters
# unset ITERATIONS
# unset BATCH_SIZE
# unset PPO_EPISODES_PER_ROLLOUT
# unset PPO_EPOCHS
# unset PPO_LEARNING_RATE
# mv Results/runs/* Results/runs/archived/ 2>/dev/null
# for i in {1..5}; do
#     echo "Time: $(date)   Experiment: DQN_$i"
#     python main.py
# done
# mkdir -p Results/plots/DQNvsPPO/DQN/
# python eval.py --plots_root Results/plots/DQNvsPPO/DQN
# mkdir -p Results/runs/archived/DQNvsPPO/DQN/
# mv Results/runs/* Results/runs/archived/DQNvsPPO/DQN/


# for i in {1..5}; do
#     echo "Time: $(date)   Experiment: PPO_$i"
#     python main_ppo.py
# done
# mkdir -p Results/plots/DQNvsPPO/PPO/
# python eval.py --plots_root Results/plots/DQNvsPPO/PPO
# mkdir -p Results/runs/archived/DQNvsPPO/PPO/
# mv Results/runs/* Results/runs/archived/DQNvsPPO/PPO/

# # STAGE 2: PPO with different hyperparameters
# # experiment 1
# for eps_per_rollout in 25 50; do
#     for epochs in 2 4; do
#         run_name="PPO_eps_per_rollout_${eps_per_rollout}_epochs_${epochs}"
#         echo "Time: $(date)   Experiment: $run_name"
#         ITERATIONS=5000 \
#         PPO_EPISODES_PER_ROLLOUT=${eps_per_rollout} \
#         PPO_EPOCHS=${epochs} \
#         python main_ppo.py
#     done
# done

# # experiment 2
# for lr in 0.00005 0.0001 0.0003; do
#     run_name="PPO_lr_${lr}"
#     echo "Time: $(date)   Experiment: $run_name"
#     ITERATIONS=5000 \
#     PPO_EPISODES_PER_ROLLOUT=25 \
#     PPO_EPOCHS=4 \
#     PPO_LEARNING_RATE=${lr} \
#     python main_ppo.py
# done

# # STAGE 3: PPO with fine-tuned hyperparameters
# unset ITERATIONS
# unset BATCH_SIZE
# unset PPO_EPISODES_PER_ROLLOUT
# unset PPO_EPOCHS
# unset PPO_LEARNING_RATE
# mv Results/runs/* Results/runs/archived/ 2>/dev/null
# for i in {1..5}; do
#     echo "Time: $(date)   Experiment: PPO_fine_tuned_$i"
#     ITERATIONS=5000 \
#     PPO_EPISODES_PER_ROLLOUT=25 \
#     PPO_EPOCHS=4 \
#     PPO_LEARNING_RATE=0.0003 \
#     python main_ppo.py
# done
# mkdir -p Results/plots/DQNvsPPO/PPO_fine_tuned/
# python eval.py --plots_root Results/plots/DQNvsPPO/PPO_fine_tuned
# mkdir -p Results/runs/archived/DQNvsPPO/PPO_fine_tuned/
# mv Results/runs/* Results/runs/archived/DQNvsPPO/PPO_fine_tuned/

# STAGE 4: DQN vs PPO with fine-tuned hyperparameters and longer training time
unset ITERATIONS
unset BATCH_SIZE
unset PPO_EPISODES_PER_ROLLOUT
unset PPO_EPOCHS
unset PPO_LEARNING_RATE
mv Results/runs/* Results/runs/archived/ 2>/dev/null
for i in {1..5}; do
    echo "Time: $(date)   Experiment: PPO_long_$i"
    ITERATIONS=20000 \
    PPO_EPISODES_PER_ROLLOUT=25 \
    PPO_EPOCHS=4 \
    PPO_LEARNING_RATE=0.0003 \
    python main_ppo.py
done
mkdir -p Results/plots/DQNvsPPO_long/PPO/
python eval.py --plots_root Results/plots/DQNvsPPO_long/PPO
mkdir -p Results/runs/archived/DQNvsPPO_long/PPO/
mv Results/runs/* Results/runs/archived/DQNvsPPO_long/PPO/

for i in {1..5}; do
    echo "Time: $(date)   Experiment: DQN_long_$i"
    ITERATIONS=20000 \
    python main.py
done
mkdir -p Results/plots/DQNvsPPO_long/DQN/
python eval.py --plots_root Results/plots/DQNvsPPO_long/DQN
mkdir -p Results/runs/archived/DQNvsPPO_long/DQN/
mv Results/runs/* Results/runs/archived/DQNvsPPO_long/DQN/