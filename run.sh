mkdir -p logs

for CFG in Tuebingen SIM SIM-c SIM-ln SIM-G CE-Cha CE-Multi CE-Net AN AN-s LS LS-s MN-U; do
    python exps/run.py --cfg $CFG --exp_type run --run_name all --method COMIC --n_jobs 25 >> logs/$CFG.log 2>&1 &;
done