# NSE sequential editing experiments

Use the NSE repository environment and run the commands below from the repository root. Set `MODEL_PATH` to a local model snapshot. The runner uses the editing algorithms, datasets, hyperparameter files and 100K Wikipedia statistics from the repository. Use a separate cache for each model revision.

## Key and value preparation

The preparation run in `logs/kv_8gpu/` has eight shards per dataset. Each worker processes 250 entries. Run the following commands from the repository root in Bash to prepare a new cache.

    for ds in mcf zsre
    do
      for i in {0..7}
      do
        CUDA_VISIBLE_DEVICES=$i python supplement/run_8gpu_nse.py --mode precompute_kv --model_path "$MODEL_PATH" --ds_name "$ds" --gpu_id "$i" --num_gpus 8 --limit 2000 &
      done
      wait
    done

    python supplement/summarize_kv.py > cache_summary.csv

The summary reports final vector counts and elapsed time per worker. Editing scores come from per-case files produced in a separate stage.

## Editing and scoring

Run one editing job per GPU. Choose a new experiment name for each run. For ZsRE use `--ds_name zsre` and a separate output directory.

    python supplement/run_8gpu_nse.py --mode run --alg NSE --ds_name mcf --limit 2000 --num_edits 100 --neuron_threshold 0.8 --alpha 2.5 --upper_bound 50 --model_path "$MODEL_PATH" --exp_name nse_p08_mcf
    python supplement/aggregate_cases.py results/exp_8gpu

The example uses a neuron threshold of 0.8. The runner saves the effective parameters, batch size, dataset length and fluency stride. The aggregation command reads `RESULTS_DIR/exp_8gpu/*/cases.jsonl`. Change its path if you use a custom results directory. It first averages prompts within each case, then reports metric-specific case counts, means and one standard error across cases. Scores and standard errors are scaled by 100.

The included logs in `logs/kv_8gpu/` record the eight-shard key/value cache preparation runs for CounterFact and ZsRE.
