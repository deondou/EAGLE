#!/bin/bash

MODEL="qwen72"
TASK="triviaqa"  
SPLIT="test" 
MODELS_DIR="/data1/user/lm"          
OUTPUT_DIR="/data1/user/calibration" 

python src/generation/generation.py \
    --model $MODEL \
    --task $TASK \
    --dataset_split $SPLIT \
    --models_dir $MODELS_DIR \
    --output_dir $OUTPUT_DIR \
    --temperature 0.0 \
    --top_p 1.0 \
    --max_tokens 1024 \
    --batch_size 8

python src/self_eval/self_eval.py \
    --model $MODEL \
    --task $TASK \
    --dataset_split $SPLIT \
    --model_dir $MODELS_DIR \
    --output_dir $OUTPUT_DIR \
    --temperature 1.0 \
    --top_p 1.0 \
    --max_tokens 1024


python src/calibration/calibration.py \
    --model $MODEL \
    --task $TASK \
    --dataset_split $SPLIT \
    --models_dir $MODELS_DIR \
    --output_dir $OUTPUT_DIR
