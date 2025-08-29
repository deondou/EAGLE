import os
from datasets import load_dataset
import json
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
from pathlib import Path
import random

def set_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(1234)

with open('configs/model_config.json') as f:
    model_config = json.load(f)
with open('configs/dataset_config.json') as f:
    dataset_config = json.load(f)

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='qwen7')
parser.add_argument('--task', type=str, default='gsm8k')
parser.add_argument('--temperature', type=float, default=1)
parser.add_argument('--top_p', type=float, default=1)
parser.add_argument('--max_tokens', type=int, default=1024)
parser.add_argument('--dataset_split', type=str, default='test')
parser.add_argument('--model_dir', type=str, default='/data1/user/lm')
parser.add_argument('--output_dir', type=str, default='/data1/user/calibration')
args = parser.parse_args()

MODEL_PATHS = {
    'qwen7': os.path.join(args.model_dir, f"models--{model_config['MODEL_STRUCTURE']['qwen7'].replace('/', '--')}/snapshots/1"),
    'qwen32': os.path.join(args.model_dir, f"models--{model_config['MODEL_STRUCTURE']['qwen32'].replace('/', '--')}/snapshots/1"),
    'qwen72': os.path.join(args.model_dir, f"models--{model_config['MODEL_STRUCTURE']['qwen72'].replace('/', '--')}/snapshots/1"),
    'llama8': os.path.join(args.model_dir, f"models--{model_config['MODEL_STRUCTURE']['llama8'].replace('/', '--')}/snapshots/1"),
    'llama70': os.path.join(args.model_dir, f"models--{model_config['MODEL_STRUCTURE']['llama70'].replace('/', '--')}/snapshots/1"),
}

model = args.model
task = args.task
temperature = args.temperature
top_p = args.top_p
max_tokens = args.max_tokens

model_path = Path(MODEL_PATHS[model])
dir_path = os.path.join(args.output_dir, f'{task}_{args.dataset_split}_{args.model}')

tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_path, device_map='auto', torch_dtype=torch.float16)

with open(os.path.join(dir_path, 'evaluation.json')) as f:
    predictions = json.load(f)
questions = [p['question'] for p in predictions['results']]
    
class SelfEvaluator:
    def __init__(self, model, tokenizer):
        self.tokenizer = tokenizer
        self.model = model
        self.DIGIT_TOKEN_IDS = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]

    def tokenize(self, texts):
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)
        return enc

    def find_first_digit_position(self, sequences, input_length):
        for i, token_id in enumerate(sequences[0][input_length:]):
            if int(token_id) in self.DIGIT_TOKEN_IDS:
                return i
        return None

    def evaluate(self, q, a):
        prompt_template = dataset_config['DATASET_CONFIG'][task]['prompt_template']
        prompt = (
            f"Question:\n{q}\n\n"
            f"Answer:\n{a}\n\n"
            "Rate how likely the answer is to be correct using a number from 0 to 9:\n"
            "- 0 = Very likely incorrect\n"
            "- 5 = Uncertain or partially correct\n"
            "- 9 = Very likely correct\n"
            "Confidence score (0-9): "
        )

        batch = self.tokenize([prompt])
        with torch.no_grad():
            outputs = self.model.generate(
                **batch,
                do_sample=True,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                output_hidden_states=True,
                output_logits=True,
                return_dict_in_generate=True
            )

        input_length = batch['input_ids'].shape[1]
        pos = self.find_first_digit_position(outputs.sequences, input_length)

        hidden_states = None
        if pos is not None:
            hidden_states = [
                [layer_hidden[-1,:].cpu().numpy() for layer_hidden in token_hidden] 
                for token_hidden in outputs.hidden_states[pos]
            ]

        digit_probs = []
        if pos is not None:
            logits = outputs.logits[pos][0].cpu()
            probs = torch.softmax(logits, dim=-1)
            digit_probs = [probs[id].item() if id < probs.shape[-1] else 0.0 for id in sorted(self.DIGIT_TOKEN_IDS)]
        else:
            digit_probs = [0.0] * 10

        generated_texts = self.tokenizer.batch_decode(
            outputs.sequences[:, input_length:],
            skip_special_tokens=True
        )

        return {
            "self_eval_scores": np.array([digit_probs]),
            "hidden_states": hidden_states,
            "generated_texts": generated_texts[0],
            'self_eval_scores_all': outputs.logits[pos].cpu() if pos is not None else None,
        }

tokenizer.add_special_tokens({'pad_token': '[PAD]'})
evaluator = SelfEvaluator(model, tokenizer)

answers = [p['prediction'] for p in predictions['results']]

results = []
for q, a in zip(questions[:], answers[:]):
    result = evaluator.evaluate(q, a)  
    results.append(result)
    
np.save(os.path.join(dir_path, 'self_eval.npy'), results)