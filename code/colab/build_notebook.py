"""Builds rq2_open_model.ipynb: RQ2 with an open model fine-tuned by LoRA on a free Colab GPU.

OpenAI closed self-serve fine-tuning to this account (403, "winding down the
fine-tuning platform"), so the fine-tuned systems of RQ2 use an open model instead.
Run: python build_notebook.py  -> rq2_open_model.ipynb (upload it to Colab).
"""
import json
from pathlib import Path

MD, CODE = "markdown", "code"
cells = [
(MD, """# RQ2 — open model: base, RAG, fine-tuned (LoRA), fine-tuned + RAG

**Runtime → Change runtime type → T4 GPU**, then *Run all*.

Upload `rq2_inputs.zip` (made by `09_pack_colab.py` on the laptop) when asked. Progress is saved
to Google Drive (`MyDrive/ndi_rq2/`) after every batch, so if Colab disconnects just run all again:
finished work is skipped.

At the end, download `rq2_open_outputs.zip` and unzip it into `code/results/rq2/` on the laptop."""),
(CODE, """!pip -q install -U "transformers>=4.45" "peft>=0.13" accelerate
import os, json, re, zipfile, time, torch
from google.colab import drive, files
drive.mount('/content/drive')
WORK = '/content/drive/MyDrive/ndi_rq2'
os.makedirs(WORK, exist_ok=True)
print(torch.cuda.get_device_name(0))"""),
(CODE, """# Inputs: questions, fold files, RAG contexts (upload once; kept on Drive)
if not os.path.exists(f'{WORK}/inputs/questions.json'):
    up = files.upload()
    zipfile.ZipFile(list(up)[0]).extractall(f'{WORK}/inputs')
IN = f'{WORK}/inputs'
questions = json.load(open(f'{IN}/questions.json', encoding='utf-8'))
contexts = json.load(open(f'{IN}/rq2_contexts.json', encoding='utf-8'))['contexts']
prompts = json.load(open(f'{IN}/prompts.json', encoding='utf-8'))
by_id = {q['id']: q for q in questions}
pool = [q for q in questions if q['split'] == 'train_pool']
test = [q for q in questions if q['split'] == 'test']
print(len(questions), 'questions;', len(pool), 'pool;', len(test), 'test')"""),
(CODE, """MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'
TAG = re.sub(r'[^A-Za-z0-9.-]', '_', MODEL_ID)        # same file naming as 08_rq2.py
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = 'left'

def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map='cuda')

def msgs(system, q):
    m = [{'role': 'system', 'content': prompts['system']}]
    if system in ('rag', 'ftrag'):
        ctx = '\\n\\n'.join(f'[{i+1}] {t}' for i, t in enumerate(contexts[q['id']]['texts']))
        m.append({'role': 'user', 'content': f"{prompts['rag_instruction']}\\n\\n{ctx}\\n\\nالسؤال: {q['query']}"})
    else:
        m.append({'role': 'user', 'content': q['query']})
    return m

def out_path(system):
    return f'{WORK}/gen_{system}_{TAG}.json'

@torch.no_grad()
def generate(model, system, qs, batch=8):
    path = out_path(system)
    done = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    todo = [q for q in qs if q['id'] not in done]
    b = 4 if system in ('rag', 'ftrag') else batch
    for i in range(0, len(todo), b):
        part = todo[i:i+b]
        texts = [tok.apply_chat_template(msgs(system, q), tokenize=False, add_generation_prompt=True) for q in part]
        enc = tok(texts, return_tensors='pt', padding=True).to('cuda')
        out = model.generate(**enc, max_new_tokens=300, do_sample=False, pad_token_id=tok.eos_token_id)
        for q, o in zip(part, out):
            done[q['id']] = {'answer': tok.decode(o[enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()}
        json.dump(done, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        print(f'{system}: {len(done)} answers', end='\\r')
    print(f'{system}: {len(done)} answers saved')"""),
(MD, """## 1. Base open model, without and with RAG (all 592 questions)"""),
(CODE, """model = load_base()
generate(model, 'base', pool + test)
generate(model, 'rag', pool + test)
del model; torch.cuda.empty_cache()"""),
(MD, """## 2. LoRA fine-tuning: one model per fold (answers its validation fold), then one on the whole pool (answers the test set)

Same hyperparameters for every run: LoRA r=16, alpha=32, dropout 0.05 on all attention and MLP
projections; 3 epochs; learning rate 2e-4; effective batch 16 (2 x 8 gradient accumulation, to fit a T4); 4 warm-up steps (~5% of the ~72 steps per fold); loss on the answer tokens only."""),
(CODE, """from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments
EPOCHS, LR = 3, 2e-4

class FTData(torch.utils.data.Dataset):
    def __init__(self, path):
        self.items = []
        tok.padding_side = 'right'
        for line in open(path, encoding='utf-8'):
            m = json.loads(line)['messages']
            prompt = tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True)
            p_ids = tok(prompt, add_special_tokens=False)['input_ids']
            a_ids = tok(m[-1]['content'] + tok.eos_token, add_special_tokens=False)['input_ids']
            ids = (p_ids + a_ids)[:1024]
            labels = ([-100] * len(p_ids) + a_ids)[:1024]       # loss on the answer only
            self.items.append((ids, labels))
        tok.padding_side = 'left'
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate(batch):
    n = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id); lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for j, (x, y) in enumerate(batch):
        ids[j, :len(x)] = torch.tensor(x); lab[j, :len(y)] = torch.tensor(y); att[j, :len(x)] = 1
    return {'input_ids': ids, 'labels': lab, 'attention_mask': att}

def finetune(train_file, name):
    model = load_base()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()           # LoRA weights in fp32 for stable fp16 training
    args = TrainingArguments(output_dir=f'/content/ckpt_{name}', num_train_epochs=EPOCHS, learning_rate=LR,
        per_device_train_batch_size=2, gradient_accumulation_steps=8, fp16=True, logging_steps=5,
        save_strategy='no', report_to=[], lr_scheduler_type='cosine', warmup_steps=4, seed=42)
    Trainer(model=model, args=args, train_dataset=FTData(train_file), data_collator=collate).train()
    model = model.merge_and_unload(); model.half(); model.eval()
    return model

def need(system, qs):
    path = out_path(system)
    done = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    return any(q['id'] not in done for q in qs)

runs = [(f'fold{k}', f'{IN}/ft/fold{k}_train.jsonl', [q for q in pool if q['fold'] == k]) for k in range(1, 6)]
runs.append(('full', f'{IN}/ft/full_train.jsonl', test))
for name, train_file, eval_qs in runs:
    if not (need('ft', eval_qs) or need('ftrag', eval_qs)):
        print(name, 'already done'); continue
    t = time.time(); model = finetune(train_file, name)
    generate(model, 'ft', eval_qs)
    generate(model, 'ftrag', eval_qs)
    del model; torch.cuda.empty_cache()
    print(f'{name} finished in {(time.time()-t)/60:.1f} min')"""),
(MD, """## 3. Download the answers"""),
(CODE, """z = '/content/rq2_open_outputs.zip'
with zipfile.ZipFile(z, 'w') as f:
    for s in ('base', 'rag', 'ft', 'ftrag'):
        if os.path.exists(out_path(s)):
            f.write(out_path(s), os.path.basename(out_path(s)))
            print(s, len(json.load(open(out_path(s), encoding='utf-8'))))
files.download(z)"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                 **({"outputs": [], "execution_count": None} if t == CODE else {})} for t, s in cells]}
out = Path(__file__).with_name("rq2_open_model.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
