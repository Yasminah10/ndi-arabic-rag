"""Builds rq2_round2.ipynb: the second Colab run for the supervisor's comments 2 and 4.

Same model, LoRA settings and decoding as rq2_open_model.ipynb. Generates, on the 575 questions that have a
location in the NDI (the 17 general questions are excluded):
  * base model:  base-tpl, rag-tpl (output template), and rag-<cfg> for the two other reranked RQ1 configurations;
  * per fold (and the full pool): one LoRA model, re-trained because the first run did not save them (this run saves the adapters), which answers
    with both prompts: ft, ftrag, ft-tpl, ftrag-tpl. Default and template answers therefore come from the same models.
Run: python build_notebook_round2.py -> rq2_round2.ipynb (upload it to Colab with a T4 GPU, then Run all).
"""
import json
from pathlib import Path

MD, CODE = "markdown", "code"
cells = [
(MD, """# RQ2, round 2 (supervisor's comments): output-template prompt and Qwen for the RQ1 answer check

**Runtime → Change runtime type → T4 GPU**, then *Run all*. Upload `rq2_inputs_round2.zip` when asked.

Progress is saved after every batch (to Google Drive if it can be mounted, otherwise to `/content`), so if Colab
disconnects, run all again: finished work is skipped. At the end, download `rq2_round2_outputs.zip`."""),
(CODE, """!pip -q install -U "transformers>=4.45" "peft>=0.13" accelerate
import os, json, re, zipfile, time, torch
from google.colab import files
try:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = '/content/drive/MyDrive/ndi_rq2_round2'
except Exception as e:
    print('Drive not mounted, saving locally:', type(e).__name__)
    WORK = '/content/ndi_rq2_round2'
os.makedirs(WORK, exist_ok=True)
print(torch.cuda.get_device_name(0), '| saving to', WORK)"""),
(CODE, """IN = f'{WORK}/inputs'
if not os.path.exists(f'{IN}/questions.json'):
    up = files.upload()
    zipfile.ZipFile(list(up)[0]).extractall(IN)
questions = json.load(open(f'{IN}/questions.json', encoding='utf-8'))
prompts = json.load(open(f'{IN}/prompts.json', encoding='utf-8'))
CTX = {'': json.load(open(f'{IN}/rq2_contexts.json', encoding='utf-8'))['contexts']}
for tag in ('adaptive_hybrid-e5_bge', 'fixed_hybrid-bgem3_bge'):
    CTX[tag] = json.load(open(f'{IN}/rq2_contexts_{tag}.json', encoding='utf-8'))['contexts']
qs575 = [q for q in questions if q['relevance']['type'] != 'excluded']
pool = [q for q in qs575 if q['split'] == 'train_pool']
test = [q for q in qs575 if q['split'] == 'test']
print(len(qs575), 'questions;', len(pool), 'pool;', len(test), 'test')"""),
(CODE, """MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'
TAG = re.sub(r'[^A-Za-z0-9.-]', '_', MODEL_ID)
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = 'left'

def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map='cuda')

# a run name is <system>[-<config>][-tpl], as in 08_rq2.py
def parse(name):
    system = name.split('-')[0]
    template = name.endswith('-tpl')
    cfg = name[len(system) + 1:].removesuffix('-tpl').strip('-') if '-' in name else ''
    cfg = '' if cfg == 'tpl' else cfg
    return system, cfg, template

def msgs(name, q):
    system, cfg, template = parse(name)
    sys_prompt = prompts['system'] + ('\\n\\n' + prompts['template'] if template else '')
    m = [{'role': 'system', 'content': sys_prompt}]
    if system in ('rag', 'ftrag'):
        ctx = '\\n\\n'.join(f'[{i+1}] {t}' for i, t in enumerate(CTX[cfg][q['id']]['texts']))
        m.append({'role': 'user', 'content': f"{prompts['rag_instruction']}\\n\\n{ctx}\\n\\nالسؤال: {q['query']}"})
    else:
        m.append({'role': 'user', 'content': q['query']})
    return m

def out_path(name):
    return f'{WORK}/gen_{name}_{TAG}.json'

@torch.no_grad()
def generate(model, name, qs):
    path = out_path(name)
    done = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    todo = [q for q in qs if q['id'] not in done]
    b = 4 if parse(name)[0] in ('rag', 'ftrag') else 8
    for i in range(0, len(todo), b):
        part = todo[i:i+b]
        texts = [tok.apply_chat_template(msgs(name, q), tokenize=False, add_generation_prompt=True) for q in part]
        enc = tok(texts, return_tensors='pt', padding=True).to('cuda')
        out = model.generate(**enc, max_new_tokens=300, do_sample=False, pad_token_id=tok.eos_token_id)
        for q, o in zip(part, out):
            done[q['id']] = {'answer': tok.decode(o[enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()}
        json.dump(done, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        print(f'{name}: {len(done)} answers', end='\\r')
    print(f'{name}: {len(done)} answers saved')

def need(name, qs):
    path = out_path(name)
    done = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    return any(q['id'] not in done for q in qs)"""),
(MD, """## 1. Base model: template prompt, and RAG with the two other reranked RQ1 configurations"""),
(CODE, """BASE_RUNS = ['base-tpl', 'rag-tpl', 'rag-adaptive_hybrid-e5_bge', 'rag-fixed_hybrid-bgem3_bge']
if any(need(n, qs575) for n in BASE_RUNS):
    model = load_base()
    for n in BASE_RUNS:
        generate(model, n, qs575)
    del model; torch.cuda.empty_cache()
else:
    print('base-model runs already done')"""),
(MD, """## 2. LoRA fine-tuning (same settings as the first run), each model answering with both prompts

LoRA r=16, alpha=32, dropout 0.05 on all attention and MLP projections; 3 epochs; learning rate 2e-4; effective
batch 16 (2 x 8); 4 warm-up steps; loss on the answer tokens only; seed 42. One model per fold answers its own
validation fold; the model trained on the whole pool answers the test set."""),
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
            self.items.append(((p_ids + a_ids)[:1024], ([-100] * len(p_ids) + a_ids)[:1024]))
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

from peft import PeftModel

def finetune(train_file, name):
    ad = f'{WORK}/adapter_{name}'
    if os.path.exists(f'{ad}/adapter_config.json'):   # adapter already saved: reuse it
        model = PeftModel.from_pretrained(load_base(), ad)
        model = model.merge_and_unload(); model.half(); model.eval()
        return model
    model = load_base()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    args = TrainingArguments(output_dir=f'/content/ckpt_{name}', num_train_epochs=EPOCHS, learning_rate=LR,
        per_device_train_batch_size=2, gradient_accumulation_steps=8, fp16=True, logging_steps=5,
        save_strategy='no', report_to=[], lr_scheduler_type='cosine', warmup_steps=4, seed=42)
    Trainer(model=model, args=args, train_dataset=FTData(train_file), data_collator=collate).train()
    model.save_pretrained(ad)   # keep the LoRA adapter on Drive
    model = model.merge_and_unload(); model.half(); model.eval()
    return model

FT_RUNS = ['ft', 'ftrag', 'ft-tpl', 'ftrag-tpl']
runs = [(f'fold{k}', f'{IN}/ft/fold{k}_train.jsonl', [q for q in pool if q['fold'] == k]) for k in range(1, 6)]
runs.append(('full', f'{IN}/ft/full_train.jsonl', test))
for name, train_file, eval_qs in runs:
    if not any(need(n, eval_qs) for n in FT_RUNS):
        print(name, 'already done'); continue
    t = time.time(); model = finetune(train_file, name)
    for n in FT_RUNS:
        generate(model, n, eval_qs)
    del model; torch.cuda.empty_cache()
    print(f'{name} finished in {(time.time()-t)/60:.1f} min')"""),
(MD, """## 3. Download the answers"""),
(CODE, """z = '/content/rq2_round2_outputs.zip'
with zipfile.ZipFile(z, 'w') as f:
    for n in BASE_RUNS + FT_RUNS:
        if os.path.exists(out_path(n)):
            f.write(out_path(n), os.path.basename(out_path(n)))
            print(n, len(json.load(open(out_path(n), encoding='utf-8'))))
files.download(z)"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                 **({"outputs": [], "execution_count": None} if t == CODE else {})} for t, s in cells]}
out = Path(__file__).with_name("rq2_round2.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
