"""Builds rq2_round3.ipynb: Qwen2.5-3B answers with the revised output template.

Same model, LoRA settings and decoding as the earlier runs. Generates, on the 575 questions with a location in the NDI:
  * base model with retrieval: rag<suffix> (all 575 questions);
  * LoRA + RAG: ftrag<suffix>, one model per fold answering its validation fold and the full-pool model answering
    the test set. The adapters saved by round 2 (Drive folder ndi_rq2_round2) are reused when present; otherwise
    the models are re-trained with the same settings.
Every passage is preceded by the standard code(s) of its chunk (labels.json), as in 08_rq2.py.
Run: python build_notebook_round3.py -> rq2_round3.ipynb (upload it to Colab with a T4 GPU, then Run all).
"""
import json
from pathlib import Path

MD, CODE = "markdown", "code"
cells = [
(MD, """# RQ2, round 3: Qwen2.5-3B with the revised output template

**Runtime → Change runtime type → T4 GPU**, then *Run all*. Upload `rq2_inputs_round3.zip` when asked.

Progress is saved after every batch, so if Colab disconnects, run all again: finished work is skipped.
At the end, download `rq2_round3_outputs.zip`."""),
(CODE, """!pip -q install -U "transformers>=4.45" "peft>=0.13" accelerate
import os, json, re, zipfile, time, torch
from google.colab import files
try:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = '/content/drive/MyDrive/ndi_rq2_round3'
    OLD = '/content/drive/MyDrive/ndi_rq2_round2'      # LoRA adapters saved by round 2
except Exception as e:
    print('Drive not mounted, saving locally:', type(e).__name__)
    WORK, OLD = '/content/ndi_rq2_round3', '/content/none'
os.makedirs(WORK, exist_ok=True)
print(torch.cuda.get_device_name(0), '| saving to', WORK)"""),
(CODE, """IN = f'{WORK}/inputs'
if not os.path.exists(f'{IN}/questions.json'):
    up = files.upload()
    zipfile.ZipFile(list(up)[0]).extractall(IN)
questions = json.load(open(f'{IN}/questions.json', encoding='utf-8'))
prompts = json.load(open(f'{IN}/prompts.json', encoding='utf-8'))
CTX = json.load(open(f'{IN}/rq2_contexts.json', encoding='utf-8'))['contexts']
LABELS = json.load(open(f'{IN}/labels.json', encoding='utf-8'))
SUF = prompts['suffix']
qs575 = [q for q in questions if q['relevance']['type'] != 'excluded']
pool = [q for q in qs575 if q['split'] == 'train_pool']
test = [q for q in qs575 if q['split'] == 'test']
print(len(qs575), 'questions;', len(pool), 'pool;', len(test), 'test; prompt suffix', SUF)"""),
(CODE, """MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'
TAG = re.sub(r'[^A-Za-z0-9.-]', '_', MODEL_ID)
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = 'left'

def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map='cuda')

def msgs(q):
    m = [{'role': 'system', 'content': prompts['system'] + '\\n\\n' + prompts['template']}]
    ctx = '\\n\\n'.join(f'[{i+1}] ({l}) {t}' for i, (l, t) in enumerate(zip(LABELS[q['id']], CTX[q['id']]['texts'])))
    m.append({'role': 'user', 'content': f"{prompts['rag_instruction']}\\n\\n{ctx}\\n\\nالسؤال: {q['query']}"})
    return m

def out_path(name):
    return f'{WORK}/gen_{name}_{TAG}.json'

@torch.no_grad()
def generate(model, name, qs):
    path = out_path(name)
    done = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    todo = [q for q in qs if q['id'] not in done]
    for i in range(0, len(todo), 4):
        part = todo[i:i+4]
        texts = [tok.apply_chat_template(msgs(q), tokenize=False, add_generation_prompt=True) for q in part]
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
(MD, """## 1. Base model with retrieval"""),
(CODE, """if need('rag' + SUF, qs575):
    model = load_base(); model.eval()
    generate(model, 'rag' + SUF, qs575)
    del model; torch.cuda.empty_cache()
else:
    print('rag already done')"""),
(MD, """## 2. LoRA + RAG (same LoRA settings as before; round-2 adapters reused when found)"""),
(CODE, """from peft import LoraConfig, get_peft_model, PeftModel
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

def finetune(train_file, name):
    for ad in (f'{OLD}/adapter_{name}', f'{WORK}/adapter_{name}'):
        if os.path.exists(f'{ad}/adapter_config.json'):
            print('reusing adapter', ad)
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
    model.save_pretrained(f'{WORK}/adapter_{name}')
    model = model.merge_and_unload(); model.half(); model.eval()
    return model

runs = [(f'fold{k}', f'{IN}/ft/fold{k}_train.jsonl', [q for q in pool if q['fold'] == k]) for k in range(1, 6)]
runs.append(('full', f'{IN}/ft/full_train.jsonl', test))
for name, train_file, eval_qs in runs:
    if not need('ftrag' + SUF, eval_qs):
        print(name, 'already done'); continue
    t = time.time(); model = finetune(train_file, name)
    generate(model, 'ftrag' + SUF, eval_qs)
    del model; torch.cuda.empty_cache()
    print(f'{name} finished in {(time.time()-t)/60:.1f} min')"""),
(MD, """## 3. Download the answers"""),
(CODE, """z = '/content/rq2_round3_outputs.zip'
with zipfile.ZipFile(z, 'w') as f:
    for n in ('rag' + SUF, 'ftrag' + SUF):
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
out = Path(__file__).with_name("rq2_round3.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
