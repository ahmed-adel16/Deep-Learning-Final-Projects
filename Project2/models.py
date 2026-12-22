import os, re, time, json, torch
from collections import Counter
from pathlib import Path
import pandas as pd
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from prepare import clean

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cpu':
    torch.set_num_threads(4)
BASE = {'BERT':'google-bert/bert-base-uncased','RoBERTa':'FacebookAI/roberta-base'}
LIMIT = 96

def tokens(text):
    return re.findall(r"\w+|[^\w\s]",text)[:LIMIT]

def vocabulary(texts):
    counts = Counter(w for t in texts for w in tokens(t))
    return {word:i+2 for i,(word,count) in enumerate(counts.most_common(10000))}

def encode(texts, tokenizer):
    if isinstance(tokenizer,dict):
        # Zero means padding. One means unknown or empty.
        ids = torch.zeros(len(texts),LIMIT,dtype=torch.long)
        for i,text in enumerate(texts):
            row = [tokenizer.get(w,1) for w in tokens(text)] or [1]
            ids[i,:len(row)] = torch.tensor(row)
        return ids, ids.ne(0).long()
    batch = tokenizer(list(texts),padding='max_length',truncation=True,
                      max_length=LIMIT,return_tensors='pt')
    return batch.input_ids,batch.attention_mask

class Recurrent(nn.Module):
    def __init__(self,name,size,drop):
        super().__init__()
        self.embedding = nn.Embedding(size,32,padding_idx=0)
        layer = nn.RNN if name=='RNN' else nn.LSTM
        self.memory = layer(32,32,batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop),nn.Linear(32,1))

    def forward(self,ids,mask):
        vectors = self.embedding(ids)
        outputs,_ = self.memory(vectors)
        # Read the last real word, before padding starts.
        last = mask.sum(1)-1
        summary = outputs[torch.arange(len(ids),device=ids.device),last]
        return self.head(summary).squeeze(1)

class Transformer(nn.Module):
    def __init__(self,name,drop,head,tune):
        super().__init__()
        from transformers import AutoModel
        self.base = AutoModel.from_pretrained(BASE[name],add_pooling_layer=False)
        self.base.requires_grad_(False)
        if tune:
            self.base.encoder.layer[-1].requires_grad_(True)
        layers = []
        width = 768
        for size in ([512,256,128,64] if head=='deep' else [64]):
            layers.extend([nn.Linear(width,size),nn.ReLU(),nn.Dropout(drop)])
            width = size
        self.head = nn.Sequential(*layers,nn.Linear(width,1))

    def forward(self,ids,mask):
        if ids.ndim == 2 and ids.is_floating_point():
            return self.head(ids).squeeze(1)
        first = self.base(input_ids=ids,attention_mask=mask).last_hidden_state[:,0]
        return self.head(first).squeeze(1)

# A frozen encoder gives the same vectors every epoch. Compute them once.
@torch.no_grad()
def features(base,batches,training):
    base.eval()
    vectors, labels = [], []
    for step, (ids,mask,y) in enumerate(batches):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device=='cuda'):
            output = base(input_ids=ids.to(device),attention_mask=mask.to(device))
        vectors.append(output.last_hidden_state[:,0].float().contiguous().cpu())
        if step % 250 == 0:
            print('Extracting features', step, '/', len(batches), flush=True)
        labels.append(y)
    y = torch.cat(labels)
    return DataLoader(TensorDataset(torch.cat(vectors),torch.ones_like(y),y),
                      batch_size=16,shuffle=training)

def build(c,tok):
    if c['name'] in BASE:
        model = Transformer(c['name'],c['drop'],c['head'],c['tune'])
    else:
        model = Recurrent(c['name'],len(tok)+2,c['drop'])
    return model.to(device)

def loader(frame,variant,tok,training=False):
    ids,mask = encode(frame[variant],tok)
    labels = torch.tensor(frame.label.values,dtype=torch.float)
    return DataLoader(TensorDataset(ids,mask,labels),batch_size=16 if not isinstance(tok,dict) else 128,shuffle=training)

def epoch(model,batches,optimizer=None):
    training = optimizer is not None
    model.train(training)
    if hasattr(model,'base'):
        model.base.eval()
        if training and next(model.base.encoder.layer[-1].parameters()).requires_grad:
            model.base.encoder.layer[-1].train()
    total_loss = correct = 0
    probabilities = []
    with torch.set_grad_enabled(training):
        for step, (ids,mask,y) in enumerate(batches):
            y = y.to(device)
            mixed = device=='cuda' and hasattr(model,'base') and not ids.is_floating_point()
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=mixed):
                logits = model(ids.to(device),mask.to(device))
                loss = nn.functional.binary_cross_entropy_with_logits(logits,y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if mixed and step % 250 == 0:
                    print('Fine-tuning batch', step, '/', len(batches), flush=True)
            total_loss += loss.item()*len(y)
            batch_probs = logits.detach().float().sigmoid()
            correct += ((batch_probs>=.5)==y).sum().item()
            probabilities.extend(batch_probs.cpu().tolist())
    n = len(batches.dataset)
    return total_loss/n, correct/n, probabilities

def fit(c,tok,train,val,folder,start=None):
    torch.manual_seed(42)
    tag = '_'.join(str(v) for v in c.values())
    saved = [folder/f'{tag}_{e}.json' for e in range(1,4)]
    if all(p.exists() and p.with_suffix('.pt').exists() for p in saved):
        winner = max(saved, key=lambda p: json.loads(p.read_text())['val_accuracy'])
        print('Completed', tag, flush=True)
        return winner.with_suffix('.pt')
    model = build(c,tok)
    if start:
        restore(model,start)
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.Adam(params.values(),lr=c['lr'])
    best = -1
    tag = '_'.join(str(v) for v in c.values())
    for e in range(1,4):
        file = folder/f'{tag}_{e}.pt'
        log = file.with_suffix('.json')
        state = torch.load(file, map_location='cpu', weights_only=True) if log.exists() and file.exists() else None
        if state is not None and 'adam' in state:
            row = json.loads(log.read_text())
            restore(model,file)
            optimizer.load_state_dict(state['adam'])
        else:
            t = time.perf_counter()
            loss,acc,_ = epoch(model,train,optimizer)
            seconds = time.perf_counter()-t
            vl,va,_ = epoch(model,val)
            row = dict(**c,epoch=e,loss=loss,accuracy=acc,val_loss=vl,val_accuracy=va,
                       seconds=seconds,file=str(file))
            torch.save(dict(weights={k:v.detach() for k,v in params.items()},
                            adam=optimizer.state_dict(),config=c),file)
            log.write_text(json.dumps(row))
            print(tag,e,round(acc,4),round(va,4),flush=True)
        if row['val_accuracy']>best:
            best = row['val_accuracy']
            winner = file
    return winner

def restore(model,file):
    state = torch.load(file,map_location=device)['weights']
    missing,extra = model.load_state_dict(state,strict=False)
    assert not extra and all(k.startswith('base.') for k in missing)

def experiment(names,folder='files/training/runs'):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = pd.read_json('files/dataset/answers.jsonl',lines=True)
    train = data[data.split=='train']
    val = data[data.split=='validation']
    for name in names:
        for variant in ['raw','clean']:
            saved = list(folder.glob(f'{name}_{variant}_*.json'))
            expected = 15 if name in BASE else 9
            if len(saved)==expected and all(p.with_suffix('.pt').exists() for p in saved):
                print(name, variant, 'already complete', flush=True)
                continue
            if name in BASE:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(BASE[name])
                tok.save_pretrained(folder/name)
            else:
                tok = vocabulary(train[variant])
                (folder/f'{variant}.vocab').write_text(json.dumps(tok))
            a = loader(train,variant,tok,True)
            b = loader(val,variant,tok)
            if name in BASE:
                print('Preparing', name, variant, flush=True)
                base = Transformer(name,0.2,'deep',False).base.to(device)
                raw_a,raw_b = a,b
                a = features(base,a,True)
                b = features(base,b,False)
                del base
            for lr,drop in [(0.001,0.2),(0.0005,0.2),(0.001,0.5)]:
                c = dict(name=name,variant=variant,lr=lr,drop=drop,
                         head='deep' if name in BASE else 'linear',tune=False)
                winner = fit(c,tok,a,b,folder)
                if name in BASE and lr==0.001 and drop==0.2:
                    fit(dict(c,head='small'),tok,a,b,folder)
                    fit(dict(c,tune=True,lr=0.00002),tok,raw_a,raw_b,folder,winner)

def load(file):
    file = Path(file)
    c = torch.load(file,map_location='cpu')['config']
    if c['name'] in BASE:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(file.parent/c['name'])
    else:
        tok = json.loads((file.parent/(c['variant']+'.vocab')).read_text())
    model = build(c,tok)
    restore(model,file)
    return model.eval(),tok,c['variant']

@torch.no_grad()
def predict(text,file):
    model,tok,variant = load(file)
    ids,mask = encode([clean(text) if variant=='clean' else text],tok)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device=='cuda' and hasattr(model,'base')):
        p = model(ids.to(device),mask.to(device)).float().sigmoid().item()
    return ('AI' if p>=0.5 else 'Human'),p
