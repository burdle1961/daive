import argparse
import csv
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from model import Seq2Seq, PAD, UNK, BOS, EOS, tokenize

ROOT = Path(__file__).resolve().parent

def vocab(texts):
    return {s: i+4 for i,s in enumerate(sorted({t for text in texts for t in tokenize(text)}))}

def ids(text, words):
    return [words.get(t, UNK) for t in tokenize(text)]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cell', choices=['rnn','lstm'], default='lstm')
    p.add_argument('--epochs', type=int, default=180)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.epochs < 1:
        p.error('--epochs must be positive')
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with (ROOT/'ticketing.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r['split']=='train']
    test = [r for r in rows if r['split']=='test']
    src = vocab(r['question'] for r in train)
    dst = vocab(r['answer'] for r in train)
    def batch(seqs):
        return pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=PAD)
    x = batch([ids(r['question'],src) for r in train])
    y = batch([[BOS]+ids(r['answer'],dst)+[EOS] for r in train])
    m = Seq2Seq(len(src)+4,len(dst)+4,a.cell)
    opt = torch.optim.Adam(m.parameters(),lr=0.004)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    for epoch in range(1,a.epochs+1):
        m.train()
        for ix in torch.randperm(len(train)).split(15):
            opt.zero_grad()
            logits = m(x[ix],y[ix,:-1])
            loss = loss_fn(logits.transpose(1,2),y[ix,1:])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.0)
            opt.step()
        if epoch==1 or epoch%30==0:
            print(f'Epoch {epoch} | last batch loss: {loss.item():.4f}')
    m.eval()
    for name, data in [('train',train),('test',test)]:
        count = sum(m.generate(torch.tensor([ids(r['question'],src)])) == ids(r['answer'],dst) for r in data)
        print(f'{name} exact match: {count}/{len(data)}')
    replies = {tuple(ids(r['answer'],dst)):r['answer'] for r in train}
    out = a.output or ROOT/f'{a.cell}.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'weights':m.state_dict(),'cell':a.cell,'src':src,'dst':dst,'replies':replies},out)
    print(f'Saved: {out}')

if __name__=='__main__':
    main()
