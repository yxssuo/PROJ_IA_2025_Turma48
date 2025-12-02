#!/usr/bin/env python3
"""
train_char_rnn.py
Treina um Char-RNN (caractere-à-caractere) em PyTorch.
Salva checkpoints e gera três gráficos automaticamente:
 - char_distribution.png
 - loss_curve.png
 - perplexity_curve.png

Uso:
    python train_char_rnn.py --data_path data/corpus.txt --epochs 30

Especificamente preparado para treinar com *letras de músicas* (opção do usuário).
"""

import os
import math
import argparse
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ---------------- Dataset & Utils ----------------
class CharDataset(Dataset):
    def __init__(self, text_ids, seq_len):
        self.text = text_ids
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.text) - self.seq_len)

    def __getitem__(self, idx):
        seq = self.text[idx: idx + self.seq_len]
        target = self.text[idx + 1: idx + 1 + self.seq_len]
        return torch.tensor(seq, dtype=torch.long), torch.tensor(target, dtype=torch.long)


def build_vocab(text):
    chars = sorted(list(set(text)))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos


# ---------------- Model ----------------
class CharRNN(nn.Module):
    def __init__(self, vocab_size, embed_size=128, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        # x: (batch, seq_len)
        x = self.embed(x)
        out, hidden = self.lstm(x, hidden)
        logits = self.fc(out)
        return logits, hidden


# ---------------- Sampling (geração) ----------------
def sample(model, start_text, stoi, itos, length=400, temperature=1.0, device='cpu'):
    model.eval()
    # transform start_text into indices (if empty, seed with space)
    if len(start_text) == 0:
        start_text = ' '
    input_ids = [stoi.get(c, 0) for c in start_text]
    input_seq = torch.tensor([input_ids], dtype=torch.long).to(device)
    hidden = None

    generated = list(start_text)
    with torch.no_grad():
        # warm-up
        logits, hidden = model(input_seq, hidden)
        last = input_seq[:, -1].unsqueeze(1)
        for _ in range(length):
            logits, hidden = model(last, hidden)  # logits: (1,1,vocab)
            logits = logits[:, -1, :] / max(1e-8, temperature)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()
            idx = torch.multinomial(probs, num_samples=1).item()
            ch = itos[idx]
            generated.append(ch)
            last = torch.tensor([[idx]], dtype=torch.long).to(device)

    return ''.join(generated)


# ---------------- Plot helpers ----------------
def plot_char_distribution(text, save_path):
    counter = Counter(text)
    items = sorted(counter.items(), key=lambda x: -x[1])
    chars = [it[0] for it in items]
    freq = [it[1] for it in items]

    plt.figure(figsize=(14, 6))
    plt.bar(chars, freq)
    plt.title("Distribuição dos caracteres no dataset")
    plt.xlabel("Caractere")
    plt.ylabel("Frequência")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_loss(losses, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(losses) + 1), losses, marker='o')
    plt.title("Curva de Loss por época")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_perplexity(losses, save_path):
    ppx = np.exp(np.array(losses))
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(ppx) + 1), ppx, marker='o')
    plt.title("Perplexidade por época")
    plt.xlabel("Época")
    plt.ylabel("Perplexidade")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ---------------- Training ----------------
def train(args):

    plot_dir = "plots"
    os.makedirs(plot_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # load text
    with open(args.data_path, 'r', encoding='utf-8') as f:
        raw = f.read()

    # save char distribution
    plot_char_distribution(raw, save_path=os.path.join(plot_dir, 'char_distribution.png'))
    print('Salvo: char_distribution.png')

    # build vocab
    stoi, itos = build_vocab(raw)
    vocab_size = len(stoi)
    print(f"Dataset length: {len(raw)} chars, Vocab size: {vocab_size}")

    # convert text to ids
    text_ids = [stoi[c] for c in raw]

    dataset = CharDataset(text_ids, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = CharRNN(vocab_size, embed_size=args.embed_size, hidden_size=args.hidden_size,
                    num_layers=args.num_layers, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 1
    # optionally resume
    if args.resume is not None and os.path.isfile(args.resume):
        print("Loading checkpoint", args.resume)
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck['model_state'])
        optimizer.load_state_dict(ck['opt_state'])
        vocab = ck.get('vocab', None)
        if vocab is not None:
            stoi, itos = vocab['stoi'], vocab['itos']
            vocab_size = len(stoi)
        start_epoch = ck.get('epoch', 1) + 1

    losses = []

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch}/{args.epochs}")
        for i, (x, y) in pbar:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += loss.item()
            if (i + 1) % args.log_interval == 0:
                pbar.set_postfix(loss=f"{epoch_loss / (i+1):.4f}")

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        print(f"Epoch {epoch} finished. Avg loss: {avg_loss:.4f} | Perplexity: {math.exp(avg_loss):.2f}")

        # save checkpoint
        ck_path = os.path.join(args.checkpoint_dir, f"ck_epoch{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'opt_state': optimizer.state_dict(),
            'vocab': {'stoi': stoi, 'itos': itos},
            'args': vars(args)
        }, ck_path)
        print("Saved checkpoint:", ck_path)

        # sample
        prompt = args.sample_prompt
        sample_text = sample(model, prompt, stoi, itos, length=args.sample_length, temperature=args.sample_temp, device=device)
        sample_file = os.path.join(args.checkpoint_dir, f'sample_epoch{epoch}.txt')
        with open(sample_file, 'w', encoding='utf-8') as sf:
            sf.write(sample_text)
        print(f"Sample salvo: {sample_file}")

    # after training: save plots
    plot_loss(losses, save_path=os.path.join(plot_dir, 'loss_curve.png'))
    plot_perplexity(losses, save_path=os.path.join(plot_dir, 'perplexity_curve.png'))
    print('Salvos: loss_curve.png e perplexity_curve.png')


# ---------------- Argparse ----------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='data/corpus.txt')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seq_len', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--embed_size', type=int, default=128)
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--sample_prompt', type=str, default='The ')
    parser.add_argument('--sample_length', type=int, default=400)
    parser.add_argument('--sample_temp', type=float, default=0.8)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)