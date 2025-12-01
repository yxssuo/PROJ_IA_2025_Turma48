#!/usr/bin/env python3
"""
generate.py
Carrega um checkpoint salvo e gera texto a partir de um prompt fornecido pelo usuário.

Uso:
    python generate.py --checkpoint checkpoints/ck_epoch10.pt --prompt "eu sou" --length 300 --temp 0.8
"""

import argparse
import torch


def load_checkpoint(path, device='cpu'):
    ck = torch.load(path, map_location=device)
    return ck


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--prompt', type=str, default=' ')
    parser.add_argument('--length', type=int, default=400)
    parser.add_argument('--temp', type=float, default=0.8)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    ck = load_checkpoint(args.checkpoint, device=device)

    # rebuild model architecture from ck['args']
    ck_args = ck.get('args', {})
    vocab = ck.get('vocab', None)
    if vocab is None:
        raise ValueError('Checkpoint não contém vocabulário.')

    stoi = vocab['stoi']
    itos = {int(k): v for k, v in vocab['itos'].items()} if isinstance(vocab['itos'].keys(), dict) else vocab['itos']

    # import local CharRNN definition
    # To avoid duplication, we reimplement minimal model here matching train script hyperparams
    import torch.nn as nn

    class CharRNN(nn.M