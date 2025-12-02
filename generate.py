import torch
import torch.nn as nn
import json

# ---------------------
# Modelo (igual ao do treino!)
# ---------------------
class CharRNN(nn.Module):
    def __init__(self, vocab_size, embed_size=128, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embed(x)
        out, hidden = self.lstm(x, hidden)
        logits = self.fc(out)
        return logits, hidden


# ---------------------
# Carregar checkpoint .pt
# ---------------------
def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")

    stoi = ck["vocab"]["stoi"]
    itos = ck["vocab"]["itos"]

    vocab_size = len(stoi)

    args = ck["args"]

    model = CharRNN(
        vocab_size=vocab_size,
        embed_size=args["embed_size"],
        hidden_size=args["hidden_size"],
        num_layers=args["num_layers"],
        dropout=args["dropout"]
    )

    model.load_state_dict(ck["model_state"])
    model.eval()

    return model, stoi, itos


# ---------------------
# Gerar texto
# ---------------------
def sample(model, start_text, stoi, itos, length=400, temperature=0.8):
    model.eval()

    if len(start_text) == 0:
        start_text = " "

    start_text = start_text.rstrip() + " "

    input_ids = [stoi.get(c, 0) for c in start_text]
    input_seq = torch.tensor([input_ids], dtype=torch.long)

    hidden = None
    generated = list(start_text)

    with torch.no_grad():
        logits, hidden = model(input_seq, hidden)
        last_id = input_seq[:, -1].unsqueeze(1)

        for _ in range(length):
            logits, hidden = model(last_id, hidden)
            logits = logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            idx = torch.multinomial(probs, 1).item()

            generated.append(itos[idx])
            last_id = torch.tensor([[idx]], dtype=torch.long)

    return "".join(generated)


# ---------------------
# Programa principal
# ---------------------
if __name__ == "__main__":
    print("Carregando ck_epoch20.pt (ou outro checkpoint)...")
    model, stoi, itos = load_checkpoint("checkpoints/ck_epoch20.pt")

    print("Digite o texto inicial:")
    start = input("> ")

    result = sample(model, start, stoi, itos)
    print("\n --- TEXTO GERADO ---\n")
    print(result)