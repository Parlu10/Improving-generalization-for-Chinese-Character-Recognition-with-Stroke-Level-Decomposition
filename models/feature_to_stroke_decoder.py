import math
import torch
import torch.nn as nn

from utils.constants import PAD, EOS, SOS, VOCAB_SIZE

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x shape: (B, T, d_model)
        """
        return x + self.pe[:, :x.size(1)]

class PositionalEncoding2D(nn.Module):

    def __init__(self, d_model, height=16, width=16):
        super().__init__()

        if d_model % 4 != 0:
            raise ValueError("d_model must be divisible by 4")

        pe = torch.zeros(d_model, height, width)

        d_half = d_model // 2

        div_term = torch.exp(
            torch.arange(0, d_half, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_half)
        )

        y_pos = torch.arange(height, dtype=torch.float32).unsqueeze(1)
        x_pos = torch.arange(width, dtype=torch.float32).unsqueeze(1)

        # metà canali → coordinata y
        pe[0:d_half:2] = (
            torch.sin(y_pos * div_term)
            .T.unsqueeze(2)
            .expand(-1, -1, width)
        )

        pe[1:d_half:2] = (
            torch.cos(y_pos * div_term)
            .T.unsqueeze(2)
            .expand(-1, -1, width)
        )

        # metà canali → coordinata x
        pe[d_half::2] = (
            torch.sin(x_pos * div_term)
            .T.unsqueeze(1)
            .expand(-1, height, -1)
        )

        pe[d_half+1::2] = (
            torch.cos(x_pos * div_term)
            .T.unsqueeze(1)
            .expand(-1, height, -1)
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0)
        )

    def forward(self, x):
        """
        x: (B,C,H,W)
        """
        return x + self.pe


def feature2sequence(x):
    x = x.flatten(2)
    x = x.transpose(1, 2)
    return x

def generate_square_subsequent_mask(size):
    mask = torch.triu(torch.ones(size, size), diagonal=1)

    mask = mask.masked_fill(mask == 1, float("-inf"))
    return mask

class FeatureToStrokeDecoder(nn.Module):
    def __init__(
        self,
        max_len,
        img_size=32,
        vocab_size=VOCAB_SIZE,
        d_model=512,
        num_heads=4,
        num_layers=1,
        dim_feedforward=2048,
        dropout=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        mem_h = img_size // 2
        mem_w = img_size // 2
        self.memory_positional_encoding = PositionalEncoding2D(d_model=d_model, height=mem_h, width=mem_w)
        self.dropout = nn.Dropout(0.1)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dropout=dropout,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, features, tgt_mask=None):
        """
        tgt: stroke tokens (B, T)
        features: encoder feature map (B, C, H, W)

        returns:
        logits (B, T, vocab_size)
        """
        #memory: encoder features (B, L, 512)
        features = self.memory_positional_encoding(features)
        memory = feature2sequence(features)
        x = self.embedding(tgt)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        output = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask
        )
        logits = self.fc_out(output)
        return logits
    
    @torch.no_grad()
    def generate(self, features, max_len):
        device = features.device
        B = features.size(0)
        # inizializza tutte le sequenze con SOS
        generated = torch.full((B, 1), SOS, dtype=torch.long, device=device)

        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            T_gen = generated.size(1)
            tgt_mask = generate_square_subsequent_mask(T_gen).to(device)

            logits = self(generated, features, tgt_mask)

            #    probs = torch.softmax(logits[0, -1], dim=0)
        #
            #    print("\n=== FIRST TOKEN ===")
            #    print("argmax =", probs.argmax().item())
        #
            #    for i, p in enumerate(probs):
            #        print(f"token {i}: {p.item():.4f}")

            next_token = logits[:, -1, :].argmax(dim=-1)

            next_token[finished] = EOS
            next_token = next_token.unsqueeze(1)

            generated = torch.cat([generated, next_token], dim=1)

            finished |= (next_token.squeeze(1) == EOS)

            if finished.all():
                break

        # post-process batch
        sequences = []

        for seq in generated:

            seq = seq.tolist()

            # rimuovi SOS
            if seq[0] == SOS:
                seq = seq[1:]

            #if step == 0:
            # tronca a EOS
            if EOS in seq:
                seq = seq[:seq.index(EOS)]

            sequences.append(seq)

        return sequences