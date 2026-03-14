import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=30):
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
        vocab_size=7,      # PAD + 5 strokes + EOS
        d_model=512,
        num_heads=4,
        num_layers=1,
        dim_feedforward=2048,
        max_len=30
    ):
        super().__init__()

        # stroke embedding
        self.embedding = nn.Embedding(vocab_size, d_model)

        # positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_len)

        # transformer decoder layer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )

        # full decoder
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        # output classifier
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, memory, tgt_mask=None):
        """
        tgt: stroke tokens (B, T)
        memory: encoder features (B, L, 512)

        returns:
        logits (B, T, vocab_size)
        """

        # embedding
        x = self.embedding(tgt)

        # positional encoding
        x = self.positional_encoding(x)

        # transformer decoding
        output = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask
        )

        # classification
        logits = self.fc_out(output)

        return logits



if __name__ == "__main__":

    # batch size
    B = 2

    # encoder feature map size
    C = 512
    H = 16
    W = 16

    # stroke sequence length
    T = 10

    feature_map = torch.randn(B, C, H, W)

    print("Feature map shape:", feature_map.shape)

    memory = feature2sequence(feature_map)

    print("Memory shape:", memory.shape)

    tgt = torch.randint(0, 7, (B, T))

    print("Target shape:", tgt.shape)

    mask = generate_square_subsequent_mask(T)

    model = FeatureToStrokeDecoder()

    logits = model(
        tgt=tgt,
        memory=memory,
        tgt_mask=mask
    )

    print("Logits shape:", logits.shape)