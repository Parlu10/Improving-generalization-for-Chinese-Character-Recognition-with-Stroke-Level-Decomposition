import torch.nn as nn
import torch.nn.functional as F

class ImageEncoder(nn.Module):
    def __init__(self, d=256):
        super().__init__()

        self.cnn = nn.Sequential(
            #input [B, 1, H, W]
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2), #solo qui la dimensione viene dimezzata

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1) #riduce ogni canale a un solo numero facendo la media
            #output [B, 128, 1, 1]
        )

        self.fc = nn.Linear(128, d)

    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return F.normalize(x, dim=1)
    

class StrokeEncoder(nn.Module):
    def __init__(self, d=256, num_strokes=6):
        super().__init__()

        self.embedding = nn.Embedding(num_strokes, d)

    def forward(self, stroke_seq, mask):
        """
        stroke_seq: [B, L]
        mask: [B, L] (1 dove valido, 0 dove padding)
        """

        emb = self.embedding(stroke_seq)  # return [B, L, d]

        # mask per ignorare padding
        mask = mask.unsqueeze(-1) #aggiunge dimensione a mask per renderla compatibile con l'embedding [B, L, 1].
        emb = emb * mask

        summed = emb.sum(dim=1)
        lengths = mask.sum(dim=1)

        mean = summed / lengths.clamp(min=1e-6)
        #clamp impedisce la moltiplicazione per 0 nel caso length = 0

        return F.normalize(mean, dim=1)
    
class ZeroShotBaseline(nn.Module):
    def __init__(self, d=256):
        super().__init__()

        self.image_encoder = ImageEncoder(d)
        self.stroke_encoder = StrokeEncoder(d)

    def forward(self, images, stroke_seq, mask):
        v_img = self.image_encoder(images)
        v_stroke = self.stroke_encoder(stroke_seq, mask)

        v_img = F.normalize(v_img, dim=1)
        v_stroke = F.normalize(v_stroke, dim=1)

        return v_img, v_stroke