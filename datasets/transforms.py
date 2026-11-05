import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from PIL import ( Image, ImageFilter )
import random

class ResizeWithPadding:
    """
    Resize preserving aspect ratio and pad to square size.
    Final output: size x size
    """

    def __init__(self, size=32, fill=255):
        self.size = size
        self.fill = fill

    def __call__(self, img):
        if not isinstance(img, Image.Image):
            raise TypeError("Input should be a PIL Image")

        w, h = img.size

        # Scale factor
        scale = self.size / max(w, h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        # Resize keeping aspect ratio
        img = F.resize(img, (new_h, new_w))

        # Compute padding
        pad_w = self.size - new_w
        pad_h = self.size - new_h

        padding = (
            pad_w // 2,                  # left
            pad_h // 2,                  # top
            pad_w - pad_w // 2,          # right
            pad_h - pad_h // 2           # bottom
        )

        # Apply padding
        img = F.pad(img, padding, fill=self.fill)

        return img


    def get_transform(img_size=32, num_channels=1, augment=False):
        """
        Returns transform pipeline matching paper configuration:
        - Resize to img_size x img_size
        - Normalize to [-1, 1]
        """
    
        transform_list = []

        if augment:
            transform_list.extend([
                transforms.RandomAffine(
                    degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=0, fill=255)
            ])

        transform_list.append(ResizeWithPadding(img_size))
    
        if num_channels == 3:
            transform_list.append(transforms.Grayscale(num_output_channels=3))
        else:
            transform_list.append(transforms.Grayscale(num_output_channels=1))
    
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * num_channels,std=[0.5] * num_channels)])
    
        return transforms.Compose(transform_list)

    def get_synthetic_transform(img_size, num_channels=1):
        return transforms.Compose([
            transforms.ElasticTransform(alpha=8.0, sigma=6.0),
            transforms.RandomAffine(
                degrees=2, translate=(0.08, 0.08), scale=(0.85, 1.15), shear=2, fill=255
            ),
            ResizeWithPadding(img_size),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))],
                p=0.4
            ),
            transforms.Grayscale(num_output_channels=num_channels),
            transforms.ToTensor(),
            PhotometricJitter(noise_std=0.08, contrast_range=(0.6, 1.4),
                brightness_range=(-0.2, 0.2), p=0.5),
            transforms.Normalize(mean=[0.5]*num_channels, std=[0.5]*num_channels),
        ])

#NOT USED
class StrokeWidthJitter:
    """
    Perturbs stroke width via grayscale morphology.
    Assumes dark ink (low values) on light background (high values).
    """
    def __init__(self, kernel_sizes=(3,), p=0.5, directions=("thicken", "thin")):
        self.kernel_sizes = kernel_sizes
        self.p = p
        self.directions = directions

    def __call__(self, img):
        if random.random() > self.p:
            return img

        k = random.choice(self.kernel_sizes)
        direction = random.choice(self.directions)

        if direction == "thicken":
            # dark ink -> expand black = MinFilter
            img = img.filter(ImageFilter.MinFilter(k))
        else:
            img = img.filter(ImageFilter.MaxFilter(k))

        return img

#NOT USED
class PhotometricJitter:
    """
    Perturbazioni di intensità che simulano variabilità di acquisizione/scansione,
    senza toccare la geometria del tratto.
    """
    def __init__(self, noise_std=0.05, contrast_range=(0.7, 1.3),
                 brightness_range=(-0.15, 0.15), p=0.5):
        self.noise_std = noise_std
        self.contrast_range = contrast_range
        self.brightness_range = brightness_range
        self.p = p

    def __call__(self, tensor):
        # atteso: tensor già in [0,1], shape (C,H,W), PRIMA della Normalize finale
        if random.random() < self.p:
            contrast = random.uniform(*self.contrast_range)
            tensor = (tensor - 0.5) * contrast + 0.5

        if random.random() < self.p:
            brightness = random.uniform(*self.brightness_range)
            tensor = tensor + brightness

        if random.random() < self.p:
            noise = torch.randn_like(tensor) * self.noise_std
            tensor = tensor + noise

        return tensor.clamp(0.0, 1.0)