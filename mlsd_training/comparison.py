"""Pair data, aspect-preserving preprocessing and shared-weight encoders."""

from collections import OrderedDict

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional
from torch.utils.data import Dataset
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms.functional import normalize, pil_to_tensor


def preprocess(image, input_hw):
    height, width = input_hw
    # No central crop: retain the complete crop including signature strokes.
    image = ImageOps.contain(
        image.convert("RGB"), (width, height), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    tensor = pil_to_tensor(canvas).float() / 255
    return normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class ImageStore:
    def __init__(self, data, input_hw):
        self.data, self.input_hw = data, input_hw
        self.cache = OrderedDict()

    def __call__(self, path):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        with Image.open(self.data / path) as image:
            result = preprocess(image, self.input_hw)
        self.cache[path] = result
        if len(self.cache) > 256:
            self.cache.popitem(last=False)
        return result


class PairDataset(Dataset):
    def __init__(self, rows, store, features=None):
        self.rows, self.store, self.features = rows, store, features

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.features is None:
            left, right = (
                self.store(row["left"]["image_path"]),
                self.store(row["right"]["image_path"]),
            )
        else:
            left, right = (
                self.features[row["left"]["image_path"]],
                self.features[row["right"]["image_path"]],
            )
        return left, right, float(row["label"])


class ComparisonModel(nn.Module):
    def __init__(self, config, pretrained=True, encoder_config=None):
        super().__init__()
        self.config = config
        self.mode = config["mode"]
        self.backbone_name = config["backbone"]
        if self.backbone_name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.encoder = resnet50(weights=weights)
            dimension = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
        elif self.backbone_name in ("dinov2", "dinov3"):
            from transformers import AutoConfig, AutoModel

            # Auth, when required, is resolved by Hugging Face outside the config.
            if pretrained:
                self.encoder = AutoModel.from_pretrained(config["model_id"])
            elif encoder_config:
                settings = dict(encoder_config)
                model_type = settings.pop("model_type")
                self.encoder = AutoModel.from_config(
                    AutoConfig.for_model(model_type, **settings)
                )
            else:
                raise ValueError(
                    "A saved DINO encoder config is required for offline checkpoint loading"
                )
            dimension = self.encoder.config.hidden_size
        else:
            raise ValueError("Unsupported encoder")
        self.head = (
            nn.Identity()
            if self.mode == "diagnostic"
            else nn.Linear(dimension, config["embedding_dim"])
        )
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        if self.mode == "last_block":
            block = self.last_block()
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        elif self.mode not in ("head", "diagnostic"):
            raise ValueError("Unsupported trainable mode")

    def train(self, mode=True):
        super().train(mode)
        # Frozen BatchNorm/dropout statistics must stay frozen as well.
        self.encoder.eval()
        if mode and self.mode == "last_block":
            block = self.last_block()
            block.train()
        return self

    def last_block(self):
        if self.backbone_name == "resnet50":
            return self.encoder.layer4
        blocks = getattr(self.encoder, "layer", None)
        if blocks is None:
            blocks = self.encoder.encoder.layer
        return blocks[-1]

    def encode(self, images):
        if self.backbone_name == "resnet50":
            return self.encoder(images)
        return self.encoder(pixel_values=images).pooler_output

    def project(self, features):
        return functional.normalize(self.head(features), dim=-1)

    def forward(self, images):
        return self.project(self.encode(images))


@torch.inference_mode()
def extract_features(model, rows, store, device, batch_size):
    model.eval()
    paths = sorted(
        {point["image_path"] for row in rows for point in (row["left"], row["right"])}
    )
    result = {}
    for start in range(0, len(paths), batch_size):
        group = paths[start : start + batch_size]
        batch = torch.stack([store(path) for path in group]).to(device)
        encoded = model.encode(batch).detach().cpu()
        result.update(zip(group, encoded))
    return result


@torch.inference_mode()
def score_pairs(model, rows, store, device, batch_size, features=None):
    model.eval()
    result = []
    dataset = PairDataset(rows, store, features)
    for start in range(0, len(rows), batch_size):
        group = [
            dataset[index] for index in range(start, min(start + batch_size, len(rows)))
        ]
        left = torch.stack([item[0] for item in group]).to(device)
        right = torch.stack([item[1] for item in group]).to(device)
        if features is None:
            values = (model(left) * model(right)).sum(-1)
        else:
            values = (model.project(left) * model.project(right)).sum(-1)
        for row, value in zip(rows[start : start + batch_size], values.cpu().tolist()):
            cosine = max(-1.0, min(1.0, float(value)))
            result.append(dict(row, cosine=cosine, score_0_100=50 * (1 + cosine)))
    return result
