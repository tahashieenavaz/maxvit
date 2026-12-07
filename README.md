# MaxVit

A minimal PyTorch implementation of MaxViT (Muti-Axis Vision Transformer).

## Usage

```py
from maxvit import MaxVit

model = MaxVit(
    input_channels = 3,
    num_classes = 1000,
    stem_dimension = 64,
    P = 7,
    head_dim = 32,
    dimensions = [64, 128, 256, 512],
    layers = [2, 2, 5, 2],
    drop_rate = 0.2,
)

images = randn(3, 3, 224, 224)
predictions = model(images)

predictions.shape # torch.Size([1, 1000])
```

### Installation

Use PyPI:

```bash
pip install maxvit
```