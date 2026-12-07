# MaxVit

A minimal PyTorch implementation of MaxViT (Muti-Axis Vision Transformer).

<div align="center">
    <img src="./art/arch.jpeg" />
</div>

## Usage

```py
from maxvit import MaxViT

model = MaxViT(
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

## Reference

```bibtex
@misc{2204.01697,
    Title = {MaxViT: Multi-Axis Vision Transformer},
    Author = {Zhengzhong Tu and Hossein Talebi and Han Zhang and Feng Yang and Peyman Milanfar and Alan Bovik and Yinxiao Li},
    Year = {2022},
    Eprint = {arXiv:2204.01697},
}
```