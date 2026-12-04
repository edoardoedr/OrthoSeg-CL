# OrthoSeg-CL: continual learning for CT segmentation via feature maps extrapolation

Code for the paper **[Continual learning: an approach via feature maps extrapolation](https://ceur-ws.org/Vol-3670/paper99.pdf)** (E. De Rose, Doctoral Consortium of AIxIA 2023, **Best Doctoral Consortium Paper**).

A segmentation network learns new tasks one after the other (here, a new organ in each task) without forgetting the ones it learned before. Data from earlier tasks is not kept: the method only stores the old gradients.

![Continual learning workflow](docs/workflow.png)

*Figure from the paper (CC BY 4.0).*

## Method

1. Train the model on the current task and store its gradients.
2. Compare the feature maps of the old and new tasks with cosine similarity, layer by layer, to find which layers must change.
3. Freeze the layers that the tasks share.
4. Remove from the new task the features that are similar to the old task, using Grad-CAM.
5. Train on the new task moving orthogonally to the stored gradients ([orthogonal gradient descent](https://proceedings.mlr.press/v108/farajtabar20a.html)), so the predictions on the old task change as little as possible.

The case study is the segmentation of internal organs in CT scans of insects, with SegNet and U-Net as baseline models.

## Repository layout

| Path | Contents |
|---|---|
| `Read_CT/` | `CT_stack` and `CT_dataset`: read, filter, resize, crop and save CT image stacks with their labels. |
| `AIxCT/deep_CT_class.py` | `deep_CT`: training, orthogonal gradient descent updates, inference along an axis, IoU and Grad-CAM explanations. |
| `AIxCT/ogd_tools.py` | Helpers for orthogonal gradient descent: parameter selection by layer, orthonormalization, projection. |
| `AIxCT/models/` | SegNet, continual SegNet and U-Net. |
| `AIxCT/dataloaders.py` | Tiled PyTorch datasets for grayscale and RGB slices. |
| `AIxCT/pytorch_grad_cam/` | Copy of [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) (MIT), see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). |

## Requirements

Python 3 with PyTorch, torchvision, NumPy, SciPy, OpenCV, SimpleITK, Pillow, matplotlib and tqdm.

## Status

Research code from my PhD, shared as it was used for the paper. The dataset is not included. Some comments and log messages are in Italian.

## Citation

```bibtex
@inproceedings{de2023continual,
  title     = {Continual learning: an approach via feature maps extrapolation},
  author    = {De Rose, Edoardo},
  booktitle = {Doctoral Consortium of the 22nd International Conference of the Italian Association for Artificial Intelligence (DC@AIxIA 2023)},
  series    = {CEUR Workshop Proceedings},
  volume    = {3670},
  year      = {2023},
  url       = {https://ceur-ws.org/Vol-3670/paper99.pdf}
}
```
