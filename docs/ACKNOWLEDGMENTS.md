# Research Acknowledgments

HERA builds upon existing advances in computer vision,
deep learning and computational embryology.

I would like to acknowledge the researchers whose work
made these investigations possible.

## Dataset

The embryo images used in HERA originate from the ED4
dataset collected at the Massachusetts General Hospital
Fertility Center and described by Kanakasabapathy et al.
(2021).

The original dataset comprises 2,440 human embryo images
captured approximately 113 hours after insemination and
annotated into five morphological categories.

### Associated Research Publication

Kanakasabapathy, M. K., et al. (2021).
Adaptive adversarial neural networks for the analysis
of lossy and domain-shifted datasets of medical images.
*Nature Biomedical Engineering*.

https://pmc.ncbi.nlm.nih.gov/articles/PMC8943917/

HERA uses independently generated training, validation
and held-out testing partitions. Patient-level
independence across these partitions could not be verified.

Dataset access information is available upon request
for research purposes, subject to applicable permissions.

Original embryo images, individual prediction records
and cached image representations are not distributed
through this repository.

## DINOv2

Oquab et al.
DINOv2: Learning Robust Visual Features without
Supervision.

https://github.com/facebookresearch/dinov2

## DINOv3

Simeoni et al.
DINOv3.

https://github.com/facebookresearch/dinov3

## MambaVision

Hatamizadeh and Kautz.
MambaVision: A Hybrid Mamba-Transformer Vision Backbone.

https://github.com/NVlabs/MambaVision

## Third-Party Materials

Pretrained models and external software remain subject
to their respective licenses and terms of use.

Pretrained model weights, original datasets and cached
image representations are not included in this repository.

HERA is an independent student research project and
does not imply endorsement by any of the organizations
or researchers acknowledged above.

## Third-Party Licensing

The following pretrained models were used during
the development and experimental evaluation of HERA.

- DINOv2: Apache License 2.0.
- DINOv3: Meta DINOv3 License.
- MambaVision-T-1K: NVIDIA Source Code License-NC.

These models remain subject to their respective
licensing terms.

No pretrained model weights or original embryo
images are distributed through this repository.
