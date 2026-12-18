# HERA: Human Embryo Recognition Assistant

### Helping automated embryo assessment recognize when it needs a second opinion

## About HERA

HERA is an independent student research project that explores
how deep learning can support embryo assessment during
in vitro fertilization (IVF).

What interested me most about this project was not just
whether a computer could classify an embryo, but whether
it could recognize when it was unsure about its own
prediction.

In reproductive medicine, knowing when to ask for a second
opinion can be just as important as making a prediction
in the first place.

I developed HERA to investigate both of these ideas.

## Why I Started This Project

During IVF, embryologists examine the appearance and
development of embryos as part of their assessment.

Embryos can vary significantly in appearance, and some
developmental features can be difficult to distinguish.

Through this project, I wanted to answer three questions:

1. Does focusing more closely on the embryo improve
   automated morphological assessment?

2. Can combining complementary visual representations
   improve classification?

3. Can a model recognize when its predictions may be
   unreliable and defer those cases for further review?

## How HERA Works

HERA examines both the entire embryo image and a more
focused region around the embryo.

I developed an adaptive localization approach and
investigated different visual foundation models,
feature fusion strategies and uncertainty estimation
methods.

The final system combines complementary image
representations to classify embryos into five
morphological categories.

When the model is not sufficiently confident, it
flags the prediction for further review rather than
automatically accepting it.

![HERA Conceptual Architecture](figures/HERA_Public_Architecture.png)

*Conceptual overview of HERA's research architecture.*

## Dataset

I used a publicly available dataset of 2,440 human
embryo images classified into five morphological
categories by professional embryologists at
Massachusetts General Hospital.

Their assessments serve as the reference labels
for my research.

| Dataset partition | Images |
|---|---:|
| Training | 1,708 |
| Validation | 366 |
| Held-out testing | 366 |
| Total | 2,440 |

Dataset access information is available upon request
for research purposes only.

Original embryo images are not distributed through
this repository.

## My Research Journey

Developing HERA involved much more than training
a single classification model.

My experimental evaluation comprised 220 experimental
run records across nine ablation studies, investigating
different components of the system. Some baseline
results were shared across related comparisons.

My nine ablation studies explored:

- Fusion strategies
- Residual gated fusion
- Localization strategies
- Hierarchical loss
- Regularization
- Encoder comparison
- Multiscale features
- Capacity-controlled comparison
- Final encoder comparison

Additional scientific evaluations investigated confidence
calibration, uncertainty estimation, selective prediction,
explainability and bootstrap statistical uncertainty.

One of the most valuable things I learned was that
a more complicated model does not necessarily
produce better results.

Several approaches that I initially expected to
perform well were outperformed by simpler alternatives.

These findings helped guide my decisions throughout
the development of HERA.

## What I Found

After selecting the final model and freezing its
parameters, I evaluated HERA on 366 held-out
test images.

| Metric | Result |
|---|---:|
| Classification accuracy | 62.30% |
| Balanced accuracy | 60.18% |
| Macro F1-score | 0.6022 |
| Quadratic weighted kappa | 0.8579 |
| Within-one-class accuracy | 94.26% |

![Held-Out Test Confusion Matrix](figures/test_confusion_matrix.png)

## What Happens When HERA Is Unsure?

Rather than requiring HERA to classify every embryo,
I investigated what would happen if the model could
defer predictions it was less confident about.

The confidence policy was established using validation
data and remained unchanged during held-out testing.

| Metric | All predictions | Retained predictions |
|---|---:|---:|
| Accuracy | 62.30% | 80.84% |
| Macro F1-score | 0.6022 | 0.7179 |
| Severe classification error rate | 5.74% | 2.99% |
| Within-one-class accuracy | 94.26% | 97.01% |
| Coverage | 100% | 45.63% |

HERA retained 167 predictions and deferred 199.

Among the retained predictions, classification
accuracy was 18.54 percentage points higher,
and the error rate was 49.18% lower than across
the complete test set.

The model also deferred 16 of the 21 severe
classification errors.

![Accuracy and Coverage](figures/test_accuracy_coverage.png)

*Eight observed aggregate coverage checkpoints from the
held-out test set. Connecting lines serve as visual
guides only. The highlighted operating point was
selected using validation data.*

An important tradeoff is that more than half of
the images were deferred.

The higher accuracy applies only to retained
predictions, not the entire test dataset.

## How Reliable Are These Results?

I performed 10,000 paired image-level bootstrap
resamples to better understand the uncertainty
associated with my findings.

| Metric | Estimate | 95% confidence interval |
|---|---:|---:|
| Classification accuracy | 62.30% | 57.10%-67.21% |
| Selective accuracy | 80.84% | 74.82%-86.59% |
| Selective accuracy gain | 18.54 pp | 13.29-23.87 pp |
| Relative error reduction | 49.18% | 35.69%-62.61% |

![Statistical Evaluation](figures/test_bootstrap_improvements.png)

These intervals describe uncertainty for the frozen
model under image-level sampling. They do not
account for possible relationships between images
from the same patient.

## Understanding What the Model Sees

I also wanted to understand which parts of an
embryo image influenced HERA's predictions.

I explored this through occlusion sensitivity
analysis and deletion-based explainability tests.

The evaluation included 25 validation images
and 50 image-branch comparisons.

Across all 50 image-branch comparisons, most-relevant-first
removal produced a higher deletion area under the curve
(AUC) than random removal.

![Explainability Evaluation](figures/global_deletion_curve.png)

[View regional explainability evaluation](figures/regional_deletion_curve.png)

These experiments help describe the model's behavior
but do not establish the biological importance
of the identified regions.

## Limitations

There is still a lot I want to investigate before
drawing broader conclusions from this research.

- Patient-level independence could not be verified.
- Validation data was reused for experimental decisions.
- Some morphological categories remain challenging.
- Selective prediction reduces overall coverage.
- Calibration improvements were not statistically conclusive.
- Independent clinical validation has not been completed.
- Pregnancy and implantation outcomes were not evaluated.
- Morphological classification does not establish embryo viability or predict live birth.
- Confidence scores do not represent probabilities of successful implantation.
- Explainability results have not been independently validated by embryologists.

## What's Next for HERA?

I want HERA to grow beyond a computational research
project and better address the challenges embryologists
face in their everyday work.

I have already reached out to fertility centers in
Virginia about testing HERA, and embryologists have
expressed their willingness to help.

I hope to learn from their feedback, understand where
the model performs well and identify areas where it
needs improvement.

I also plan to follow up with IVF researchers at
Harvard Medical School to explore whether de-identified
implantation and pregnancy outcome data may be available,
subject to appropriate research approvals.

My long-term goal is not to replace embryologists,
but to develop a reliable tool that can support
their expertise.

## Research Progress

- [x] Dataset preparation and embryo localization
- [x] Feature extraction and model development
- [x] 220 experimental run records across nine ablation studies
- [x] Confidence calibration and selective prediction
- [x] Explainability and held-out testing
- [x] Bootstrap statistical evaluation
- [x] Initial outreach to fertility centers in Virginia
- [x] Interactive local research demonstration
- [x] Reproductive health educational and scientific research website development
- [ ] Public website deployment
- [ ] External testing with professional embryologists
- [ ] Independent clinical dataset evaluation
- [ ] Investigation of pregnancy outcome data
- [ ] Manuscript preparation and submission

## Tools and Technologies

Python, PyTorch, DINOv2, DINOv3, MambaVision, OpenCV,
NumPy, Pandas, Scikit-learn and Matplotlib.

## About This Repository

This repository is a public showcase of my ongoing
independent research.

It includes selected scientific figures, aggregate
experimental results and evaluation scripts.

The complete research implementation, trained model
weights and detailed experimental configurations are
maintained separately while the research is ongoing.

The selected evaluation scripts require saved
experimental outputs that are not publicly distributed.

This repository is not a complete end-to-end
reproduction package.

## Intended Use

HERA is a student research project intended for
computational research and education.

It is not a clinically validated medical device
and should not be used to make embryo selection
or patient treatment decisions.

## Research Acknowledgments

- [Academic Acknowledgments](docs/ACKNOWLEDGMENTS.md)
- [Citation Information](CITATION.cff)

## Author

Anvita Gandhari

Independent Student Research Project
