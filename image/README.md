# Image analyzer

An image classifier that runs entirely in the browser (onnxruntime-web) and explains its answer.
It sorts images into 6 classes (baseball, basketball, football, formula1, monkey, rugby) and also:

- **Shows what the model looks at**: attention rollout and a class-specific, gradient-weighted rollout
  over the 14 x 14 patches of the ViT.
- **Flags images that are none of the classes**: a Gaussian mixture over the ViT's [CLS] descriptor.
- **Segments the scene**: a linear head on the ViT's patch tokens says what each patch shows (person,
  grass/field, road, dirt/sand...), distilled from DETR panoptic.
- **Combines all the evidence in a Bayesian network**: the ViT, the objects YOLOS-tiny detects (people,
  balls, bats, vehicles, animals) and the scene give one final answer, with the reasons behind it.

## Layout

```
image/
├── training/            Python: training, fitting and ONNX export
│   ├── common.py              shared paths, model creation and checkpoints
│   ├── train.py               fine-tunes DeiT-Tiny or ViT-Tiny on images/
│   ├── gaussian_mixture.py    the mixture used to flag "none of the classes"
│   ├── fit_gmm.py             fits it on a trained model
│   ├── segmentation_teacher.py  labels every image with DETR panoptic (teacher)
│   ├── fit_segmentation.py    trains the segmentation head on the ViT's patch tokens
│   ├── export_onnx.py         exports everything to app_demo/models/ and checks ONNX against PyTorch
│   ├── detector.py            downloads YOLOS-tiny (object detection)
│   └── fit_bayes_net.py       learns the Bayesian network
└── app_demo/            the browser demo
    ├── imageAnalyzer.html
    ├── css/imageAnalyzer.css
    └── js/
        ├── analyze.js         runs the ViT (prediction, saliency, segmentation, mixture)
        ├── detect.js          runs YOLOS-tiny
        ├── bayes.js           evaluates the Bayesian network
        ├── resize.js          Pillow-exact bilinear resize, so the browser sees the same pixels as Python
        └── ui.js              the page: drawing the results and the interaction
```

Generated files are not in the repository: `runs/` (checkpoints, the teacher and its labels) and
`app_demo/models/` (ONNX models and their JSON configs) are created by the steps below.

## Setup

Python 3.9 or newer:

```bash
cd image
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Training uses Apple's GPU (MPS) when available, otherwise the CPU.

## Dataset

The scripts read `images/{train,val,test}/<class>/*.jpg`, one folder per class, with the same class
folders in every split. The images are not in the repository.

- Monkey: [Open Images](https://storage.googleapis.com/openimages/web/index.html), CC BY 2.0; the
  author and source URL of each image are listed in `images/monkey_sources.csv`.
- Sports: TODO

`fit_gmm.py` and `fit_bayes_net.py` also take `--ood-dir`, a folder of images that are none of the
classes. The docstring of `fit_bayes_net.py` shows how the one used so far was built from macOS's own
user pictures.

## Pipeline

Run from `image/`, in this order. Each step reads what the previous ones wrote.

```bash
# 1. Classifier (repeat 1, 2, 4 and 5 with --model vit_tiny: the demo offers both)
python training/train.py --model deit_tiny
# 2. "None of the classes" detector
python training/fit_gmm.py --model deit_tiny --ood-dir ~/Pictures/not_sports
# 3. Segmentation labels from the teacher (once, for every model)
python training/segmentation_teacher.py
# 4. Segmentation head
python training/fit_segmentation.py --model deit_tiny
# 5. Export to app_demo/models/
python training/export_onnx.py --model deit_tiny
# 6. Object detector
python training/detector.py
# 7. Bayesian network (uses every model exported in step 5)
python training/fit_bayes_net.py --ood-dir ~/Pictures/not_sports
```

Training again (step 1) overwrites the checkpoint, so steps 2, 4 and 5 have to run again after it.

## Running the demo

The page loads the models with `fetch`, so it has to be served over HTTP, not opened as a file:

```bash
cd image/app_demo
python3 -m http.server 8000
```

Then open <http://localhost:8000/imageAnalyzer.html>, pick an image and press **Analyze**.

## Pretrained models

| Model | Used for | Source |
|---|---|---|
| DeiT-Tiny, ViT-Tiny | classifier (fine-tuned) | [timm](https://github.com/huggingface/pytorch-image-models), ImageNet weights |
| YOLOS-tiny | object detection | `Xenova/yolos-tiny` (ONNX of `hustvl/yolos-tiny`, Apache-2.0), pinned to a commit |
| DETR ResNet-50 panoptic | segmentation teacher, only in Python | `Xenova/detr-resnet-50-panoptic` (Apache-2.0), pinned to a commit |
