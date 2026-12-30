# Face-mask detection with YOLO and SSD

A university computer-vision project that detects faces and classifies them as with a mask, without a mask, or with an incorrectly worn mask. It contains training notebooks for YOLOv8n and SSDLite, model checkpoints, a webcam script that runs a YOLO model, and the course report.

Developed collaboratively by **Mustafa Kağan Civelek, Mücahid Enes Deniz and Musa Eren Yakut** for CMP3011.

## Explore the project

| Area | Files and focus |
| --- | --- |
| YOLO experiment | [Training notebook](yoloV8_based_train.ipynb) (Ultralytics YOLOv8n, 80 epochs), `best.pt` and [result graphs](result_graphs/) |
| SSD experiment | [PyTorch/torchvision notebook](ssd_based_model_train.ipynb) (SSDLite320 MobileNetV3-Large, 80 epochs) and `ssd_face_mask_detector.pth` |
| Webcam demo | [webcamtest.py](webcamtest.py): captures frames, runs YOLO and shows the annotated detections |
| Course documents | [Report](CMP3011_PROJECT_REPORT.docx) and [assignment brief](Computer%20vision%20CMP3011-%20Project%20%281%29.pdf) |

## How it works

The notebooks use the [Kaggle Face Mask Detection dataset](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection), which is not included here. The YOLO notebook reads the Pascal VOC annotations, converts them to YOLO format, splits the 853 images into 579 training, 103 validation and 171 test images, and fine-tunes a pretrained YOLOv8n model. The included `best.pt` carries the same validation metrics in its metadata as the saved notebook run. The data is imbalanced: 3,232 boxes with a mask, 717 without and 123 incorrectly worn.

## Results

The final validation output saved in the YOLO notebook reports mAP50 0.806 and mAP50-95 0.536 over 103 validation images (559 instances), with precision 0.860 and recall 0.745. By class, mAP50 is 0.949 with a mask, 0.832 without a mask and 0.637 for incorrectly worn masks; the last figure rests on only 14 validation instances.

![Precision-recall curves for the three mask classes on the validation split](result_graphs/PR_curve.png)

See also the [training curves](result_graphs/results_for_yolo.png) and the [confusion matrix](result_graphs/yolo_confusion_matrix.png).

## Running the webcam demo

In a Python virtual environment:

```sh
pip install ultralytics opencv-python
python webcamtest.py
```

Before running the script, change the model path in `webcamtest.py` from `runs/detect/train10/best.pt`, which is not in the repository, to the included `best.pt`. If you use another checkpoint, load only files you trust. The script opens camera `0`; press `q` to exit.

The training notebooks were written for Kaggle (the YOLO run used Ultralytics 8.3.57 and Python 3.10), so paths need to be adapted elsewhere.

## Limitations

- The SSD notebook records only training loss, so there is no measured YOLO-versus-SSD comparison.

## Project status

Completed coursework with no ongoing feature development. Training, the webcam demo and the recorded metrics were not re-run for this documentation. Dataset, framework and pretrained-model terms are separate from the authorship of this coursework.

The archived [cmp3011project](https://github.com/menesdeniz1/cmp3011project) repository is an earlier home of the same coursework; this repository is the main entry.
