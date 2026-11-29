# Face-mask detection with YOLO and SSD

A university computer-vision project exploring detection of faces with a mask, without a mask, and with an incorrectly worn mask. The repository brings together training notebooks, model checkpoints, a webcam inference script and the original experiment reports.

Developed collaboratively by **Mustafa Kağan Civelek, Mücahid Enes Deniz and Musa Eren Yakut** for CMP3011.

## Explore the project

| Area | Files and focus |
| --- | --- |
| YOLO experiments | [Training notebook](yoloV8_based_train.ipynb) (Ultralytics YOLOv8n, 80 epochs), `best.pt` and [result graphs](result_graphs/) |
| SSD experiments | [PyTorch/torchvision notebook](ssd_based_model_train.ipynb) (SSDLite320 MobileNetV3-Large, 80 epochs), `ssd_face_mask_detector.pth` and [training-loss plot](ssd_based_training_graph.png) |
| Camera inference | [webcamtest.py](webcamtest.py): capture frames, run YOLO and display annotated detections; `test video for real time detection.mp4` is a video file kept from the original upload |
| Project documentation | [Report](CMP3011_PROJECT_REPORT.docx) and [presentation PDF](Computer%20vision%20CMP3011-%20Project%20%281%29.pdf) |

The work covers parsing the dataset's Pascal VOC bounding-box annotations, converting them to YOLO format, splitting images into train/validation/test sets, detector training and evaluation. Precision/recall curves and the confusion matrix come from the YOLO run; the SSD notebook records only the training loss. The notebooks use a Kaggle Face Mask Detection dataset; paths reflect the original notebook environment.

## Historical results

The plot below is an existing coursework output, retained unchanged. It illustrates the class-level precision/recall evaluation; it is not a new benchmark or a claim about performance in deployment.

![Historical precision-recall curves for the three mask classes](result_graphs/PR_curve.png)

Additional [training curves](result_graphs/results_for_yolo.png) and the [confusion matrix](result_graphs/yolo_confusion_matrix.png) are available for closer inspection.

The final validation output saved in the YOLO notebook reports mAP50 0.806 and mAP50-95 0.536 over 103 validation images (559 instances); the `mask_weared_incorrect` class, with 14 validation instances, has the lowest mAP50 (0.637). These figures are on the validation split; the notebook does not run a separate evaluation on the test split.

## Running the webcam example

Use a Python virtual environment with `ultralytics` and `opencv-python`. The original script expects `runs/detect/train10/best.pt`; update that path to a trusted compatible checkpoint (for example, the repository's `best.pt`) before running `python webcamtest.py`. Camera index `0` is used, and `q` exits the preview. Running the script opens your camera.

The training notebooks require their original data/dependencies and path adaptation. Model files are serialized artifacts: load only checkpoints you trust. Third-party dataset, framework and pretrained-model terms remain separate from authorship of this coursework.

## Project status

Completed coursework retained as portfolio evidence, with no ongoing feature-development commitment. Training, live-camera behavior and historical metrics were not reproduced during the portfolio documentation update. The original report is preserved as written; its TensorFlow description of SSD differs from the notebook's PyTorch/torchvision implementation. Use the code for implementation details.

Known limitations of the SSD notebook, left as written: it sets `model.num_classes` on the pretrained detector instead of replacing the classification head, uses class id 0 (which torchvision reserves for background) for `with_mask`, resizes images to 400x400 without rescaling the boxes, and uses `train_test_split` without importing it.

The related [cmp3011project archive](https://github.com/menesdeniz1/cmp3011project) preserves overlapping coursework artifacts; this repository is the main portfolio entry. No additional webcam video was uploaded during the update.
