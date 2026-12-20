# RET503 PJ1 — YOLO Face Detection and Identification

**Student:** Ester Aprilyani Pandiangan  
**NIM:** 4222401026  
**Course:** RET503  
**Experiment date:** 20 December 2026

## 1. Project overview

This practical project evaluates a YOLO26n object-detection model on a small, two-class face dataset. The classes are **Asra** and **Ester**. The model predicts a bounding box around a face and assigns one of these two class labels.

This is a limited classroom prototype. It is not a general-purpose face-recognition system and has not been validated for deployment or for people outside the two participants in this dataset.

## 2. Dataset

The source dataset contained 100 camera images: 50 images of Asra and 50 images of Ester. YuNet was used to generate initial face bounding boxes. One Asra image (`Asra_20261001_sesi1_terang_034.png`) was not detected automatically and was labelled manually. The resulting YOLO annotations were checked with the project's annotation-validation script; the user-observed validation output reported zero annotation problems.

Class mapping:

| Class ID | Class name |
|---:|---|
| 0 | Asra |
| 1 | Ester |

The dataset was split with class stratification:

| Split | Asra | Ester | Total |
|---|---:|---:|---:|
| Train | 35 | 35 | 70 |
| Validation | 10 | 10 | 20 |
| Test | 5 | 5 | 10 |
| **Total** | **50** | **50** | **100** |

The images are personal face data. Raw images, visual annotation previews, and model weight files are intentionally not included in this public repository. The results below were produced locally from the dataset described above.

## 3. Experimental setup

- Model family: YOLO26n
- Library: Ultralytics 8.4.250
- Python: 3.11.9
- PyTorch: 2.14.1+cpu
- OpenCV: 5.1.0
- Hardware reported by Ultralytics: 12th Gen Intel Core i7-1260P CPU; CUDA was unavailable, so experiments ran on CPU.
- Epochs: 10 per experiment
- Batch size: 4
- Random seed: 0 (deterministic setting enabled in the training script)
- Baseline image size: 416

### Experiments

| Experiment | Initialization | Configuration change | Purpose |
|---|---|---|---|
| E1 — Pretrained | COCO-pretrained YOLO26n weights | None; `imgsz=416` | Transfer-learning baseline |
| E2 — Scratch | YOLO26n architecture with random initialization | No pretrained weights; `imgsz=416` | Compare training from scratch |
| E3 — Tuning | COCO-pretrained YOLO26n weights | `imgsz=640` only | Test the effect of a larger input size |

All three experiments used 10 epochs and batch size 4. Because the laptop did not have CUDA available, the runs used CPU. The epoch count was reduced to 10 for the available hardware and time; therefore, these results should not be presented as a 30-epoch run.

### Training-curve figures

The following figures were exported from the original Ultralytics `results.csv` files:

- E1 pretrained: `YOLO/YOLO/hasil_praktik/E1_pretrained/results.png`
- E3 tuning: `YOLO/YOLO/hasil_praktik/E3_tuning/results.png`

## 4. Validation results

The following metrics were recorded by the training comparison script on the validation split:

| Metric | E1 — Pretrained | E2 — Scratch | E3 — Tuning |
|---|---:|---:|---:|
| mAP50 | 1.000 | 0.001 | 1.000 |
| mAP50-95 | 0.770 | 0.000 | **0.805** |
| Precision | 0.980 | 0.000 | 0.923 |
| Recall | 1.000 | 0.050 | 0.981 |
| Inference time (ms/image) | 23.8 | 20.2 | 49.1 |
| Training time (minutes) | 1.69 | 2.23 | 3.72 |

E3 achieved the highest validation mAP50-95 (0.8055 in the CSV output, rounded to 0.805 in the text report) and was selected as the best model by the prescribed validation criterion.

### Per-class validation metrics for E3

A separate validation-only evaluation of the selected E3 checkpoint produced:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Asra | 1.000 | 0.963 | 1.000 | 0.797 |
| Ester | 0.845 | 1.000 | 1.000 | 0.814 |

These are validation metrics, not per-class test metrics.

## 5. Final test result

After model selection using validation mAP50-95, the selected E3 checkpoint was evaluated once on the held-out test split:

| Metric | Test result |
|---|---:|
| mAP50 | 0.972 |
| mAP50-95 | 0.782 |

The test result is reported from the original experiment run. The separate per-class evaluation above used the validation split and did not rerun the test split.

## 6. Analysis and discussion

**E1 — Pretrained.** E1 achieved validation mAP50 of 1.000 and mAP50-95 of 0.770. Its precision was 0.980 and recall was 1.000. Transfer learning provided a strong baseline for this small dataset.

**E2 — Scratch.** E2 achieved mAP50 of 0.001 and mAP50-95 close to zero, with recall of 0.050. Under this 10-epoch CPU training configuration, random initialization did not learn the two face classes adequately. This result indicates that the scratch configuration needs substantially more training or a different training strategy; it does not establish that training from scratch is inherently unsuitable.

**E3 — Tuning.** Increasing the image size from 416 to 640 raised validation mAP50-95 from 0.770 in E1 to 0.805. E3's precision (0.923) and recall (0.981) were slightly lower than E1's, and its measured inference time was longer (49.1 ms/image versus 23.8 ms/image). Based on the project script's model-selection rule, E3 was selected because it had the highest validation mAP50-95. Its held-out test metrics were mAP50 0.972 and mAP50-95 0.782.

**Per-class observations.** On validation, Asra had higher precision (1.000), while Ester had higher recall (1.000) and slightly higher mAP50-95 (0.814 versus 0.797). These results are based on only 10 validation images per class.

## 7. Limitations

1. The dataset contains only 100 images from two participants; results cannot be generalized to other people.
2. The images were collected in a single recorded session and a relatively narrow set of conditions. Randomly splitting images from the same session can produce optimistic estimates because images may be visually similar across splits.
3. The model was trained for 10 epochs on CPU due to the available hardware and time. In particular, E2 scratch was likely under-trained.
4. YuNet-generated annotations were reviewed by an automated format check and a manual correction for one missed face. The visual quality of all 100 boxes should still be reviewed before claiming perfect annotation quality.
5. The reported validation and test scores are preliminary results for this small dataset, not evidence of readiness for real-world access control.

## 8. Reproducibility and local files

The local scripts used for data preparation, annotation checking, stratified splitting, and training are included in the project folder. To reproduce the experiments, the original dataset must be available locally and the paths in the preparation script must match that machine. Install the required packages (`ultralytics`, `opencv-python`, and `PyYAML`) in the selected Python environment, prepare the dataset, validate the labels, create the stratified split, and then run the training comparison script.

The experiment command used for this run was:

```powershell
python 06_latih_bandingkan.py --nim 4222401026 --nama "Ester Aprilyani Pandiangan" --epochs 10 --batch 4 --device cpu
```

The comparison script generated `hasil_praktik_4222401026.txt` and `hasil_praktik_4222401026.csv`. The E1 and E3 training-curve images were exported as `results.png` from their original `results.csv` files. Keep the original CSV and SVG outputs alongside the PNG files where practical.

## 9. Conclusion

For this two-class, 100-image prototype, E3 (pretrained YOLO26n with `imgsz=640`) achieved the highest validation mAP50-95 (0.805) and a test mAP50-95 of 0.782. E1 also performed strongly, while E2 scratch did not converge adequately in 10 epochs. The results support the use of pretrained weights for this small preliminary experiment, but further data collection across multiple sessions, lighting conditions, distances, expressions, and additional participants is required before making claims about real-world performance.
