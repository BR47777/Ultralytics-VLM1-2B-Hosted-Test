# Ultralytics VLM1 2B Hosted Vision Detection Lab

A Jupyter/Google Colab notebook for trying Ultralytics' hosted VLM1 2B vision-language model on still images. It sends requested class names and an image to the Ultralytics Platform prediction endpoint, visualizes returned bounding boxes, records inference latency, and exports reviewed detections as YOLO-format labels.

## Repository contents

- `notebooks/ultralytics-vlm1-2b-hosted-test.ipynb` — the complete 31-cell notebook, including its explanatory material, code, saved outputs, and embedded visuals.

## What the notebook covers

- Installs or imports the Python packages used for API requests, image handling, tables, charts, and interactive review (`requests`, `Pillow`, `pandas`, `matplotlib`, `seaborn`, and `ipywidgets`).
- Configures the model name (`vlm-2b`), endpoint (`https://api.ultralytics.com/v1/predict`), requested classes, and image input.
- Authenticates with an Ultralytics Platform API key and submits a multipart prediction request.
- Parses the response, displays detections over the image, and summarizes class counts, confidence scores, and end-to-end request latency.
- Exports boxes as normalized YOLO detection labels (`class_id x_center y_center width height`), with an optional interactive class approval step.
- Includes a bounded, sequential folder batch example, guidance for comparison against ground-truth labels, and JSON/CSV result export.

## Getting started

1. Open the notebook in Google Colab or JupyterLab.
2. Run the dependency setup cell. In a local environment, install the listed packages with:

   ```bash
   python -m pip install requests pillow pandas matplotlib seaborn ipywidgets
   ```

3. Create an API key in your Ultralytics Platform account. In Colab, store it in Colab Secrets; locally, provide it through a private environment variable or another secret manager. Update the notebook's credential setup to read that secret. Never put a real key in a notebook cell, saved output, or Git commit.
4. Set the classes you want to detect and provide an image using the notebook's upload or path workflow.
5. Run the prediction and review each box and class before exporting annotations.

The hosted API requires network access. Check the current Ultralytics Platform documentation and account terms for endpoint behavior, rate limits, pricing, and model availability.

## Outputs

The notebook can create a YOLO `.txt` label beside the input image, `vlm1_2b_response.json`, and `vlm1_2b_detections.csv`. It can also produce per-image batch summaries. These are runtime artifacts and are not included in this repository.

## Important limitations and review

- This is an inference and auto-annotation workflow for still images. It does not train or fine-tune the model and does not produce segmentation masks.
- Treat generated boxes and classes as draft annotations. Inspect and correct them before using them for training or evaluation.
- A single image does not establish model quality. Evaluate representative labeled data with suitable detection metrics, including IoU-based precision/recall or mAP.
- The batch example is sequential. Keep batches bounded and follow the platform's current request and rate limits.
- Do not upload private, sensitive, or regulated images unless the data flow and retention terms have been approved for that use.

## References

- [Ultralytics Platform API](https://docs.ultralytics.com/platform/api)
- [VLM1 auto-annotation guide](https://docs.ultralytics.com/platform/data/annotation)
- [Ultralytics VLM overview](https://www.ultralytics.com/vlm)
- [VLM1 2B model page](https://platform.ultralytics.com/models/vlm-2b)
