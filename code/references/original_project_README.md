# When Should We Rerank? — COMP 560 pilot


**Latest expanded evidence:** see [evidence/README.md](evidence/README.md). It includes 740 additional fresh Qwen calls, full budget curves, and the current presentation/script. The original pilot below is preserved.

This package separates the original CLIP candidate cache, new Qwen inference logs, a reproducible routing evaluation, and an offline presentation demo.

## Ready for November 19

- `presentation/RAR_Real_Pilot_Nov19.pptx`: 8 main slides and 2 hidden backup slides; editable tables/chart and speaker notes.
- `presentation/RAR_Real_Pilot_Nov19.pdf`: visual backup; includes backup slides.
- `presentation/Presenter_Script_EN_ZH.pdf` and `.txt`: 507-word English script, Chinese explanations, timing and Q&A. Target 4:45 including clicks.
- `demo/index.html`: interactive offline demo; keep this file beside `data.js` and `images/`.
- `demo/demo_walkthrough.mp4`: silent backup recording of all three examples and recomputation.

Fresh results on 222 images: CLIP **193/222 (86.94%)**; always Qwen **196/222 (88.29%)**; margin **196/222 (88.29%) with 113 required calls**. Matched random expectation: **87.62%**, also with 113 calls. Margin minus random: **+0.66 percentage points**, 95% conditional stratified-bootstrap interval **[-1.18, 2.54]**. This does not establish a significant routing advantage. Reranking corrected 17 predictions and damaged 14.

## Reproduce the analysis

```bash
python3 -m pip install -r requirements.txt
python3 run_pilot.py --fresh
```

The frozen protocol in `protocol.json` selects 3 calibration and 6 evaluation images per class using seed 20261119: 111 calibration and 222 evaluation images, all 37 Oxford Pets classes. Calibration selects the median CLIP **logit** margin without using labels. The decision rule is `margin < threshold`.

`protocol.json` preserves the initial cached-evaluation protocol unchanged, including its original no-inference status. `data/fresh_run_provenance.json` records the subsequent fresh-inference extension. The same samples, threshold rule and candidate lists were retained. Fresh results are in `results/fresh/`; historical-cache results are in `results/cached/`.

`python3 run_pilot.py` evaluates the earlier historical Qwen predictions separately. It must not be confused with the fresh run.

## Demo

Open `demo/index.html` in a browser. No server or network is needed after the assets are saved. Use Next or the right-arrow key. It replays recorded image/model results while recomputing the gate and metrics locally. It is not live model inference.

## Experimental scope

- The CLIP ViT-B/16 alias-text top-five candidates come from an existing research cache. This turn does not rerun CLIP.
- Qwen2.5-VL-7B-Instruct runs afresh on all 222 evaluation images on one RTX A6000. See the raw inference log and metadata for exact checkpoint, prompt, software and timing.
- This pilot uses **zero-shot text retrieval**, not four-shot image memory. Existing target-dataset labels are used for offline scoring, not the model prompt.
- The source pool has been analyzed before. The disjoint calibration/evaluation split is exploratory and must not be represented as a new untouched benchmark.
- We fixed sampling and the 50% calibration-budget rule before the new Qwen run. There is no outcome-driven resampling or threshold selection.
- Matched random routing has exactly the same number of calls as margin routing. Its expected accuracy is exact; 10,000 random subsets describe route variability.
- The paired stratified bootstrap conditions on the fixed threshold and does not capture all calibration, dataset or model uncertainty.
- Recorded Qwen latency excludes model loading and CLIP retrieval. The sum over selected cases is an estimated selective inference cost, not an independently timed end-to-end pipeline.
- Demo examples are selected after evaluation to explain outcomes; they are not representative accuracy estimates.

## New inference

`run_fresh_qwen.py` invokes an isolated copy of the established RAR project runner. It uses deterministic decoding, 128 maximum output tokens and a maximum of 802,816 input pixels. GPU visibility is limited to one GPU. Do not run it against an existing output filename.

The source adapter and original candidate input file are preserved with checksums in the provenance files. Model weights and the full image dataset are not bundled. Paths in raw records refer to the original research server.

To rerun Qwen on a suitable CUDA GPU, install the recorded packages in a separate environment (`requirements-inference.txt`), obtain the Oxford-IIIT Pet images and Qwen2.5-VL-7B-Instruct checkpoint revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, then run:

```bash
python prepare_inputs.py --images-dir /path/to/oxford_pets/images --output relocated_inputs.jsonl
CUDA_VISIBLE_DEVICES=0 python run_fresh_qwen.py \
  --input relocated_inputs.jsonl --output rerun_qwen.jsonl \
  --model /path/to/local/Qwen2.5-VL-7B-Instruct
```

The runner requires local checkpoint files. The original raw outputs are preserved in `data/fresh_qwen.jsonl`; write new runs to distinct filenames. This reruns the Qwen stage using frozen CLIP candidates; reconstructing CLIP retrieval from model weights is outside this pilot package. Reproducing the reported evaluation requires only the bundled records and NumPy, not a GPU or downloaded images.

The prompt asks for a full candidate ranking. Most recorded outputs name only the selected class; the established parser accepts valid top-one selections and appends unmentioned candidates in input order. Evaluation uses top-one accuracy only. One out-of-candidate reply falls back to CLIP.

## Credits

- RAR: Liu et al., https://arxiv.org/abs/2403.13805 and https://github.com/Liuziyu77/RAR
- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- Qwen2.5-VL: Qwen team, model checkpoint recorded in inference metadata.
- Historical retrieval and prediction cache: user's existing Yiyang Research project.
- Slide design reference: user-supplied monochrome pitch-deck template.

Before submission, insert team names/PIDs, include the report source/PDF, and confirm code and dataset/model usage credits.
