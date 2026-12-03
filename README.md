# When Should a Multimodal LLM Overrule CLIP? Selective MLLM Reranking on Oxford-IIIT Pet

COMP 560 final project.

**Team:** Jianan Lei (730571205), Jingxi Chai (730705228), Xinyi Xu (730703821), Yanqiu Hu (730664676)

## Repository layout

| Folder | Contents |
|---|---|
| [`paper/`](paper/) | 4-page paper (NeurIPS 2023 style): LaTeX source and compiled PDF `paper/main.pdf` |
| [`presentation/`](presentation/) | Slides (`What_Breed_Is_That_Slides.pptx`) and demo recording (`demo_walkthrough.mp4`) |
| [`code/`](code/) | Source code, recorded model outputs and analysis scripts that reproduce the paper's results |

The paper compares CLIP only, always reranking with Qwen2.5-VL-7B-Instruct, a
label-free CLIP-margin gate, and matched-random routing on Oxford-IIIT Pet, using
recorded model outputs.

## Reproduce the paper's results (CPU only, Python 3.12)

```bash
cd code
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-plots.txt
python run_all.py --plots                      # pilot, follow-up, curves, tables, checks
python team_analysis/run_team_analysis.py      # Table 1, fixed-budget analysis, Fig. 1-2 (~1 min)
```

The second command ends with `PASS: all headline numbers agree with the handoff outputs.`
See [`code/README.md`](code/README.md) for which script produces each table and figure.

## Build the paper

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Credits

Code, data and models we did not create:

- **RAR** (Liu et al., https://arxiv.org/abs/2403.13805, https://github.com/Liuziyu77/RAR): retrieve-and-rerank framework; our pipeline reuses an isolated copy of its runner for the Qwen inference stage.
- **Oxford-IIIT Pet Dataset** (Parkhi et al., 2012): https://www.robots.ox.ac.uk/~vgg/data/pets/ (images are not bundled).
- **CLIP ViT-B/16** (Radford et al., 2021): the candidate lists come from a cached CLIP retrieval run; CLIP is not rerun here.
- **Qwen2.5-VL-7B-Instruct** (Qwen team): checkpoint revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`; weights are not bundled, only its recorded outputs.
- **NeurIPS 2023 LaTeX style** (`paper/neurips_2023.sty`), NumPy and Matplotlib.
- Historical CLIP retrieval and prediction cache: from an existing research project of a team member.
