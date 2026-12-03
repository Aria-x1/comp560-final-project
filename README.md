# When Should a Multimodal LLM Overrule CLIP? Selective MLLM Reranking on Oxford-IIIT Pet

COMP 560 final project.

**Team:** Jianan Lei (730571205), Jingxi Chai (730705228), Xinyi Xu (730703821), Yanqiu Hu (730664676)

## Repository layout

| Folder | Contents |
|---|---|
| [`paper/`](paper/) | NeurIPS 2023 style paper: four content pages plus references; LaTeX source and [compiled PDF](paper/main.pdf) |
| [`presentation/`](presentation/) | [November 19 slides](presentation/What_Breed_Is_That_Nancy_Lei_Nov19_Final.pptx) and [demo recording](presentation/demo_walkthrough.mp4) |
| [`code/`](code/) | Source code, recorded model outputs and analysis scripts that reproduce the paper's results |

The paper compares CLIP only, always reranking with Qwen2.5-VL-7B-Instruct, a
label-free CLIP-margin gate, and matched-random routing on Oxford-IIIT Pet, using
recorded model outputs. It also compares margin and top-1-score selection at
fixed batch budgets. The original gate did not establish a stable accuracy gain;
low-budget results are exploratory and require independent validation.

## Reproduce the paper's results (CPU only, Python 3.12)

```bash
cd code
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-plots.txt
python run_all.py --plots                      # pilot, follow-up, curves, tables, checks
python team_analysis/run_team_analysis.py      # main table, fixed budgets, figures, error analysis
```

The second analysis command prints `PASS` during the main-result checks, then
finishes the fixed-budget analysis, figures and error tables. It also synchronizes
the generated table and figures into `paper/`; compile the paper afterward.
No GPU, API key or new model inference is required. This reproduces evaluation
of the included predictions, not the original generation of CLIP/Qwen outputs.
See [`code/README.md`](code/README.md) for the output map and separate commands.

## Build the paper

From the repository root, with a LaTeX distribution providing `pdflatex` and
`bibtex` on your PATH (use `cd ../paper` if still inside `code/`):

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Run all four build steps so the RAR citation and references resolve. Check the
final log for undefined references and confirm the main text still ends on page 4.
Commit the source and its newly compiled PDF together.

## Credits

Code, data and models we did not create:

- **RAR** (Liu et al., https://arxiv.org/abs/2403.13805, https://github.com/Liuziyu77/RAR): retrieve-and-rerank framework; our pipeline reuses an isolated copy of its runner for the Qwen inference stage.
- **Oxford-IIIT Pet Dataset** (Parkhi et al., 2012): https://www.robots.ox.ac.uk/~vgg/data/pets/ (images are not bundled).
- **CLIP ViT-B/16** (Radford et al., 2021): the candidate lists come from a cached CLIP retrieval run; CLIP is not rerun here.
- **Qwen2.5-VL-7B-Instruct** (Qwen team): checkpoint revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`; weights are not bundled, only its recorded outputs.
- **NeurIPS 2023 LaTeX style** (`paper/neurips_2023.sty`), NumPy and Matplotlib.
- Historical CLIP retrieval and prediction cache: from an existing research project of a team member.

