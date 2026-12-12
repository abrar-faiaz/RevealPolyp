# RevealPolyp

Code for *RevealPolyp: Seeing Beyond the Endoscopic Field of View with Deep Amodal Lesion Completion*.

**Md Abrar Faiaz, Dipankar Mitra, and Md Mostafijur Rahman**

RevealPolyp estimates the complete projected polyp mask and fills the specified missing region of a colonoscopy frame. The geometry and appearance branches can run separately. Compositing preserves the observed RGB pixels.

## Installation

Use Python 3.10–3.12. Install the PyTorch build for your device if you need a specific CUDA version.

~~~sh
pip install -e '.[geometry,appearance,evaluation]'
~~~

Geometry uses [EMCAD](https://github.com/SLDGroup/EMCAD) from an upstream checkout. Check out the commit used in the study.

~~~sh
git clone https://github.com/SLDGroup/EMCAD.git
git -C EMCAD checkout 26c9c31f731f749b62c5fe83f44376dac75f3aa8
~~~

## Inference

Prepare a 512 × 512 RGB canvas and an aligned binary PNG mask. White mask pixels specify the missing region. Set the mask to the exterior of the observed field for a natural cutout.

~~~sh
revealpolyp \
  --image observed.png --mask missing.png --output runs/example \
  --emcad EMCAD \
  --visible-weights checkpoints/selected_t32_segmenter.pth \
  --geometry-weights checkpoints/t27b_best.pt \
  --appearance-weights checkpoints/t27a_best.pt \
  --harmonization natural --seed 0
~~~

The command saves `visible.png`, `amodal.png`, `raw.png`, and `completed.png`. Provide only the geometry or appearance arguments to run that branch by itself. The default device is selected automatically. Use `--harmonization controlled` for the controlled truncation protocol. The appearance branch uses the pinned [Polyp-Gen generator](https://huggingface.co/Saint-lsy/Polyp-Gen-sd2-inpainting/tree/085d6a3f458b19b56d33688ca04ba002c3bfde51). For offline use, pass its local Diffusers directory with `--backbone`.

| Checkpoint | Filename | Study input |
|---|---|---|
| Refined appearance adapter | `t27a_best.pt` | [Kaggle model](https://www.kaggle.com/models/abrarfaiaz20/t27) |
| Refined amodal geometry | `t27b_best.pt` | [Kaggle model](https://www.kaggle.com/models/abrarfaiaz20/t27) |
| Visible segmenter | `selected_t32_segmenter.pth` | `T32/` in the [results dataset](https://www.kaggle.com/datasets/abrarfaiaz20/t-results) |
| Geometry predecessor | `t26b_best.pt` | [Kaggle model](https://www.kaggle.com/models/abrarfaiaz20/t26b-best) |

Use the original lab attachments when Kaggle access is restricted. Recorded checksums are in [checkpoints.sha256](results/checkpoints.sha256).

## Reproduce the experiments

| Evaluation | Workflow |
|---|---|
| Controlled SUN-SEG and Kvasir-SEG benchmarks | Run [controlled_benchmarks.ipynb](notebooks/controlled_benchmarks.ipynb) on Kaggle with GPU enabled. The first cell lists the benchmark inputs and control checkpoints. |
| SUN-SEG expert mask rescoring | Run [sunseg_expert_inputs.ipynb](notebooks/sunseg_expert_inputs.ipynb) on Kaggle with CPU. Then run the rescoring command below with the benchmark output and [official SUN-SEG annotations](https://github.com/GewelsJI/VPS/blob/main/docs/DATA_PREPARATION.md#-step-2-download-our-annotations). |
| External synthetic and natural cutouts | Run [external_inputs.ipynb](notebooks/external_inputs.ipynb) on Kaggle with CPU. Use the commands below for the PolypGen dataset and Kvasir-SEG. |
| SUN-SEG natural cutouts | Use [natural_candidates.ipynb](notebooks/natural_candidates.ipynb) to find frames for review. [sunseg_appearance_bundle.ipynb](notebooks/sunseg_appearance_bundle.ipynb) prepares the inputs for [sunseg_natural_completion.ipynb](notebooks/sunseg_natural_completion.ipynb), which runs on GPU. |

~~~sh
python scripts/rescore_sunseg.py \
  --inputs RevealPolyp_SUNSEG_Expert_Rescore_Inputs.zip \
  --benchmark T43_RevealPolyp_baselines_external.zip \
  --annotations SUN-SEG-Annotation-v2.zip \
  --predecessor --output runs/sunseg_expert
~~~

The expert rescoring preserves the original 156 cuts and uses the released masks only for scoring. The SUN-SEG cohort is development evidence. The original proxy masks define the historical crops and cuts.

To reproduce the SUN-SEG optical rim correction, extract the natural inference output and run `python scripts/refine_sunseg_natural.py --predictions extracted_output --output runs/sunseg_natural`. Pass `--manifest` if the per-frame CSV is stored separately.

~~~sh
python scripts/infer_external.py PolypGen synthetic \
  --inputs RevealPolyp_External_Inference_Inputs.zip \
  --weights checkpoints/t27a_best.pt --output runs/external

python scripts/infer_external.py PolypGen synthetic \
  --inputs RevealPolyp_External_Inference_Inputs.zip \
  --frozen --output runs/external

python scripts/infer_external.py PolypGen natural \
  --inputs RevealPolyp_External_Inference_Inputs.zip \
  --weights checkpoints/t27a_best.pt --output runs/external \
  --review results/polypgen_natural_review.csv

python scripts/score_external.py PolypGen \
  --inputs RevealPolyp_External_Inference_Inputs.zip \
  --output runs/external --review results/polypgen_natural_review.csv
~~~

For Kvasir-SEG, use the dataset argument `Kvasir-SEG` and `results/kvasir_natural_review.csv`. The scorer applies the same harmonization to both diffusion outputs on synthetic inputs. Natural measurements describe continuity at the join and preservation of recorded pixels.

The [training notebooks](notebooks/training/) are the Kaggle runs for visible segmentation, geometry, and appearance adaptation. Train appearance in the order **lesion → directional → refinement**, and geometry in the order **base → refinement**. Each notebook has its original input configuration in its opening cells. Repeating training uses the original SUN case map and canonical mask cache.

Aggregate tables and the external natural screening decisions are in [results/](results/). Obtain images and masks from the dataset providers under their terms. EMCAD and the Polyp-Gen backbone retain their upstream terms.
