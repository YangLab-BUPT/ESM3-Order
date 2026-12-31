# ESM3-Order

ESM3-Order is a fine-tuned ESM3 model for studying how residue order affects short antimicrobial peptide representations. OrderAMP is the downstream peptide design framework.

## Code

| Entry point | Purpose |
| --- | --- |
| src/train_esm3_order.py | Joint fine-tuning and checkpoint selection |
| src/evaluate_amp.py | AMP classification and hard-negative evaluation |
| src/mic_multitask.py | Multispecies MIC regression and susceptibility ranking |
| src/orderamp.py | OrderAMP design workflow |

The contrastive objective is implemented in src/contrastive.py. The repair modules support OrderAMP. The species benchmark, MIC unit handling and prediction heads are kept separate from the standalone MIC evaluation.

## Environment

Use the repository root as the working directory. The source imports were checked in a Python 3.10 environment. The dependency list is unpinned and is not a complete environment lock. Access to the upstream ESM3 backbone is required separately. The local weights contain adapters and task heads, not a copy of the base model.

```sh
python -m pip install -r requirements.txt
python src/train_esm3_order.py --help
python src/evaluate_amp.py --help
python src/mic_multitask.py --help
python src/orderamp.py --help
```

## Local research files

The Git checkout contains source and documentation. The following directories are excluded by default. Restore authorized files at the listed paths before running the corresponding analysis. Only load trusted PyTorch files.

| Path | Contents |
| --- | --- |
| weights/esm3_order | Selected ESM3-Order LoRA adapter, configuration and training classification head |
| weights/distribution_only | Distribution-only comparator |
| weights/heads | Saved MIC heads. ft_multitask.pt is the head referenced by the species benchmark. |
| data/dbaasp | Shared AMP training and validation records |
| data/classification | Auxiliary classification splits used during fine-tuning |
| data/recognition | Positive and negative training FASTA files and held-out evaluation manifest |
| data/species | Curated MIC triples, stable embeddings, templates and HydrAMP reference outputs |
| data/external/runs | External comparator outputs used by the benchmark |
| data/optional | Human gut reference file. Historical use was not confirmed. MICROBE_EVAL_JSON is unset by default. |
| artifacts | Training history, cached embeddings, predictions and evaluation summaries |

The standalone AMP and MIC evaluation scripts save predictions and embeddings. Their fitted evaluation heads are distinct from the training classification head and the saved species benchmark heads. New fine-tuning and design outputs default to outputs/. Some benchmark utilities write into data/species and weights/heads. Use a working copy when regenerating these files.

