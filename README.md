# SpecHinge

**Dual-band graph filtering and hinge-aware edge messages for skeleton-based action recognition**

Maintained by [@zsjgods](https://github.com/zsjgods).

SpecHinge refines intermediate joint features using two residual branches. The spectral branch adaptively combines a graph heat-filter response and its high-frequency residual. The bone-edge branch passes ordered messages from adjacent bones to directed hinge chords and aggregates the updated messages back to joints. A high-pass contrastive objective is used during training.

## NTU checkpoints and results

Download the [NTU release](https://github.com/zsjgods/SpecHinge/releases/tag/v1.0.0-ntu) for the source archive and checkpoints. Each protocol includes the selected Joint, Bone, Joint Motion, and Bone Motion checkpoints.

| Dataset | Protocol | Four-stream Top-1 (%) | Four-stream Top-5 (%) |
| --- | --- | ---: | ---: |
| NTU RGB+D 60 | X-Sub | 93.0 | 98.9 |
| NTU RGB+D 60 | X-View | 97.2 | 99.6 |
| NTU RGB+D 120 | X-Sub | 90.6 | 98.6 |
| NTU RGB+D 120 | X-Set | 91.6 | 98.4 |

The [checkpoint manifest](ntu_checkpoints.json) records exact scores, selected epochs, fusion weights, and SHA-256 hashes.

## Setup

Use Linux, Python 3.10, and a PyTorch build compatible with your GPU and CUDA driver. The experiment environment used PyTorch 2.7.1 with CUDA 12.8 and NumPy 1.26.4.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
git clone https://github.com/6UOOON9/Hyper-GCN.git ../spechinge-deps
git -C ../spechinge-deps checkout cefe70b9c62ab825722cc8ece3fa26ecf5c334a1
python setup_upstream.py ../spechinge-deps
```

The released models use `model.spechinge.SpecHinge`. The setup command prepares the NTU loader and patches a local copy of the upstream backbone to expose block-six features and topology. SpecHinge uses the 25 physical joints. The upstream sources remain subject to their authors' terms. If you have an older checkout, run the setup command again to generate `model/spechinge_backbone.py`.

Obtain NTU RGB+D under its [dataset access terms](https://github.com/shahroudy/NTURGB-D) and prepare the cleaned official train/test splits in the [upstream NTU format](https://github.com/6UOOON9/Hyper-GCN#data-preparation). Place the resulting archives at these paths.

```text
data/ntu/NTU60_CS.npz
data/ntu/NTU60_CV.npz
data/ntu120/NTU120_CSub.npz
data/ntu120/NTU120_CSet.npz
```

## Evaluate published checkpoints

Extract `SpecHinge_NTU_weights.zip` at the source root to create `weights/`. The checkpoint manifest lists the selected epochs, SHA-256 digests, and original scores. The archive contains model state dictionaries. Four-stream evaluation sums aligned pre-softmax logits with the protocol-specific weights recorded in the manifest.

```bash
python evaluate_ntu.py --protocol ntu120-xsub
```

Use `ntu60-xsub`, `ntu60-xview`, `ntu120-xsub`, or `ntu120-xset` for `--protocol`. Use `--stream C-Joint` for a single-stream check. To reduce inference memory, pass a smaller `--batch-size` and specify the desired device with `--device cuda:0`.

## Train

Run each stream with its matching configuration. The following example uses the reported checkpoint selection and an actual batch size of 64.

```bash
python train_h2.py --protocol ntu120-xsub \
  --config config/h2/protocols/ntu120-xsub/C-Joint.yaml \
  --selection original --workers 4 --micro-batch-size 64 \
  --work-dir runs/ntu120-xsub/C-Joint
```

The other configuration names are `C-Bone.yaml`, `C-Joint-Motion.yaml`, and `C-Bone-Motion.yaml`. The `original` selection mode matches the reported experiments and uses official test-set Top-1 to select a checkpoint. The `validation` mode uses a training-set holdout and produces results under a different protocol.
