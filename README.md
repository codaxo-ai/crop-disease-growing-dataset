# A crop-disease classifier that grows with its data

A team that builds an image classifier for crop diseases never has its final
data set on day one. Photos arrive in batches: first one crop, then others,
then more photos of crops already covered. We simulate four such rounds on
public leaf photos, compare a CNN with a vision transformer, and measure
what each round adds — and what fine-tuning forgets.

This is a study on two real, public data sets. It is not client work, and it
is not a CODAXO deployment.

## The question

Each batch asks: retrain from scratch or only update? Is the new model
better, or just better on the new photos? Which classes are still weak? We
answer with a versioned manifest, a fixed test set, and both strategies run
side by side.

**This is not an agronomic diagnosis tool.** A real one needs field
validation with agronomists, on local crops and local photos.

## The data

- **iBean**: bean leaves photographed in the field with smartphones in
  Uganda, labeled by NaCRRI experts.
  [GitHub](https://github.com/AI-Lab-Makerere/ibean),
  [MIT license](https://github.com/AI-Lab-Makerere/ibean/blob/master/LICENSE),
  credit: Makerere AI Lab. The iBean README links a
  [Hugging Face copy](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
  pinned to one commit, which is what `fetch` downloads. Public data, not
  client work.
- **PlantDoc**: Singh, D., et al. (2020). PlantDoc: A Dataset for Visual
  Plant Disease Detection. CoDS-COMAD 2020.
  [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196),
  [CC BY 4.0](https://github.com/pratikkayal/PlantDoc-Dataset/blob/master/LICENSE.txt).
  We resized the images, merged them with iBean, dropped one class and
  re-split them. The rights in each internet photo are not covered by the
  data set's license, so this repo shows no PlantDoc image. Public data, not
  client work.

Kept: 1,295 iBean and 2,555 PlantDoc images, 30 labels over 14 crops, with
3,065 training and 785 test images. Near-duplicates always stay on one side
of the split, and no photo ever moves between training and test. The
manifest (`manifest.csv`) holds one committed row per image with its hash,
source, label, split, round and duplicate cluster.

![Three bean leaves from iBean, one per class: angular leaf spot, healthy, and bean rust. Images: iBean, Makerere AI Lab, copyright 2020 AIR Lab Makerere University, MIT license.](figures/ibean-examples.webp)

## Results

At the final round, over 3 seeds:

| model | accuracy, mean [min, max] | macro-F1, mean [min, max] | training time | CPU per image |
|---|---|---|---|---|
| ConvNeXt-Tiny (CNN) | 0.8238 [0.8204, 0.8306] | 0.7623 [0.7565, 0.7715] | 138 s | 45 ms |
| Swin-T (transformer) | 0.8191 [0.8153, 0.8217] | 0.7593 [0.7504, 0.7650] | 184 s | 62 ms |

The accuracy and macro-F1 ranges overlap: on this data, at this size, there
is no real difference in accuracy. Cost is clearer: the CNN trained in about
three quarters of the time and ran faster on a CPU. Round by round (seed 0), accuracy goes 0.985, 0.772, 0.801,
0.831 for the CNN and 0.977, 0.785, 0.783, 0.820 for the transformer, while
the classes grow from 3 to 30.

![Test accuracy by round for both models, from 3 bean classes to all 30.](figures/accuracy-by-round.webp)

**Retrain or fine-tune on new data only.** At round 4, fine-tuning scores
0.386 against 0.831 for the CNN and 0.408 against 0.820 for the transformer
on all 30 classes — on the bean classes of round 1 it falls to 0.012 against
0.977 and 0.058 against 0.958. Fine-tuning on new data only forgets. It is
cheaper (47 s against 138 s), but at this scale retraining costs two to
three minutes on a laptop GPU. Retrain on everything.

![Retrain vs fine-tune per round: on earlier classes, fine-tuning collapses while retraining holds.](figures/retrain-vs-finetune.webp)

## Error analysis and limits

- The weak end is the potato and tomato group: early and late blight look
  alike across both crops, and the same pairs our duplicate clusters flagged
  as carrying different labels. Some error is the model; some is very likely
  the labels. An expert review of the confused photos is the next step.
- The source matters most: on validation images the CNN is right 97.0 % of
  the time on iBean field photos and 71.5 % on PlantDoc internet photos.
- Three changes were judged on a held-out validation split and none passed
  the fixed bar. The next gain is likelier to come from the labels and the
  photos than from the recipe.
- Internet photos are not field photos; two sources mean the model may learn
  "which source" rather than "which disease"; GPU training is not bit-exact,
  so the re-train check accepts results within 0.03 of the recorded accuracy
  and macro-F1.

![CNN vs transformer at round 4: accuracy 82.4 % vs 81.9 %, macro-F1 0.762 vs 0.759, training 138 s vs 184 s, CPU 45 ms vs 62 ms per image.](figures/cnn-vs-transformer.webp)

## How to run

Python 3.12 with torch 2.14.1 and torchvision 0.29.1 (CUDA 13.0 builds).
Training needs a CUDA GPU; ours was a 6 GB laptop GPU, and the 42 training
runs took 100 minutes of training time in total.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m cropdx all
.venv/bin/python -m pytest -q
```

`cropdx all` runs `fetch` (downloads both data sets into `data/` and checks
the pinned hashes), `manifest`, `train` (skips runs already in
`results/runs`), `evaluate` and `figures`. The data and the weights are
never committed. Add `--save-weights` to keep every run's checkpoint in
`data/checkpoints/<run>.pt`; it is off by default.

## Full write-up

- English: <https://codaxo.ai/en/insights/crop-disease-classifier-growing-dataset/>
- French: <https://codaxo.ai/fr/insights/crop-disease-classifier-growing-dataset/>

Built by CODAXO. [codaxo.ai](https://codaxo.ai)
