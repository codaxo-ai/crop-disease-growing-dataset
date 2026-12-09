# Third-party material and credits

The code, results and figures that CODAXO made are under the MIT license
(see `LICENSE`). The photos below are not all redistributed: no PlantDoc
image is in this repo.

## iBean

- Source: [GitHub](https://github.com/AI-Lab-Makerere/ibean), under the
  [MIT license](https://github.com/AI-Lab-Makerere/ibean/blob/master/LICENSE).
- Credit: Makerere AI Lab. The bean leaves were photographed in the field in
  Uganda by the Makerere AI Lab with the National Crops Resources Research
  Institute (NaCRRI), and labeled by NaCRRI experts.
- The download links in the iBean README returned an error on 2026-12-07, so
  `fetch` uses the [Hugging Face copy](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
  that the same README links, pinned to one commit: `27aa014ce09b1931e5a6f58112d4a66e0eddb69c5`.
- `figures/ibean-examples.webp` contains three iBean photos. Their full text:

  ```
  MIT License

  Copyright (c) 2020 AIR Lab Makerere University

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```

## PlantDoc

- Source: [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset), under
  [CC BY 4.0](https://github.com/pratikkayal/PlantDoc-Dataset/blob/master/LICENSE.txt).
- Citation: Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., Batra, N.
  (2020). PlantDoc: A Dataset for Visual Plant Disease Detection. CoDS-COMAD
  2020, ACM, 249–253. DOI
  [10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196).
- Changes made here: the images were resized, merged with iBean, re-split by
  patient-style clusters, and the "two-spotted spider mites" class (2 images)
  was dropped. No PlantDoc image is in this repo.

## Pretrained weights

The code loads these ImageNet weights. torchvision downloads them at run
time; they are not included here.

- `torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1`
  ([source page](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html)).
  Paper: Liu, Z., et al. (2022). A ConvNet for the 2020s. CVPR 2022.
  [arXiv:2201.03545](https://arxiv.org/abs/2201.03545).
- `torchvision.models.Swin_T_Weights.IMAGENET1K_V1`
  ([source page](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.swin_t.html)).
  Paper: Liu, Z., et al. (2021). Swin Transformer: Hierarchical Vision
  Transformer using Shifted Windows.
  [arXiv:2103.14030](https://arxiv.org/abs/2103.14030).

torchvision code is
[BSD-3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE).
The weight files state no licence of their own. The
[torchvision documentation](https://docs.pytorch.org/vision/stable/models.html)
says the pre-trained models may have their own licenses or terms and
conditions derived from the dataset used for training, and that it is your
responsibility to determine whether you have permission to use them.
