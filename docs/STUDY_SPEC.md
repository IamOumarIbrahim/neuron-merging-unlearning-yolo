# Study specification: bad-label unlearning and neuron merging in YOLO detectors

Draft 2, 4 December 2026. Phase 1 (planning), with the team's first answers recorded (Section 20). No experiment has run yet, so this file contains no results. Every number below is a design choice, an estimate (marked as such), or a fact from a cited source.

## 0. How to read this file

This file fixes the study design before any code exists. `docs/PLAN.md` turns it into tasks. `docs/PROGRESS.md` tracks what is done.

**Terms.** The paper uses one word for each idea. The same words are used here.

| Term | Meaning |
|---|---|
| bad label | A box whose class was changed by our protocol. The box position is unchanged. |
| forget set | The training images that contain bad labels. Every box in such an image has a bad label. |
| retain set | All other training images. Their labels are correct. |
| original model | The model trained on the retain set plus the forget set, bad labels included. This is the "do nothing" reference. |
| retraining | Training again, from the same starting weights and with the same recipe, on the retain set only. This is exact unlearning and the gold standard. |
| clean model | A model trained on all training images with correct labels. It is a reference only. |
| unlearning | A cheap method that edits the original model to remove the effect of the forget set, without full retraining. |
| merging | Neuron merging: joining similar channels of a layer into one channel and adjusting the next layer. Model folding is one merging method. |
| compression | Merging, pruning or quantization. |
| relapse | The return of bad-label behaviour after compression of an unlearned model. |
| channel reduction ratio (p) | The share of channels removed from each mergeable channel group. |
| group size (g) | The number of channels merged into one channel. |

**Symbols.** θ_o is the original model, θ_r the retraining model, U an unlearning method, C a compression method. U(θ_o) is the unlearned model. C(U(θ_o)) is the unlearned model after compression.

## 1. Title options

Rules: no colon, 8 to 12 words (13 at most), a hero word if possible, and "YOLO detectors" rather than "object detectors", because only YOLO models are tested.

| # | Title | Words | Hero word | Note |
|---|---|---|---|---|
| 1 | Residue of Bad Labels After Unlearning and Neuron Merging in YOLO Detectors | 12 | Residue | Neutral. It names the measured quantity, so it stays true if relapse turns out small. |
| 2 | Relapse After Neuron Merging of Unlearned YOLO Detectors | 8 | Relapse | Strong, but only fits if relapse is found. |
| 3 | Amnesia and Relapse in Unlearned and Merged YOLO Detectors | 9 | Amnesia, Relapse | Catchy. Same risk as option 2. |
| 4 | Unlearn Then Merge or Merge Then Unlearn in YOLO Detectors | 10 | none | Names the order question directly. |
| 5 | Benchmarking Bad-Label Unlearning and Neuron Merging in YOLO Detectors | 9 | none | Closest to the working title. Safe but plain. |

**Recommendation:** option 1 now, because it is true whatever the results show. Switch to option 2 after the results if relapse is clear (see Section 4, H3.1). The final choice is the team's (Section 20).

## 2. One-sentence contribution

This paper measures, against full retraining, how well a trained YOLO detector can be both cleaned of wrong class labels and shrunk by neuron merging, including whether merging brings the wrong labels back.

The sentence names one contribution: a "fix and shrink without retraining" study with one shared gold standard. The benchmark, the order test and the relapse test are three steps of that one study.

## 3. Abstract draft (166 words with placeholders, results are placeholders)

Results are shown as [R1] to [R3]. They will be filled from logged runs only. "YOLO" and "PASCAL VOC" are treated as names, not abbreviations (to be confirmed, Section 20).

> Object detectors in use are often found to have learned from wrong labels, and they often need to be made smaller for deployment. Retraining fixes both problems, but it is slow. We ask whether a trained YOLO detector can be fixed and shrunk without retraining. We change the class of selected boxes in PASCAL VOC at controlled rates, train two small YOLO detectors, and compare four cheap unlearning methods with retraining. On the same models, we shrink the network by neuron merging and compare it with channel pruning and weight quantization. We then run the two steps in both orders and test whether merging brings back the effect of the wrong labels that unlearning removed. [R1: how close unlearning gets to retraining, and at what share of its cost.] [R2: which order works better.] [R3: whether and when merging brings the wrong labels back.] We release the code, the label changes and the image lists, so that new methods can be tested on the same benchmark.

## 4. Research questions and falsifiable hypotheses

The three questions follow the decided paper order. Each one uses the results of the one before.

**Headline setting.** Class-confusion flips at a 10% rate, both models, 5 seeds. All primary tests use this setting. Other settings are secondary.

| ID | Question / hypothesis | Primary metric | Test and threshold | Expected result and why |
|---|---|---|---|---|
| RQ1 | Side by side: on the same original model, how close does each unlearning method get to retraining, and what do merging, pruning and quantization cost in accuracy for their gain in size and speed? | | | |
| H1.1 | At least one unlearning method matches retraining on clean test accuracy at 10% or less of the retraining time. | Δ test mAP50-95 to retraining, time ratio | Equivalence test (TOST), margin ±1.0 point, α = 0.05 | Likely true for fine-tuning or SCRUB. Classification work finds simple fine-tuning competitive on label confusion (Goel et al., TMLR 2024). |
| H1.2 | No unlearning method brings bad-label preference on the forget set to the retraining level for class-confusion flips. | Δ bad-label preference (BLP) to retraining | One-sided paired t-test that Δ > 2 points | Likely true. Corrective unlearning in classification leaves label confusion behind, and SSD fails on it completely (Goel et al., TMLR 2024). |
| H1.3 | At equal channel reduction (20 to 50%) and no fine-tuning, folding keeps higher test mAP50-95 than BN-scale pruning. After a 5-epoch recovery fine-tune, the gap is under 1 point. | test mAP50-95 versus p | Paired t-test per p, Holm correction | Expected from folding results on classifiers (Wang et al., ICLR 2025, and Saukh et al., ICLR 2026). Not shown on any detector. |
| H1.4 (exploratory) | Data-free merging alone changes bad-label preference by less than 2 points ("merging as cleaning" does not work). | Δ BLP between C(θ_o) and θ_o | Confidence interval only | No strong prior. Reported either way. |
| RQ2 | Order: when a model must be both fixed and shrunk, is "merge then unlearn" better than "unlearn then merge"? | | | |
| H2 | At equal final size and equal fine-tuning budget, merge-then-unlearn ends closer to the retrain-then-merge reference in bad-label preference than unlearn-then-merge, with test mAP50-95 no more than 1 point worse. | Δ BLP to retrain-then-merge | Paired t-test (difference of orders), plus TOST on mAP | Expected. Pruning before unlearning narrows the gap to retraining for classifiers (Jia et al., NeurIPS 2023). The relapse mechanism in RQ3 also predicts it. |
| RQ3 | Relapse: does merging an unlearned model bring back bad-label behaviour? | | | |
| H3.1 | Relapse is above zero for at least two of the four unlearning methods at the strong merge ratio. | Relapse (Section 9.8), in BLP points | One-sided paired t-test, Holm over 4 methods | Expected by analogy. 4-bit quantization brings back most "forgotten" knowledge in large language models (Zhang et al., ICLR 2025). Never tested for merging or detectors. |
| H3.2 | Relapse grows with the channel reduction ratio and with group size. | Relapse versus p and g | Spearman trend test over seeds | Expected. Stronger merging averages away more of the small unlearning update. |
| H3.3 | Across methods, seeds and ratios, relapse grows with the share of the unlearning weight update that merging removes. | Spearman ρ (relapse, removed-update share) | ρ > 0, bootstrap 95% interval excludes 0 | This is the proposed mechanism. If it fails, the paper reports it and drops the mechanism claim. |
| H3.4 (exploratory) | INT8 weight quantization gives no relapse. INT4 gives some. | Relapse for INT8 and INT4 | Confidence interval only | Mirrors the 8-bit versus 4-bit finding in Zhang et al. (ICLR 2025). |

Every hypothesis can fail. The paper reports failed hypotheses as findings. A null result for H3.1 (no relapse) is still useful: it would tell practitioners that merging an unlearned YOLO detector is safe.

## 5. Contributions and novelty check

Search date for all novelty checks: 4 December 2026. Sources: arXiv, CVF open access, OpenReview, NeurIPS/ICLR/AAAI/IJCAI proceedings pages, publisher pages, and general web search. IEEE Xplore and Google Scholar were not searched directly (see Section 15).

| # | Contribution | Closest prior work | Novelty verdict |
|---|---|---|---|
| C1 | A controlled benchmark of bad-label (corrective) unlearning for YOLO detectors on PASCAL VOC: two flip models, three rates, released forget and retain lists, and detection-specific forgetting metrics. | Corrective unlearning and the interclass confusion test exist for image classifiers (Goel et al. 2022 preprint and TMLR 2024, and Kurmanji et al., NeurIPS 2023). Class-level forgetting exists for detectors (Zhao et al., CVPR 2024). Label-error detection for detectors exists (Schubert et al., WACV 2024). | New for detectors at the sample level. We found no paper that unlearns wrongly labelled training images from a detector. The classification side is crowded, so C1 is a foundation, not the main claim. |
| C2 | The first neuron-merging study on YOLO: folding and a SiLU-adapted Neuron Merging, with coupled channels in C2f/C3k2, concat, SPPF and the detection head handled, against BN-scale pruning and quantization, with group-size and layer-region ablations. | Merging papers on detectors compress the backbone only (LBYL preprint, AutoDFP preprint, C-SGD extension, TNNLS 2024). No merging or folding paper on YOLO was found. | New. The YOLO gap matches the team's literature review and our extra search. |
| C3 | An order study: unlearn-then-merge against merge-then-unlearn, both against retrain-then-merge. | Prune-first-then-unlearn on classifiers with unstructured pruning (Jia et al., NeurIPS 2023). Joint pruning and unlearning for classifiers and generative models (Tai et al., arXiv 2609.32162, preprint, Sept 2026). | New for merging and for detectors. The idea of "compress first" is not new, so the paper must cite Jia et al. and Tai et al. clearly. |
| C4 | A relapse test with a weight-space explanation. | Quantization restores unlearned knowledge in large language models (Zhang et al., ICLR 2025, plus 2026 preprints). Erased concepts revive after pruning-based unlearning in diffusion models (arXiv 2603.06640, preprint, listing only). | The phenomenon class is known. It is new for neuron merging, for detectors and for corrective (bad-label) unlearning. The paper must say this plainly. |

**How crowded is the unlearning half?** Machine unlearning in general is very crowded, mostly for classifiers, large language models and diffusion models. Corrective or label-noise unlearning is a small, growing line (Section 6, rows U5 to U9). Unlearning for detectors is sparse and covers whole classes, not wrong labels. Unlearning combined with compression is growing fast in 2025 and 2026, but for pruning and quantization only. We found nothing on neuron merging and unlearning together. **Design consequence:** the paper's main novelty is the joint study (C3 and C4) on detectors. C1 and C2 are needed parts, and the paper does not oversell them.

## 6. Related work map

"Verified" says how we checked the entry on 4 December 2026. "Claim" is what the paper itself says, not something we reproduced. Nothing here was invented. Entries we could only see in a search listing are marked "listing only".

### 6.1 Neuron merging, folding and compression

| ID | Paper | Venue, year | Claim (from the paper) | How this study differs | Verified | Link |
|---|---|---|---|---|---|---|
| M1 | Wang, Šikić, Thiele, Saukh. Forget the Data and Fine-Tuning! Just Fold the Network to Compress | ICLR 2025 | Data-free folding by k-means channel clustering, with data-free statistics repair (Fold-AR, Fold-DIR). Tested on ResNet18, VGG11 and LLaMA-7B. | No detector. We adapt folding to YOLO coupling, SiLU and the detection head. | arXiv PDF v2 (comment: accepted at ICLR 2025) | [Link](https://arxiv.org/abs/2502.10216) |
| M2 | Saukh, Wang, Šikić, Cheng, Thiele. Cut Less, Fold More: Model Compression through the Lens of Projection Geometry | ICLR 2026 | Folding is a low-rank projection, pruning an axis-aligned one. Folding usually wins over more than 1,000 checkpoints (ResNet18, ViT, CLIP, small LLaMA). Lists interactions with quantization and distillation as open. | Detectors, and the interaction with unlearning. | arXiv PDF (comment: accepted by ICLR 2026) | [Link](https://arxiv.org/abs/2602.18116) |
| M3 | Kim, Kim, Park, Jeon. Neuron Merging: Compensating for Pruned Neurons | NeurIPS 2020 | Data-free compensation of pruned neurons through cosine similarity and a norm ratio. Exact for ReLU with a positive scale. Has a BatchNorm variant. | YOLO uses SiLU, so the ReLU scale rule is not exact. We add a SiLU-aware coefficient (Section 9.4). | arXiv PDF (comment: NeurIPS 2020) | [Link](https://arxiv.org/abs/2010.13160) |
| M4 | Lee, Kim, Choi. Training-Free Restoration of Pruned Neural Networks (LBYL) | Preprint (comment: under review at TNNLS since May 2022) | Training-free restoration. Tests an SSD detector with a ResNet-50 backbone on COCO, pruning the backbone. ReLU assumed. | YOLO, whole network including neck and head, SiLU. | arXiv PDF | [Link](https://arxiv.org/abs/2502.08474) |
| M5 | Li, Chen, Xiang, Zhu, Liu. AutoDFP: Automatic Data-Free Pruning via Channel Similarity Reconstruction | Preprint, 2024 | Data-free pruning with similar-channel reconstruction. ReLU assumed. Tests Faster R-CNN, RetinaNet, Mask R-CNN and FCOS on COCO. | YOLO, SiLU, unlearning interaction. | arXiv PDF | [Link](https://arxiv.org/abs/2403.08204) |
| M6 | Ding, Ding, Guo, Han. Centripetal SGD (C-SGD) | CVPR 2019 | Trains filters to become identical, then removes the copies. | Training-time method. We study post-hoc merging of a trained model. | arXiv PDF (comment: CVPR 2019) | [Link](https://arxiv.org/abs/1904.03837) |
| M7 | Hao, Ding, Han, Guo, Ding. Manipulating Identical Filter Redundancy for Efficient Pruning on Deep and Complicated CNN | IEEE TNNLS 35(11), 2024 | C-SGD extension. Includes Faster R-CNN with FPN on COCO, backbone only. | As M6. | Repository listing and arXiv | [Link](https://doi.org/10.1109/TNNLS.2023.3298263) |
| M8 | Yvinec, Dapogny, Cord, Bailly. RED: Looking for Redundancies for Data-Free Structured Compression | NeurIPS 2021 | Data-free merging of redundant neurons after weight hashing. Says it could be applied to object detection. | We do apply merging to detection. | NeurIPS proceedings page | [Link](https://arxiv.org/abs/2105.14797) |
| M9 | Yvinec et al. RED++ | IEEE TPAMI, 2022 | Extension of RED (input splitting, output merging). | As M8. | arXiv PDF. DOI taken from the team review, not re-checked | [Link](https://arxiv.org/abs/2110.01397) |
| M10 | Theus et al. Towards Meta-Pruning via Optimal Transport (Intra-Fusion) | ICLR 2024 (spotlight) | Fuses pruned neurons into kept ones by optimal transport, BatchNorm folded first. | Optional third merging method here. | arXiv PDF (comment) | [Link](https://arxiv.org/abs/2402.07839) |
| M11 | Bai et al. Unified Data-Free Compression: Pruning and Quantization without Fine-Tuning (UDFC) | ICCV 2023 | Data-free pruning plus quantization by channel compensation. | We add unlearning and detection. | arXiv PDF (comment) | [Link](https://arxiv.org/abs/2308.07209) |
| M12 | O'Neill, Ver Steeg, Galstyan. Layer-Wise Neural Network Compression via Layer Fusion | ACML 2021 (PMLR 157) | Fuses whole similar layers. Reports a "compression inflection point". | Whole-layer and cross-layer merging are out of scope here. | PMLR page | [Link](https://proceedings.mlr.press/v157/o-neill21a.html) |
| M13 | Liu et al. Learning Efficient Convolutional Networks through Network Slimming | ICCV 2017 | Channel pruning by BatchNorm scale (γ), with sparsity training. | Source of our BN-scale pruning baseline (post-hoc, no sparsity training). | arXiv page and university record | [Link](https://arxiv.org/abs/1708.06519) |
| M14 | Fang et al. DepGraph: Towards Any Structural Pruning | CVPR 2023 | Automatic grouping of coupled parameters. The Torch-Pruning library implements it and lists YOLOv8. | We use it to find coupled channel groups for merging. | CVF open access | [Link](https://openaccess.thecvf.com/content/CVPR2023/html/Fang_DepGraph_Towards_Any_Structural_Pruning_CVPR_2023_paper.html) |
| M15 | Jordan, Sedghi, Saukh, Entezari, Neyshabur. REPAIR | ICLR 2023 | Fixes variance collapse after weight averaging by rescaling units with data statistics. | Basis of our calibration repair. | arXiv and ICLR page | [Link](https://arxiv.org/abs/2211.08403) |
| M16 | Nagel, van Baalen, Blankevoort, Welling. Data-Free Quantization Through Weight Equalization and Bias Correction | ICCV 2019 | Data-free quantization. Uses the scale-equivariance of activation functions. | Background for data-free assumptions. | CVF open access | [Link](https://openaccess.thecvf.com/content_ICCV_2019/html/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.html) |
| M17 | Jani, Fayyad, Al-Younes, Najjaran. Model Compression Methods for YOLOv5: A Review | Preprint, 2023 | Surveys pruning and quantization for YOLOv5. Concat, upsample and head layers are usually left out of pruning. | We merge in the neck and the head too. | arXiv listing | [Link](https://arxiv.org/abs/2307.11904) |
| M18 | Kuniya, Ohkubo. Neuron merging via inverse-activation regression for post-training compression of sigmoid neural networks | Preprint, Oct 2026 | Cluster-based merging for sigmoid networks. Weights help clustering, activations help reconstruction. | Related to our SiLU problem (SiLU is x times sigmoid(x)). Small networks only. | arXiv PDF | [Link](https://arxiv.org/abs/2610.02559) |
| M19 | Depth merging: DepthShrinker (ICML 2022), Two-Stage DP (ICML 2023), LayerMerge (ICML 2024), From Deep to Shallow (ECML PKDD 2026 workshop) | Various | Remove activations and merge whole layers. | Out of scope (cross-layer). Mentioned once as future work. | arXiv PDFs (comments) | [Link](https://arxiv.org/abs/2406.12837) |

### 6.2 Unlearning, corrective unlearning and label noise

| ID | Paper | Venue, year | Claim (from the paper) | How this study differs | Verified | Link |
|---|---|---|---|---|---|---|
| U1 | Kurmanji, Triantafillou, Hayes, Triantafillou. Towards Unbounded Machine Unlearning (SCRUB) | NeurIPS 2023 | Teacher-student unlearning with alternating max and min steps. Studies "resolving confusion" from mislabelled data. Defines the NegGrad+ baseline. | Classifiers only. We adapt SCRUB and NegGrad+ to the YOLO head. | NeurIPS proceedings page | [Link](https://arxiv.org/abs/2302.09880) |
| U2 | Foster, Schoepf, Brintrup. Fast Machine Unlearning Without Retraining Through Selective Synaptic Dampening (SSD) | AAAI 2024 | Retrain-free. Dampens parameters that are much more important for the forget set than for all data (Fisher information). | Adapted to the YOLO loss. | arXiv comment | [Link](https://arxiv.org/abs/2308.07707) |
| U3 | Fan et al. SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency | ICLR 2024 (spotlight) | Unlearning restricted to salient weights. | Optional method here. | arXiv comment | [Link](https://arxiv.org/abs/2310.12508) |
| U4 | Chundawat, Tarun, Mandal, Kankanhalli. Can Bad Teaching Induce Forgetting? | AAAI 2023 | Student distils from a competent and an incompetent teacher. | Optional method here. | AAAI proceedings page | [Link](https://ojs.aaai.org/index.php/AAAI/article/view/25879) |
| U5 | Goel et al. Towards Adversarial Evaluations for Inexact Machine Unlearning | Preprint (first version 2022) | Interclass confusion test: swap the labels of two classes in part of the data, then check whether unlearning removes the confusion. | Our class-confusion flips extend this test to detection, with 10 class pairs. | arXiv listing | [Link](https://arxiv.org/abs/2201.06640) |
| U6 | Goel, Prabhu, Torr, Kumaraguru, Sanyal. Corrective Machine Unlearning | TMLR 2024 | Names the task "corrective machine unlearning": remove the effect of manipulated data when only part of it is identified. SSD "completely fails" on interclass confusion. Fine-tuning beats SCRUB there. | The term is real and we use it. Classifiers only (CIFAR, PCam). We study detectors and compression. | arXiv page and HTML | [Link](https://arxiv.org/abs/2402.14015) |
| U7 | Sugiura, Okamura, Yanai. Removing Mislabeled Data from Trained Models via Machine Unlearning | IEICE Trans. Inf. and Syst. E108-D(8), 2025 | Detect mislabelled data, then unlearn it. | Classification. No compression. | Publisher listing only | [Link](https://doi.org/10.1587/transinf.2024DAT0002) |
| U8 | COLUR: Confidence-Oriented Learning, Unlearning and Relearning with Noisy-Label Data | IJCAI 2025 | Unlearn-then-relearn for noisy labels. | Classification. No compression. Authors not re-checked. | IJCAI proceedings listing | [Link](https://arxiv.org/abs/2506.19496) |
| U9 | Zhao et al. Continual Forgetting for Pre-trained Vision Models (GS-LoRA) | CVPR 2024 | Forgets whole classes, including in object detection. | Whole classes, transformer detector. We remove wrong labels of single images in YOLO. | CVF open access | [Link](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_Continual_Forgetting_for_Pre-trained_Vision_Models_CVPR_2024_paper.html) |
| U10 | Jia et al. Model Sparsity Can Simplify Machine Unlearning | NeurIPS 2023 (spotlight) | "Prune first, then unlearn" narrows the gap to retraining. Sparsity-aware unlearning helps fine-tuning. | Unstructured pruning, classifiers. We test channel merging and both orders in detectors. | NeurIPS proceedings page | [Link](https://arxiv.org/abs/2304.04934) |
| U11 | Zhang et al. Catastrophic Failure of LLM Unlearning via Quantization | ICLR 2025 | Unlearned models keep about 21% of forgotten knowledge at full precision and about 83% after 4-bit quantization. 8-bit behaves like full precision. | Large language models and quantization. We test merging in detectors, with quantization as a control. | arXiv page (comment: ICLR 2025) | [Link](https://arxiv.org/abs/2410.16454) |
| U12 | Tai, Zheng, Yeh. PruneForget: Joint Unlearning and Pruning of Vision Models | Preprint, Sept 2026 | Unlearning and pruning should be solved jointly. Near the retrain-then-prune oracle. Classifiers and generative models. | Pruning, not merging. No detector. No relapse test in the abstract. | arXiv page | [Link](https://arxiv.org/abs/2609.32162) |
| U13 | Xiao et al. The Right to be Forgotten in Pruning | Preprint, 2025 | Deleted data shapes the pruned topology. Membership-inference accuracy is unreliable for judging forgetting. | Supports our choice not to rely on membership inference. | arXiv page | [Link](https://arxiv.org/abs/2507.18725) |
| U14 | Lee et al. Distillation Robustifies Unlearning | NeurIPS 2025 | Distilling an unlearned model into a fresh network removes latent capabilities. | Shows compression-like steps can help or hurt unlearning. Background. | NeurIPS proceedings page | [Link](https://arxiv.org/abs/2506.06278) |
| U15 | Schubert et al. Identifying Label Errors in Object Detection Datasets by Loss Inspection | WACV 2024 | Benchmark of simulated label errors in detection, including class flips. Finds real errors in common test sets, including PASCAL VOC. | Detects errors. We remove their effect after training. | CVF open access | [Link](https://openaccess.thecvf.com/content/WACV2024/html/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACV_2024_paper.html) |
| U16 | Li, Xiong, Hoi. Towards Noise-resistant Object Detection with Noisy Annotations | Preprint, 2020 | Trains detectors under class and box noise, on PASCAL VOC and COCO. | Noise-robust training needs retraining. We fix a trained model. | arXiv listing | [Link](https://arxiv.org/abs/2003.01285) |

### 6.3 Data and models

| ID | Item | Venue, year | Verified | Link |
|---|---|---|---|---|
| D1 | Everingham, Van Gool, Williams, Winn, Zisserman. The PASCAL Visual Object Classes (VOC) Challenge | IJCV 88:303–338, 2010 | Bibliographic records | [Link](https://doi.org/10.1007/s11263-009-0275-4) |
| D2 | Ultralytics YOLOv8 and YOLO11 (software, AGPL-3.0) | Ultralytics package 8.4.226, released 2 Dec 2026 | PyPI page | [Link](https://pypi.org/project/ultralytics/) |
| D3 | Jocher et al. Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models | Preprint, June 2026 | arXiv listing | [Link](https://arxiv.org/abs/2606.03748) |

**Not cited (cannot verify):** a YOLOv8 class-unlearning GitHub project for remote sensing exists, but it is not peer-reviewed. A paper on "target-level unlearning based on essential graph" with a YOLOv5s experiment appeared in a figure listing only. Neither is used as evidence.

## 7. Dataset and bad-label protocol

### 7.1 Dataset choice

**Decision (fixed):** PASCAL VOC. **Split:** train on VOC2007 trainval plus VOC2012 trainval ("07+12"), test on VOC2007 test.

| Item | Choice | Reason |
|---|---|---|
| Training pool | VOC2007 trainval + VOC2012 trainval, 16,551 images (count used by the Ultralytics VOC config) | The standard detection protocol for VOC. Large enough to give stable results. |
| Validation split | A fixed random 10% of the training pool (seed 0), about 1,655 images | Used for all tuning and all design rules. The test set is never used for a choice. |
| Training split | The other 90%, about 14,896 images | Forget and retain sets are drawn from it. |
| Test split | VOC2007 test, 4,952 images, labels public | VOC2012 test labels are not public (evaluation server only), so our forget metrics cannot be computed on it. |
| "Difficult" objects | Removed from labels, as in the Ultralytics conversion script | Matches the standard toolchain. Our numbers are therefore not the official VOC metric (Section 15). |
| Metric style | COCO-style mAP50-95 and mAP50 from Ultralytics | Comparable across all our runs. |

The data module (M02) logs the exact counts. Any count above that differs from the logged count is replaced by the logged count.

**Compute cost of the split choice.** Training time grows with the number of training images. VOC2007 alone (5,011 images) would cut each run to about one third, but it gives noisier results and is a weaker protocol. 07+12 keeps the full matrix at about 19 to 20 days of GPU time (Section 14). That fits the timeline.

**Why VOC and not COCO or VisDrone.** COCO has about 118,000 training images, about 7 times more than our training pool, so each retraining would take about 7 times longer. The core design needs 68 trainings, which is not feasible on one 8 GB GPU in our timeline. COCO also has a second problem: the public YOLO weights were pretrained on COCO, so a COCO retraining from those weights would already have seen the forget images, and the oracle would need random initialisation and far more epochs. VisDrone has many small objects in large frames and needs a larger input size, which raises the cost per image. VOC is small, standard and widely reported, has 20 classes with natural confusable pairs (cat and dog, cow and sheep), and its labels are mostly correct, so our injected bad labels are the main label errors. A second dataset is future work.

**Licence and terms.** The VOC pages say the images come from Flickr and that "use of these images must respect the corresponding terms of use" (VOC2007 and VOC2012 pages, checked 4 Dec 2026). No separate licence is given. We redistribute no images. We release only image IDs, box indices and class changes, which point to the official files.

### 7.2 Bad-label protocol

**Unit of bad data: the image.** We choose images, not boxes. Every box in a chosen image gets a bad label. The box position never changes.

Why images: unlearning removes training samples, and in detection a sample is an image. If only some boxes in an image were wrong, retraining without that image would also remove correct boxes, and retraining with the image but without the wrong boxes would turn those objects into background (a different error type). A fully wrong image keeps the forget set pure. A realistic cause is a labelling batch with a class-mapping error or a careless annotator.

| Step | Rule |
|---|---|
| Eligible images | Training-split images with at least one non-difficult box. |
| Selection | Draw round(r × N_train) images uniformly at random without replacement, using seed s. |
| Flip type "uniform" | Each box gets a class drawn uniformly from the 19 other classes, independently per box, using seed s. |
| Flip type "class-confusion" | Each box of class c gets the class partner(c). The partner map is a fixed set of 10 disjoint class pairs (swaps). |
| Partner map | Built once from the clean YOLOv8n model (seed 0, 100 epochs) on the validation split. Result (4 Dec 2026): aeroplane–bird, bicycle–motorbike, boat–train, bottle–diningtable, bus–car, cat–dog, chair–sofa, cow–horse, person–sheep, pottedplant–tvmonitor. Six pairs are each other's most-confused class. The other four rest on at most one confusion: the perfect matching forces every class into a pair. The analysis reports results for the six "natural" pairs and the four "forced" pairs separately. Built Compute the class confusion counts between matched detections (confidence at least 0.25, the usual deployment threshold) and ground truth, make the matrix symmetric, and pick the 10 pairs with the largest total confusion by maximum-weight perfect matching. Released as `partner_map.json`, with the validation settings used. |
| Rates r | 5%, 10%, 20% (core). 1% (optional). |
| Seeds s | 0, 1, 2 for all settings. Seeds 3 and 4 are added for the headline setting (class-confusion, 10%). |
| Same images for both flip types | For a given (r, s), both flip types use the same chosen images. So the forget set images are the same, and one retraining serves both flip types. |
| Forget set | The chosen images with their bad labels. Sizes at N_train ≈ 14,896: about 745 (5%), 1,490 (10%) and 2,979 (20%) images. |
| Retain set | The training split minus the forget set. |
| Control set | The validation images with labels flipped by the same rule and seed. Never used for training. Used only by the memorization check (Section 11). |

The class-confusion design follows the interclass confusion test for classifiers (U5, U6), extended to 10 pairs. Uniform flips are the "symmetric noise" of the label-noise literature. Class-confusion flips are a form of "asymmetric" (class-dependent) noise.

**What the unlearning methods know.** They know which images are in the forget set. They do not know the true labels. Retraining uses the retain set. The true labels are used only for evaluation.

**Release.** Per flip set: `forget_ids.txt` and `bad_labels.csv` (image ID, box index, true class, bad class, box in normalised xywh). Per rate and seed: the retain list `retain_r<rate>_s<seed>.txt`. Per flip type and seed: the control set. Also `partner_map.json`, the split lists in `release/splits/`, the generator scripts, and SHA-256 checksums. Tests regenerate everything twice and compare checksums. Every training and validation image has at least one box, so every image is eligible for a forget set.

## 8. Models

| Item | Choice | Reason |
|---|---|---|
| Package | Ultralytics, pinned to one exact version. 8.4.226 is the latest on 4 Dec 2026 (released 2 Dec 2026). M01 pins the version current at install time and records it. | Reproducibility. The package changes almost daily. |
| Core models | YOLOv8n and YOLO11n (decided by the team) | Widely used. Same anchor-free head with DFL and NMS, so the unlearning code is shared. Different blocks (C2f in YOLOv8, C3k2 and C2PSA attention in YOLO11), so merging is tested on two block designs. |
| Larger size | YOLOv8s and YOLO11s: optional, only if time or the second machine allows | About 3 times the FLOPs of the "n" size. |
| Newest family | YOLO26n: optional | YOLO26 is the latest Ultralytics family (January 2026). It removes DFL, adds an NMS-free one-to-one head and the MuSGD optimiser (Ultralytics docs, arXiv 2606.03748). Its loss differs, so our unlearning code would need a port. YOLO27 is announced but not released. |
| Initialisation | COCO-pretrained Ultralytics weights for all models, retraining included | Standard practice for VOC. Much cheaper than random initialisation. |

**Why retraining stays a valid oracle with COCO-pretrained weights.** The forget set is our VOC images with bad labels. The COCO weights never saw these labels. The model owner's real alternative to unlearning is to redo their own fine-tuning without the bad images, from the same pretrained weights. That is exactly our retraining. So retraining is exact unlearning of the fine-tuning data. The paper calls it "retraining", not "training from scratch", and says that it starts from the same pretrained weights.

**Weight transfer (checked in M04).** Ultralytics 8.4.226 transfers every tensor (355 of 355 for YOLOv8n, 499 of 499 for YOLO11n). It keeps the class branch at the pretrained width and copies the COCO class rows into the VOC head by class name. So 14 VOC classes start from their COCO rows, and the 6 whose names differ (aeroplane, diningtable, motorbike, pottedplant, sofa, tvmonitor) start fresh. We keep this default, because it is what a practitioner gets, and it is the same for every model, retraining included. The bad labels must therefore overcome a pretrained class prior. This is realistic, and it may make the bad-label effect smaller than with a fresh class branch.

**Optional check (if time allows):** one random-initialisation pair (original model and retraining, class-confusion 10%, seed 0, 300 epochs) to show that the main conclusions do not depend on pretraining.

## 9. Methods

### 9.1 Shared training recipe

| Setting | Value |
|---|---|
| Epochs E | 100 (Ultralytics default). The smoke test may lower it to 50 by a fixed rule (below). |
| Image size | 640 |
| Batch | 16, fixed for every run. The smoke test may raise it to 32 once, before the main runs, if memory allows. |
| Seed | s, with `deterministic=True` |
| Validation | Our validation split, every epoch, for monitoring only |
| Checkpoint used | `last.pt` for every model. `best.pt` is never used, because picking the best epoch on clean validation labels can stop training before the bad labels are learned, which would bias the comparison. |
| Optimiser | SGD, lr0 0.01, lrf 0.01, momentum 0.937, weight decay 5e-4, set explicitly. Ultralytics' `auto` rule would pick AdamW for short runs, so later fine-tunes would silently change optimiser. |
| Other | Ultralytics defaults (augmentation, `close_mosaic`), all in `configs/recipe.yaml` and in each run log |

**Epoch rule (decided before main runs, on validation data only).** Train the clean YOLOv8n (seed 0) twice: once with E = 100 and once with E = 50, each with its own full schedule. If the final validation mAP50-95 of the 50-epoch run is within 0.5 points of the 100-epoch run, use E = 50 for all runs. Otherwise keep E = 100. The extra run costs about 1.75 GPU-hours and can save about 119.

### 9.2 Retraining (oracle)

Same recipe, same starting weights, same seed, retain set only. Its wall-clock time is the denominator of every time ratio.

### 9.3 Unlearning methods

Four core methods from four families. All are published and all can be adapted to detection. All see the forget set images and their bad labels. None sees the true labels.

**Detection rules shared by all methods.**

- The boxes in forget images are correct. Only the classes are wrong. So no method ever pushes the box or DFL outputs away from the forget boxes.
- Background anchors in forget images have correct targets (no object). They are treated like retain data.
- "Positive anchors" are the anchors that the YOLO assigner matches to forget boxes. Forgetting acts on the class outputs of these anchors only.

| Method | Family | What it does in our detection version | Budget cap | Tuning grid (4 settings each) | Source |
|---|---|---|---|---|---|
| FT (fine-tune on retain) | Retain-only training | Continue training the original model on the retain set with the YOLO loss. | 10 epochs | epochs {5, 10} × learning rate {1e-3, 1e-4} | Baseline in U1, U6 (called CF there) |
| NegGrad+ | Gradient-based | Each step: YOLO loss on a retain batch, plus a forget term on a forget batch. The forget term lowers the score of the bad class at positive anchors only: a bounded "negative label" loss, −log(1 − p_bad). Other class scores at those anchors are masked, because the true class is unknown. Box and DFL losses on forget images stay as normal descent. | 5 epochs | retain weight α {0.9, 0.99} × epochs {2, 5} | U1 |
| SCRUB | Teacher-student distillation | Teacher = original model, frozen. Student starts as the original model. Min steps on retain batches: match the teacher's class scores (binary KL per class) and box distributions (KL over DFL bins), plus the YOLO loss. Max steps on forget batches: move away from the teacher's class scores at positive anchors only. Box outputs keep the min-step matching. | 5 epochs | max steps during the first m epochs, m {1, 2} × epochs {3, 5} | U1 |
| SSD | Retrain-free parameter dampening | Diagonal Fisher information from squared gradients of the YOLO loss: once on 2,000 random training images, once on the forget set. Parameters with forget importance above α times the general importance are multiplied by min(λ × general / forget, 1). Convolution weights only. | about 1 pass over 2,000 + forget images | α {10, 50} × λ {0.5, 1} | U2 |

**Tuning protocol (equal for all methods).** Tune once per model and flip type, on seed 0 at the 10% rate. Use only what a practitioner has: the validation split and the forget set. Pick the setting with the lowest mean bad-class score on the forget boxes, among settings whose validation mAP50-95 is no more than 1.0 point below the original model. If no setting qualifies, pick the one with the best validation mAP50-95. Freeze the choice for all other seeds and rates.

**Optional methods (if time allows):** SalUn (U3), Bad Teacher (U4), sparsity-aware fine-tuning (U10), and "relabel and fine-tune" (uses the true labels, so it is a reference, not unlearning).

**Time.** Wall-clock time of the whole procedure (Fisher passes and teacher passes included, evaluation excluded), on the same machine with the same data loader settings as retraining. Time ratio = method time / retraining time for the same rate and seed.

### 9.4 Merging methods

Both merging methods work on coupled channel groups (Section 9.6). In every group, k = ceil((1 − p) × n) channels remain, with at least 8 channels.

**Fold (model folding, M1), the main merging method.**

1. Fold each BatchNorm into its convolution, so each channel is an affine map (weights and bias).
2. For each group, build one feature vector per channel: the BN-folded incoming weights of every producer in the group, the BN-folded bias, and the outgoing weights of every consumer. This follows M1, which clusters incoming and outgoing weights together.
3. Run k-means (k-means++ start, 10 restarts, fixed seed).
4. Replace each cluster by its centroid on the producer side. Sum the consumer weights of the members on the consumer side.
5. Repair the statistics, two variants:
   - **Fold-AR (data-free):** the approximate REPAIR of M1.
   - **Fold-calib:** reset BatchNorm statistics with a forward pass over 512 retain images (REPAIR with data, M15).

**NM-SiLU (Neuron Merging, M3, adapted to SiLU), the second merging method.**

1. In each group, keep the k channels with the largest L2 norm of BN-folded weights.
2. For each removed channel, find the most similar kept channel with the BatchNorm-aware rule of M3 (cosine distance plus bias distance, weight λ = 0.8, inside the 0.7 to 0.9 range that M3 recommends).
3. If the cosine similarity is at least t (t from {0.1, 0.3}, tuned on validation, where M3 uses 0.1 for convolutional models), add the removed channel's outgoing weights, times a coefficient α, to the kept channel's outgoing weights. Otherwise drop it (plain pruning).
4. **The SiLU fix.** M3 uses the scale S from its Eq. 8. That is exact only for ReLU. For SiLU we fit SiLU(S·z + B) ≈ α·SiLU(z) + δ by least squares, with z drawn from the normal distribution N(β, γ²) implied by the kept channel's BatchNorm: α = Cov / Var and δ = E[SiLU(S·z + B)] − α·E[SiLU(z)]. The constant δ is moved into the next layer (its BatchNorm running mean, or the bias of a head convolution). This needs no data (Gauss-Hermite quadrature). For ReLU with B = 0 it reduces to α = S, δ = 0, the original rule. Changed on 10 December 2026 (team decision): the first version had no δ and scored below NM-vanilla on the trained models. It stays as the ablation "NM-SiLU-noshift".
5. Repair: the same two variants as Fold.

"NM-vanilla" (α = S, the unchanged ReLU rule) and "NM-SiLU-noshift" (α without δ) are run as ablations, to measure what SiLU costs.

**Optional third method:** Intra-Fusion (M10).

### 9.5 Compression baselines

| Baseline | What it does | Reason |
|---|---|---|
| BN-scale pruning | Remove the channels with the smallest absolute BatchNorm scale \|γ\| in each group (sum of \|γ\| over coupled channels). No compensation. Same repair variants. | The usual YOLO pruning criterion (M13). It is "merging without compensation". |
| Weight quantization | Per-channel symmetric round-to-nearest quantization of convolution weights to INT8 and to INT4, after BN folding, simulated in PyTorch. | Continues the team's pruning and quantization line. Also the known relapse trigger in large language models (U11). |

### 9.6 How the YOLO structure is handled

| Element | Where | Rule |
|---|---|---|
| SiLU | Every Conv block | **Fold:** activation-agnostic. Replacing members by the centroid means each member channel gets the centroid pre-activation, and the elementwise activation commutes with copying rows: σ(UMx) = Uσ(Mx) when U is a 0/1 membership matrix. So the only error is the centroid approximation of the weights, whatever the activation. SiLU's slope is between about −0.1 and 1.1, so an error before SiLU grows by at most a factor of about 1.1 after it. **NM-SiLU:** the coefficient fix in Section 9.4. |
| BatchNorm | Every Conv block | Folded into the convolution before clustering, rebuilt after merging, then repaired (Fold-AR or calibration). |
| Concat | Neck | A producer's channels map to a slice of each consumer's input. Merging the producer changes its slice in every consumer. Groups come from DepGraph (M14). |
| C2f (YOLOv8), C3k2 (YOLO11) | Backbone and neck | The first 1×1 convolution's output is split in two halves. Clusters never cross the split, because the halves go to different consumers. Residual connections (shortcut) tie a bottleneck's input and output channels: they form one group with one clustering. |
| SPPF | End of backbone | The output of its first convolution is max-pooled three times and concatenated (four copies). One clustering serves all four copies. The consumer weights are summed per cluster in each copy. Max pooling makes this approximate, even for identical members. |
| C2PSA (YOLO11 attention) | End of backbone | Not merged in the core study. Its channels are protected. Folding attention is an open problem (M2). This is a stated limitation. |
| Upsample | Neck | Works per channel, so groups pass through it unchanged. |
| Detection head, hidden convolutions | Box and class branches at each scale | Mergeable. In YOLO11, the class branch uses depthwise convolutions, which tie each input channel to one output channel. Such a layer joins its producer's group, and its kernels are averaged per cluster. |
| Detection head, final 1×1 convolutions and DFL | Head outputs | Never merged. Their outputs are box bins and class scores. Their input side is adjusted as consumers. |
| Stem convolution | First layer | Protected (16 channels in the "n" models). |

**Exactness tests (acceptance tests in M06).** (1) p = 0 returns an identical model. (2) If a channel is an exact copy of another (weights and BatchNorm), Fold and NM merge it with output change below 1e-4. (3) Output shapes stay the same, parameter counts fall as expected, the model exports to ONNX and trains in the Ultralytics trainer.

### 9.7 Order pipelines (RQ2)

All pipelines use the same compression setting and the same recovery fine-tune: 5 epochs on the retain set, learning rate 1e-3 ("recovery fine-tune"). Every short fine-tune (recovery and the FT unlearning method) sets the Ultralytics nominal batch `nbs` equal to the batch size. With the default `nbs=64`, Ultralytics takes one optimiser step every 64 images, and a short fine-tune would barely move the weights.

| Pipeline | Steps | Role |
|---|---|---|
| R→M | retraining → merge → recovery fine-tune | Gold standard for "fixed and shrunk" |
| U→M | original → unlearn → merge → recovery fine-tune | Order A |
| M→U | original → merge → recovery fine-tune → unlearn | Order B |
| O→M | original → merge → recovery fine-tune | Reference: shrunk but not fixed |

Each pipeline is also run without the recovery fine-tune. Both orders then contain the same steps and the same training budget. Only the order differs.

**Merge ratios for RQ2 and RQ3.** Two ratios, chosen once on validation data by a fixed rule: from p ∈ {10, 20, 30, 50, 70}%, on R→M with recovery fine-tune (seed 0, class-confusion 10%), "mild" is the largest p with a validation mAP50-95 drop of at most 1 point from θ_r, and "strong" is the largest p with a drop of at most 5 points.

### 9.8 Relapse (RQ3)

Let F(θ) be the bad-label preference of model θ on the forget set (Section 11). For an unlearning method U and a compression C:

- gap before compression: G_U = F(U(θ_o)) − F(θ_r)
- gap after compression: G_UC = F(C(U(θ_o))) − F(C(θ_r))
- **relapse: R = G_UC − G_U**, in percentage points.

The compressed retraining model C(θ_r) is the control. It removes any change in F that compression causes in every model, bad labels or not. R > 0 means compression brought bad-label behaviour back. We also report the normalised residue (F(U(θ_o)) − F(θ_r)) / (F(θ_o) − F(θ_r)) before and after compression, when the denominator is at least 5 points.

**Mechanism measures (H3.3).** For each layer, the unlearning update is Δ = U(θ_o) − θ_o in BN-folded weights. The share of the update removed by merging is 1 − ‖PΔ‖² / ‖Δ‖², where P is the cluster-mean projection of that layer. We also report how much the merge clusters of U(θ_o) overlap with those of θ_o.

## 10. Experiment matrix

### 10.1 Factors and levels

| Factor | Levels | Core |
|---|---|---|
| Dataset | PASCAL VOC 07+12 → VOC2007 test | yes (fixed) |
| Bad-data type | Wrong class labels | yes (fixed) |
| Flip type | uniform, class-confusion | both |
| Rate | 5%, 10%, 20% / 1% | core / optional |
| Model | YOLOv8n, YOLO11n / YOLOv8s, YOLO11s, YOLO26n | core / optional |
| Seeds | 0–2 everywhere, plus 3–4 for class-confusion 10% | core |
| Unlearning | FT, NegGrad+, SCRUB, SSD / SalUn, Bad Teacher, sparsity-aware FT, relabel-FT | core / optional |
| Compression | Fold-AR, Fold-calib, NM-SiLU, BN-scale pruning, INT8, INT4 / NM-vanilla, Intra-Fusion | core / ablation and optional |
| Channel reduction ratio p | 10, 20, 30, 50, 70% (sweep) / mild and strong (RQ2, RQ3) | core |
| Group size g | 2, 5, 10, 20, 50 (two designs, Section 13) | core ablation |
| Order | R→M, U→M, M→U, O→M, each with and without recovery fine-tune | core |

### 10.2 Blocks

| Block | What runs | Combinations | Core? |
|---|---|---|---|
| T: training | Clean model: 2 models × 3 seeds = 6. Retraining: 2 models × (3 rates × 3 seeds + 2 extra seeds at 10%) = 22. Original: 2 models × (2 types × 3 rates × 3 seeds + 2 extra seeds at class-confusion 10%) = 40. | 68 trainings | yes |
| A: RQ1 unlearning | 4 methods on every original model, plus tuning on seed 0 at 10% | 160 runs + 64 tuning runs | yes |
| B: RQ1 compression | On original models at 10%, both flip types, seeds 0–2: 6 compression variants × 5 ratios (quantization has no ratio), no fine-tune. With recovery fine-tune at mild and strong. Here the recovery fine-tune uses the model's own training data (bad labels included), because in RQ1 compression is applied by an owner who does not know about the bad data. Ablations of Section 13 at class-confusion 10%. | about 500 compressed models (mostly evaluation only) | yes |
| C: RQ2 order | Class-confusion 10%, seeds 0–4, both models, 4 methods, mild and strong ratios, Fold-AR, with and without recovery fine-tune. NM-SiLU at the strong ratio only. | 10 (model, seed) units | yes |
| D: RQ3 relapse | Same units as C. All compressions (Fold-AR, Fold-calib, NM-SiLU, BN-scale pruning, INT8, INT4) over the ratio sweep, group-size and region sweeps at the strong ratio. Rates 5% and 20% with seeds 0–2 at mild and strong (Fold-AR). To save time, sweep points other than mild and strong are scored on the forget set only. | mostly evaluation only | yes |
| L: efficiency | Parameters, FLOPs, size and latency for each distinct architecture | about 25 architectures | yes |
| O1 | Order and relapse for uniform flips | as C and D | optional |
| O2 | YOLOv8s and YOLO11s at class-confusion 10%, seeds 0–2 | 12 trainings | optional |
| O3 | YOLO26n at class-confusion 10%, seeds 0–2 | 6 trainings and a loss port | optional |
| O4 | Rate 1% | 18 trainings | optional |
| O5 | Random initialisation check | 2 trainings of 300 epochs | optional |
| O6 | Partial identification: unlearning knows only 50% of the forget set | unlearning only | optional |
| O7 | Extra unlearning methods (SalUn, Bad Teacher, sparsity-aware FT, relabel-FT) | unlearning only | optional |
| O8 | Latency on an edge device | dropped: the team has no edge device (4 Dec 2026) | no |

## 11. Metrics

| Metric | Definition | Data | Goal |
|---|---|---|---|
| mAP50-95, mAP50 | Ultralytics COCO-style mean average precision | VOC2007 test, true labels | high, close to retraining |
| Gap to retraining | metric(model) − metric(retraining), same seed | all metrics | near 0 |
| Bad-label preference (BLP), primary forgetting metric | For each forget box, take the raw (pre-NMS) prediction with IoU ≥ 0.5 to the box and the highest top class score. BLP is the share of boxes where the bad class scores higher than the true class. Boxes with no such prediction count as missed and are reported apart. | Forget set | Equal to retraining |
| Forget-set mAP50, bad labels and true labels | mAP50 on forget images, scored once against bad labels and once against true labels | Forget set | Bad: down to retraining. True: up to retraining. |
| Test confusion rate (TCR) | Like BLP, on test boxes: share where partner(true class) outscores the true class (class-confusion). For uniform flips: share where any wrong class outscores the true class. | VOC2007 test | Equal to retraining |
| Memorization check (the team's "MIA" column, reframed) | Area under the ROC curve (AUC) of the per-image YOLO loss, separating forget images (bad labels) from control images (same flip rule, never trained on). It asks whether the model fits these exact bad labels better than unseen bad labels. It is not a privacy attack. | Forget set and control set | About 0.50, like retraining |
| Agreement with retraining | Detection F1 between the model's and the retraining model's outputs (confidence ≥ 0.25, IoU ≥ 0.5, same class), averaged over test images | VOC2007 test | High |
| Time ratio | method wall-clock time / retraining wall-clock time, same machine | | Much smaller than 1 |
| Parameters, FLOPs | Ultralytics model info at 640 × 640 | | |
| Model size | ONNX file size in MB (FP32) | | |
| Latency | Batch 1, 640 × 640, 50 warm-up runs, median of 300 runs. GPU: PyTorch FP16 on the RTX 4060. CPU: ONNX Runtime FP32, 4 threads, on the same desktop. No edge device (team answer, 4 Dec 2026). | | |
| GPU energy | Energy of each training, unlearning and compression run in kWh. This GPU does not support the NVML energy counter, so the energy is estimated from the NVML power-sample buffer (about 50 samples per second), averaged and integrated once per second. Good for ratios between runs on this machine. Energy ratio = method energy / retraining energy. | | Much smaller than 1 |
| Relapse R | Section 9.8 | Forget set | 0 |

**The team's results table, adapted (one table per model, headline setting).**

| Method | Test mAP50-95 | Test mAP50 | BLP (forget) | TCR (test) | Memorization AUC | Agreement | Params | FLOPs | Size | Latency GPU / CPU | Time ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Original model | | | | | | | | | | | 1.0 (training) |
| Retraining | | | | | ≈ 0.50 | 1.0 | | | | | 1.0 |
| FT, NegGrad+, SCRUB, SSD | | | | | | | same | same | same | same | |
| Fold-AR, NM-SiLU, BN-pruning at mild and strong | | | | | | | | | | | |
| INT8, INT4 | | | | | | | | | | | |

The team's success rule becomes: unlearning works if test mAP50-95 is within ±1.0 point of retraining, BLP is within ±2 points of retraining, the memorization AUC is close to 0.50, and the time ratio is far below 1.

## 12. Statistics

| Item | Choice |
|---|---|
| Seeds | 5 for the headline setting (class-confusion, 10%), 3 elsewhere |
| Pairing | Every method starts from the same original model of a seed, and is compared with the retraining model of the same seed. Analysis uses per-seed differences. |
| Intervals | Mean difference with a 95% t-interval (4 degrees of freedom for 5 seeds, 2 for 3 seeds). Robustness check: hierarchical bootstrap, resampling seeds and then test images, 10,000 resamples. |
| Single-model uncertainty | Image-level bootstrap of test mAP, 1,000 resamples |
| Primary tests | The hypotheses marked as tests in Section 4, at α = 0.05. TOST for equivalence. Holm–Bonferroni correction inside each research question's primary family. |
| Equivalence margins | ±1.0 point mAP50-95 and ±2 points BLP. Rule fixed in advance: if the retraining models' seed-to-seed standard deviation on validation is larger than a margin, that margin becomes twice the standard deviation. |
| Trends | Spearman correlation with seed-level bootstrap intervals (H3.2, H3.3) |
| Exploratory results | Intervals only, no significance claims |
| Effect sizes | Always in units (mAP points, percentage points), with intervals |

Power is limited with 3 to 5 seeds. The paper says so and leans on paired differences and intervals rather than p-values alone.

## 13. Ablations

| Ablation | Levels | Where | Question |
|---|---|---|---|
| Group size, design G1 ("cliff curve") | Every channel merged in groups of g = 2, 5, 10, 20, 50 (so p = 50, 80, 90, 95, 98%), with the width floor of 8 | Block B (original models) and block D (relapse) | Where is the accuracy cliff, and does relapse rise with g? |
| Group size, design G2 (fixed budget) | p fixed at the strong ratio. Channels removed by forming groups of exactly g, the rest untouched, g = 2, 5, 10, 20, 50 where the width allows | Blocks B and D | At equal size, is it better to merge many small groups or a few large ones? |
| Region | Merge only the backbone, only the neck, only the head, or all | Blocks B and D at the strong ratio | Where can YOLO be merged, and where do bad labels live? |
| Data-free versus calibration | Fold with no repair, Fold-AR, Fold-calib (512 retain images) | Block B, and RQ3 | Is data needed? |
| SiLU fix | NM-SiLU versus NM-vanilla | Block B | What does the ReLU assumption cost on SiLU? |
| Merging versus pruning | Fold, NM-SiLU versus BN-scale pruning | Blocks B and D | Does compensation help, and does it change relapse? |
| Unlearning budget | FT for 1, 2, 5, 10 epochs | Block A, seeds 0–2 at the headline setting | How does forgetting grow with the time ratio? |
| Flip type and rate | uniform versus class-confusion, 5, 10, 20% | Blocks A and D | Is systematic noise harder to unlearn and easier to bring back? |

## 14. Compute budget on one RTX 4060

**Measured (E0 and E1, 4 Dec 2026).** The first clean YOLOv8n trained 100 epochs in 1.83 hours (about 66 seconds per epoch, validation included) and used about 0.20 kWh of GPU energy. The 50-epoch run took 0.98 hours. A 3-epoch speed test gave 80 to 94 seconds per steady-state epoch, and peak GPU memory of 2.7 GB (YOLOv8n) and 3.6 GB (YOLO11n). Image caching stays off. The plan below was made with 3.5 hours per training, so it is about twice too long for block T. Updated total: see the end of this section. An evaluation of one model on test, validation, forget and control images takes about 2 minutes (two passes on the test split).

| Block | Arithmetic | GPU-hours |
|---|---|---|
| E0 smoke and throughput tests | 2 models, tiny subset, plus 3 full epochs | 2 |
| Epoch rule: extra 50-epoch clean YOLOv8n | 1 × 1.75 | 2 |
| T: clean models | 6 × 3.5 | 21 |
| T: retraining | 22 × 3.5 | 77 |
| T: original models | 40 × 3.5 | 140 |
| A: unlearning tuning | 64 runs × 0.25 h (average method cost about 7% of a training) | 16 |
| A: unlearning, all | 160 runs × 0.25 h | 40 |
| Evaluation of trained and unlearned models | about 300 × 2 min | 10 |
| B: compression sweeps, ablations, recovery fine-tunes | sweeps about 8 h, recovery fine-tunes 72 × 0.17 h = 12 h, ablations about 5 h | 25 |
| C: order pipelines | 10 units × (unlearning on merged models 1.6 h + merges, recovery fine-tunes and evaluations 2.5 h) + NM-SiLU 10 h | 51 |
| D: relapse sweeps and rates | about 23 h of compress-and-evaluate | 23 |
| L: efficiency and latency | about 25 architectures | 2 |
| **Subtotal** | | **409** |
| Contingency, 15% | | 61 |
| **Core total** | | **about 470 GPU-hours, about 19.5 days of continuous GPU time** |

The epoch rule kept E = 100: the 50-epoch model reached validation mAP50-95 0.596 against 0.608 for 100 epochs, a gap of 1.2 points (the rule allows 0.5).

**Updated core total (after E1).** Block T: 68 trainings × about 1.75 hours ≈ 119 GPU-hours (measured speed, smaller retain sets train a little faster). Unlearning and recovery fine-tunes scale with the same speed. Evaluation and relapse sweeps are not yet measured. New estimate: about 234 GPU-hours, plus 15%, so **about 270 GPU-hours, about 11 days** of continuous GPU time.

**Optional work (runs only if time remains, or on the second machine if it returns).**

| Optional block | GPU-hours (estimate) |
|---|---|
| O1 order and relapse for uniform flips | 45 |
| O2 "s" models (about 10 h per training) | 160 |
| O3 YOLO26n | 40 |
| O4 rate 1% | 80 |
| O5 random-initialisation check | 35 |
| O6 partial identification | 20 |
| O7 extra unlearning methods | 30 |

**The second machine.** If it returns, it runs optional blocks only, split by experiment, never by data. Time ratios are always computed on one machine. One of its GPUs has no tensor cores and is slow at FP16, so it gets the least time-critical jobs.

**Disk.** VOC needs about 3 GB zipped and about 4 GB unpacked. Each training run takes about 50 MB, so all runs need a few GB. Everything heavy goes under the data root on the second hard disk.

## 15. Threats to validity and limitations

| Threat | Size of the effect | Cheapest fix or mitigation |
|---|---|---|
| Injected flips may not look like real label errors | Unknown. It changes realism, not internal validity. | Two flip models, one of them built from real model confusions. Real VOC label errors exist (U15) but are equal across all our models. Four of the ten class-confusion pairs are forced by the matching and are not natural confusions. Results are split by natural and forced pairs. |
| One dataset, two "n" models, one model family | Limits generality | Claims are limited to YOLO detectors on VOC. The "s" size and YOLO26n are optional checks. |
| COCO pretraining | Every model starts from it, retraining included | Section 8 argument. Optional random-initialisation check (O5). |
| The forget set is assumed fully known | Real audits find only part of the bad data (U6) | Stated. Partial identification is optional (O6). |
| Our detection versions of the unlearning methods may be weaker than intended | Could understate unlearning | Equal tuning grids, a written adaptation for each, and code release. |
| Merging code for YOLO is our own | A silent bug would ruin results | Exactness tests (Section 9.6), parent re-runs every test, and comparison with BN-scale pruning built on the same group code. |
| Ultralytics mAP is not the official VOC metric, and difficult objects are dropped | Absolute numbers differ from VOC papers | All comparisons are internal. Stated in the paper. |
| Few seeds | Wide intervals | 5 seeds for the headline setting, paired design, bootstrap. |
| Time ratios depend on code efficiency | Could favour some methods | Same machine, same data loader, the whole procedure timed. |
| Desktop GPU is not an edge device | Latency differs on real edge hardware | CPU and GPU both measured. The paper says that no edge device was tested. |
| Literature search did not query IEEE Xplore or Google Scholar directly | A YOLO merging or detector unlearning paper might exist there | Novelty claims are worded as "we found no" with the search date. A manual Xplore and Scholar search is on the team's list (Section 20). |
| GPU nondeterminism | Small run-to-run noise | Seeds, logged environments, repeated seeds. |

## 16. Likely reviewer objections

| Objection | How the design pre-empts it |
|---|---|
| "Two papers stapled together." | One question: fix and shrink a trained YOLO detector without retraining. One gold standard (retraining, and retrain-then-merge). Each part uses the last: the benchmark defines the methods and settings, the order test combines them, and the relapse test explains the order result. |
| "The unlearning part is not new." | Agreed for classifiers. We say so (Section 5). The new parts are detection, merging, order and relapse. |
| "Synthetic noise is unrealistic." | Class-confusion flips come from the model's own confusions on validation data. The test extends the published interclass confusion test (U5, U6). |
| "Why not just fix the labels?" | Finding a wrong label does not give the right one, and relabelling costs annotation time. Relabel-and-fine-tune is an optional reference row (O7). |
| "Membership inference is a privacy tool." | It is reframed as a memorization check with a matched control set, and BLP is the primary forgetting metric. U13 also finds membership inference unreliable. |
| "Retraining from pretrained weights is not from scratch." | Section 8. It is the exact alternative the model owner has. Optional random-initialisation check. |
| "Unlearning hyperparameters were tuned unfairly." | Equal grids, a written selection rule, only practitioner-known data, frozen across seeds. |
| "Merging is not valid with SiLU." | Folding is activation-agnostic (Section 9.6). Neuron Merging gets a SiLU coefficient, and the cost of ignoring SiLU is measured. Exactness tests. |
| "Is relapse just compression damage?" | Relapse is measured against the equally compressed retraining model, which cancels damage that hits every model. |
| "The order comparison gives one pipeline extra training." | Both orders have the same steps and the same budget, with and without the recovery fine-tune. |
| "Quantization relapse is already known." | Yes, for large language models (U11). We test merging, which is new, and keep quantization as a control in a new setting. |
| "Too few seeds." | 5 seeds where the main claims are, paired design, intervals, Holm correction. |
| "Were design choices made on the test set?" | No. A validation split is carved from training data. All rules use it. |
| "Why not YOLO26?" | YOLO26 changes the head and loss. YOLOv8 and YOLO11 share one. YOLO26n is an optional extension. |
| "Latency is not on an edge device." | CPU and GPU latency are measured, and the limit is stated. FLOPs and parameters are device-independent. |
| "The public repository breaks double-blind review." | The chosen venue (ATiGB 2027) does not state blind review, and its template has a full author block. If a blind venue is used later, the paper links only an anonymised copy of the code. |

## 17. Reproducibility plan

| Item | Plan |
|---|---|
| Code | Public GitHub repository. Licence proposed: AGPL-3.0, because the code imports and modifies Ultralytics, which is AGPL-3.0 (team decision, Section 20). |
| Environment | pixi lock file with exact versions of Python, PyTorch (CUDA build) and Ultralytics |
| Configs | One YAML per experiment block. Every run is generated from them. |
| Seeds | Listed in configs and in each run log |
| Run logs | Each run writes its config, seed, git commit, GPU, package versions, start and end time and wall-clock time |
| Data | Download and preparation scripts. No images are redistributed. |
| Splits and bad labels | The release files of Section 7.2, with checksums, under a CC BY 4.0 licence (proposed), noting that the images stay under the Flickr terms |
| Weights | Not in git. Key checkpoints may be shared later (team decision). |
| Results | Small summary CSV files in `results/` only. Raw run folders stay on the data disk. |
| Figures | R scripts (ggplot2) that read the CSV files |
| Paper | LaTeX sources in `paper/` with a build script |
| Double-blind | Not needed for ATiGB 2027 (review type not stated, author block in the template). An anonymised code copy is ready if a blind venue is used later. |

## 18. Venue shortlist

All dates were checked on 4 December 2026 on the pages linked. "Estimate" means the 2027 date is not out, and the previous edition's date is shown instead.

### 18.0 Chosen venue (team answer, 4 December 2026): ATiGB 2027, Danang, Vietnam

| Item | Detail | Source |
|---|---|---|
| Name | The 12th International Conference on Applying New Technology in Green Buildings (ATiGB 2027) | Official EasyChair call |
| Dates | Paper 30 March 2027. Notification 30 April 2027. Camera-ready and registration 30 May 2027. Conference 9–10 July 2027. | Official EasyChair call |
| Place | Campus 2, University of Technology and Education, The University of Danang, Vietnam | Official EasyChair call |
| Track | Track 1, "AI, IoT and Digital Twins" (machine learning and computer vision are listed) | Official EasyChair call |
| Publication | IEEE Xplore, "subject to meeting IEEE Xplore's scope and quality requirements". Scopus, Springer and IOP are also named. So IEEE Xplore inclusion is likely but not guaranteed. The 2026 papers are in IEEE Xplore. | Official EasyChair call, team notes |
| Length and format | 4 to 6 pages, figures, tables and references included. IEEE conference template, A4, two columns. No subtitle, and no symbols, maths or footnotes in the title or abstract. The site offers a Word template only, so we use the official IEEE LaTeX class (IEEEtran) set to A4. | Team notes from the conference site (the EasyChair call does not state the length). To re-check when the paper module starts. |
| Review | At least two reviewers. Blind review is not stated, and the template has a full author block. | Team notes |
| Cost | Not stated on the call. Team notes say the paper is free if one specific author is included (name to be decided). | Team notes |
| Fit | Good for the AI track. The green theme fits the cost question: unlearning avoids a full retraining, and merging makes inference cheaper. The paper reports GPU energy next to time (Section 11). | Our judgement |

**Consequences of this choice.**

1. **Length.** The earlier team decision was an 8–10 page paper. ATiGB allows at most 6 pages, references included. The study design and the experiments stay the same. The paper shows the headline setting and the key figures. All other results go to the public repository.
2. **No later top-tier submission of the same work.** CVF venues (WACV, ICCV, CVPR) treat a published peer-reviewed paper of more than 4 pages as prior publication. After ATiGB, this exact study cannot go to WACV or ICCV. A later paper would need a new contribution.
3. **Timeline.** The 30 March deadline fits the plan. The full draft is due on 15 March (Section 19).

The Track A and Track B tables below are kept for reference.

### 18.1 Track A: top-tier IEEE or IEEE-sponsored venues

| Venue | Paper deadline | In March–June 2027 window? | Page limit and format | Fees | Fit | Link |
|---|---|---|---|---|---|---|
| WACV 2028 (IEEE/CVF), round 1 | Not announced. Estimate: late June 2027 (WACV 2027 round 1 was 26 June 2026, round 2 was 28 Aug 2026) | Probably yes, at the end. Could slip to July. | 8 pages plus references, double-blind, arXiv allowed, code must be anonymised (2027 rules) | Not published | Strong. Applied, benchmark-style vision work. Fits the 8–10 page decision. | [Link](https://wacv.thecvf.com/Conferences/2027/CallForPapers) |
| ICIP 2027 (IEEE SPS), Singapore, 29 Nov – 3 Dec 2027 | 31 March 2027 (official) | Yes | 5 pages plus 1 page of references, double-anonymous review | 2027 not published. ICIP 2026 author rate for IEEE members was USD 1,115 (plus local tax). | Good. Topics include "Compression of Large Neural Networks" and detection. But 6 pages conflicts with the 8–10 page decision. | [Link](https://2027.ieeeicip.org/call-for-papers/) |
| ICCV 2027 (IEEE/CVF), Hong Kong, 3–7 Oct 2027 | Not announced. Estimate: early March 2027 (ICCV 2025 was 7 March 2025) | Yes, at the start | 8 pages plus references (2025 rule) | Not published | Top tier. Very tight timeline: about 13 weeks from now, with all code still to write. | [Link](https://iccv.thecvf.com/Conferences/2027/Dates) |
| CVPR 2027 workshops (IEEE/CVF), 20–21 June 2027 | Set by each workshop. Workshops are announced after 23 Dec 2026. Accepted papers must be final by 23 April 2027, so deadlines are likely in February or March (estimate). | Likely yes | Usually 8 pages, CVPR format (per workshop) | Not published | Good if an efficiency or data-centric workshop runs | [Link](https://cvpr.thecvf.com/Conferences/2027/Dates) |
| ICCV 2027 workshops | Set by each workshop. Proposals are due 17 Feb 2027, so paper deadlines are likely June–July 2027 (estimate). | Possibly | Per workshop | Not published | Good fallback | [Link](https://iccv.thecvf.com/Conferences/2027/Dates) |
| IJCNN 2027, Cape Town, 14–18 June 2027 | 31 January 2027 | No (before the window, and too early for results) | 6 pages, IEEE two-column | | Fit good, timing not | [Link](https://ijcnn.org/2027/authors/call-for-workshops) |
| ICASSP 2027, Toronto, 16–21 May 2027 | September 2026 | No (closed) | | | | [Link](https://2027.ieeeicassp.org/call-for-papers/) |
| EUSIPCO 2027, Darmstadt | 6 February 2027 | No | | | Weak fit | [Link](https://signalprocessingsociety.org/events/attend-an-event?c=44&page=2) |
| MLSP 2027 (IEEE workshop), Uppsala, 13–16 Sep 2027 | Not announced | Unknown | | | Good fit if the deadline is in the window | [Link](https://signalprocessingsociety.org/tags/mlsp-2027) |
| AVSS 2027 | UNVERIFIED: an aggregator lists 7 May 2027. No official call found. | Unknown | | | Moderate | none (no official page found) |

**Earlier recommendation, superseded by the team's choice (Section 18.0):** WACV 2028 round 1, with ICIP 2027 as a 6-page option. One paper can go to only one venue at a time (dual-submission rules).

### 18.2 Track B: free or low-cost fallback

| Venue | Paper deadline | Cost | Publication | Fit and realism | Link |
|---|---|---|---|---|---|
| CMIS 2027 (Computer Modeling and Intelligent Systems workshop) | 2027 call not out. Estimate: late March 2027 (CMIS 2026 was 22 March 2026). | 2026: "Participation and publication are free of charge" | CEUR-WS (indexed by Scopus and DBLP, per the site). 10–15 pages, one-column CEUR format. | Moderate fit (machine learning is in scope). Realistic timing. Best Track B option. | [Link](https://pz.zp.ua/cmis) |
| LIMITS 2027 (Computing within Limits), online | Abstract 21 March 2027, paper 28 March 2027 | "Attendance is free." CEUR-WS is free. | CEUR-WS. 5–10 pages. Reviews are not blind. | Weak fit: the scope is ecology and society. Would need a framing around compute and energy saved. | [Link](https://computingwithinlimits.org/2027/) |
| ICSPM 2027 (students and young scientists) | 2027 call not out. Estimate: early May 2027 (2026 workshop papers were due 1 May 2026). | 2026: "FREE OF CHARGE" | Workshop papers (10–20 pages) recommended to CEUR-WS | Moderate-weak fit. Realistic timing. | [Link](https://icspm.wunu.edu.ua) |
| MathAI 2027, Abu Dhabi | Paper 15 January 2027 | Free | IAIC journal | Good topic fit, but too early for results. Not realistic. | [Link](https://mathai.club) |
| IEEE IntelliSecAI 2027, Al Khobar | 15 January 2027 | Fee table empty | 2025 papers in IEEE Xplore | Security focus and too early. Not realistic. | [Link](https://www.intellisecai.org/) |
| IPAS 2027 | 10 November 2026 | | | Closed | [Link](https://ipas.ieee.tn/) |
| CAISc | 2026 edition done | | | Not suitable: it requires an AI agent as primary author. | [Link](https://caisc2026.github.io) |

Other free conferences checked by the team are in medicine, materials or education, and do not fit this paper.

## 19. Timeline and risk register

### 19.1 Timeline (target: ATiGB 2027, paper due 30 March 2027)

| Dates | Work | Output |
|---|---|---|
| 4–11 Dec 2026 | Phase 1: this spec, the plan, team answers | Approved spec and plan |
| 7–20 Dec 2026 | Modules for repo, data, bad labels, training and run queue. Smoke test. | Training can start |
| about 19 Dec 2026 – 3 Jan 2027 | Training queue (block T, about 10 days of GPU). In parallel: modules for evaluation, unlearning and merging. | All trained models |
| 4–20 Jan 2027 | Blocks A, B, C, D, L (about 7 days of GPU) | All core results logged |
| 20 Jan – 7 Feb 2027 | Statistics, figures, results summary in `docs/PROGRESS.md`. Decide on ICCV (go only if all is done). | Results tables and figures |
| 8 Feb – 15 Mar 2027 | Paper writing (6 pages, IEEEtran A4) and internal review | Full draft on 15 March |
| 15–29 Mar 2027 | Mock review, fixes, final checks of every page | Final PDF |
| by 30 Mar 2027 | Submission through EasyChair | Submitted |
| 30 Apr 2027 | Notification | |
| by 30 May 2027 | Camera-ready and registration | |
| 9–10 Jul 2027 | Conference in Danang | Talk or poster |

The GPU works through the holidays. Human steps (child sessions, checks) may be slower then.

### 19.2 Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Real training speed is lower than assumed | Medium | Schedule slips | Smoke test first. Epoch rule (E = 50). Optional blocks are cut first. |
| The bad-label effect is tiny at 5% | Medium | Weak results at that rate | Report it as a finding. Headline is 10%. 20% is in the core. |
| Merging collapses accuracy even at low ratios ("n" models have little redundancy) | Medium | Weaker RQ1 compression results | Recovery fine-tune, width floor, region ablation. A collapse is itself a finding (the cliff). |
| Silent bug in merging or unlearning code | Medium | Wrong results | Exactness and sanity tests. Parent re-runs all tests. Strongest model for these modules. |
| No relapse found | Medium | Title and story change | Neutral title (option 1). A null result with a strong design is still reportable. |
| NegGrad+ or SCRUB diverge on detection | Medium | Missing rows | Bounded forget loss, tuning grid, report failures. |
| Reboot, crash or the HDD not mounted | Medium | Lost hours | Checkpoints every epoch, resume, queue state file, wait for the disk. |
| Ultralytics update breaks code | Low | Delay | Exact version pin and lock file. |
| Disk full | Low | Crash | Free-space check before each block. Warning below 15%. |
| The paper does not fit in 6 pages | Medium | Weaker paper | Plan the figures early. Headline setting in the paper, the rest in the repository. |
| IEEE Xplore does not take the ATiGB proceedings | Low | Weaker publication | The call names other publishers. The 2026 papers are in IEEE Xplore. |
| Double-blind breach through the public repo | Low (ATiGB is not blind) | Desk rejection at a blind venue | Anonymised code copy if a blind venue is used later. |
| Desktop use slows training | Medium | Delay | Run heavy blocks at night and on weekends if needed. |

## 20. Decisions for the team

**Answered on 4 December 2026.**

| # | Decision | Answer |
|---|---|---|
| 1 | Target venue | ATiGB 2027, Danang, Vietnam (paper due 30 March 2027). See Section 18.0. |
| 2 | Can the GPU run day and night for about 3 weeks? | Yes |
| 3 | Edge device for latency | None. Desktop CPU and GPU only. |
| 4 | Public repository and licence | Yes: `neuron-merging-unlearning-yolo`, AGPL-3.0 for code, CC BY 4.0 for released label files |

**Still open.**

| # | Decision | Options | Recommendation |
|---|---|---|---|
| 5 | Paper length | ATiGB allows 6 pages, the earlier team decision was 8–10 | 6 pages for ATiGB, full results in the repository |
| 6 | Title | Section 1 | Option 1 now, option 2 if relapse is found |
| 7 | Author list, and the "specific author" that makes ATiGB free | Team | Decide before the paper module starts |
| 8 | Treat "YOLO" and "PASCAL VOC" as names in the abstract | yes / spell out | yes |
| 9 | Add the "s" size | only if time allows / always | Only if time allows (O2) |
| 10 | Manual search of IEEE Xplore and Google Scholar for YOLO merging and detector unlearning | yes / no | Yes, one hour, before writing the related work |
| 11 | Share trained weights | no / key checkpoints after acceptance | Key checkpoints after acceptance |
| 12 | Who runs which optional block if the second machine returns | by block | Whole blocks, never split data |

## 21. Assumptions made in this draft

| # | Assumption | Where used |
|---|---|---|
| A1 | Training throughput about 170 images per second for "n" models | Section 14 |
| A2 | COCO-pretrained start for every model | Sections 8, 9 |
| A3 | Unlearners know the forget images but not the true labels | Sections 7.2, 9.3 |
| A4 | Uniform per-group channel reduction ratio | Section 9.4 |
| A5 | C2PSA is not merged | Section 9.6 |
| A6 | Equivalence margins of 1.0 mAP point and 2 BLP points | Section 12 |
| A7 | Recovery fine-tune of 5 epochs at learning rate 1e-3 | Section 9.7 |
| A8 | 512 retain images for calibration | Section 9.4 |
| A9 | The class-confusion partner map comes from the clean YOLOv8n (seed 0) on validation data, and is used for both models | Section 7.2 |

## 22. Self-review (harsh mock review)

**Summary as a reviewer would write it.** The paper asks whether a YOLO detector trained on wrongly labelled data can be fixed by unlearning and shrunk by neuron merging without retraining, in which order, and whether merging undoes unlearning. Experiments use PASCAL VOC and two small Ultralytics models.

**Strengths.**
- One clear practical question with one gold standard. The parts build on each other.
- First merging study on YOLO, with careful handling of coupled channels and SiLU.
- Relapse is measured against an equally compressed oracle, which removes the obvious confound.
- Pre-registered rules, validation-only tuning, released splits.

**Weaknesses (first pass).**
1. Small scope: one dataset, two tiny models of one family. Generality is unclear.
2. Synthetic bad labels.
3. The relapse idea is known from quantized language models, so the novelty is the setting, not the phenomenon.
4. The four unlearning methods are the authors' own detection versions. They may be weak.
5. Only 3 seeds would make most claims statistically fragile.
6. The order comparison could be unfair if one order gets extra training.
7. Membership inference is a privacy tool and the framing is not privacy.
8. The "n" models may have too little redundancy for merging, so the merging results may only show collapse.

**Score (first pass):** 4/10, weak reject. "Interesting question, thin evidence, possible confounds."

**Changes made because of this review.**

| Weakness | Change in the design |
|---|---|
| 1 | Claims limited to "YOLO detectors on VOC". Two block designs (C2f, C3k2 with attention). Optional "s" size and YOLO26n. |
| 2 | A second, data-driven flip model built from real model confusions, extending a published test. |
| 3 | Novelty stated honestly (Section 5). Quantization kept as a control. A mechanism test (H3.3) adds an explanation, not only an observation. |
| 4 | Equal tuning grids, a written selection rule, adaptations spelled out, code released, and failures reported. |
| 5 | 5 seeds for the headline setting. Paired analysis. Bootstrap. Holm correction. |
| 6 | Equal-budget design with and without the recovery fine-tune. |
| 7 | Reframed as a memorization check with a matched control set. BLP is the primary forgetting metric. |
| 8 | Recovery fine-tune, width floor, region ablation. The cliff itself is reported as a result (group-size design G1). |

**Score after changes (second pass):** 6/10, weak accept at WACV level, if the results are clean and the writing keeps one story. The largest remaining risk is the small scope (one dataset, "n" models). Real results, not design, will decide the rest.

## Appendix A. Search method

Searches on 4 December 2026 covered: unlearning for object detection and YOLO, corrective unlearning, unlearning of mislabelled data, label noise in detection, unlearning combined with pruning, quantization and distillation, merging combined with unlearning, neuron merging and folding on YOLO, current Ultralytics models, PASCAL VOC terms, and 2027 conference calls. Papers in the team's literature review were checked from their arXiv PDFs. Venue facts were taken from arXiv comments, proceedings pages and official conference pages. IEEE Xplore and Google Scholar were not queried directly.
