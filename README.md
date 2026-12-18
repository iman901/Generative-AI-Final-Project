# OptiMer and the cost of changing your mind

**Iman Asfaw** · Vanderbilt University · DS 6340 Generative AI · Paper Group 3.3

**[Recorded presentation (MP4)](OptiMer_Presentation.mp4)** · 14 min 7 sec · [Download the video](https://github.com/iman901/Generative-AI-Final-Project/raw/refs/heads/main/OptiMer_Presentation.mp4)

If you downloaded the ZIP, extract it and open `OptiMer_Presentation.mp4` to watch the talk. Open `index.html` to try the interactive demos on slides 6 and 11.

[Paper at ACL Anthology](https://aclanthology.org/2026.emnlp-main.1090/) · [Interactive presentation file](index.html) · [Merge code](merge.py) · [Score analysis](analysis.py)

**To explore the presentation**, download [index.html](index.html) using GitHub’s **Download raw file** control and open the saved file in a browser. From a ZIP, extract the files first. Select **Try the weight demo** or **Start presentation**. Use Back, Next, the section menu or the arrow keys. When a slider has focus, arrow keys adjust the slider. No server, account, package installation or GPU is needed. The charts use published measurements and work offline.

## 1. Why commit to a data mix so early?

Imagine building a tutor that explains math in Japanese. How much Japanese text and how much math should the model read? A team using **continual pre-training (CPT)** starts with a pretrained language model and continues next-token training on new text. With a fixed mixture, changing the ratio after evaluation can mean paying for another training run.

Earlier work addresses different parts of this problem. **DoReMi** uses a small proxy model to estimate proportions before a larger run. **Task arithmetic** subtracts a shared starting checkpoint from a fine-tuned checkpoint to isolate a change in its parameters. Song, Vu and Utiyama combine these ideas in a new setting. They train a separate copy on each distribution, keep the changes and use Bayesian optimization to choose how much of each change to include **after training**. The training examples stay where they were. The influence of each update can change.

![Two paths from the same pretrained model. DataMix commits before training. OptiMer keeps separate parameter changes for later search.](figures/paths.svg)

## 2. What changes inside the transformer?

The pretrained checkpoint is a collection of parameter tensors, denoted by θ. Each adapted copy must share the same starting weights, tensor shapes and coordinate ordering for this subtraction to have the intended meaning. For instance, given hidden states X, an attention head forms queries, keys and values with learned projections.

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

Here M masks future tokens and the softmax runs over key positions. This is a simplified attention calculation. Changing an entry of the query projection can change which tokens receive attention. OptiMer combines the **stored parameters** before inference. The resulting model still computes attention in the usual way. It has no extra router selecting datasets for each token.

<img src="figures/transformer.svg" width="440" alt="The base token embeddings and output head stay fixed. The update applies to transformer projections and feed-forward matrices.">

The authors exclude token embeddings, the language model head and rotary components from the merge (§4.2). For eligible parameters, the distribution vector for dataset i and the instruction-tuning vector are

$$
\tau_i=\theta_{\mathrm{CPT},i}-\theta_{\mathrm{base}},\qquad
\tau_{\mathrm{IT}}=\theta_{\mathrm{IT}}-\theta_{\mathrm{base}}.
$$

The base model gives each update a common reference. Adding the instruction-tuning (IT) update helps recover instruction following because the CPT runs start from the pretrained model. Equation 2 gives the linear composition

$$
\theta_{\mathrm{merge}}=\theta_{\mathrm{base}}+\alpha_{\mathrm{IT}}\tau_{\mathrm{IT}}+\sum_{i=1}^n\alpha_i\tau_i.
$$

**How to read the equation.** For a single entry of a query matrix, subtract the base entry from each adapted entry, scale each difference and add the scaled differences to the base entry once. Repeat across matching tensors. A zero coefficient removes that update. The authors use DARE-Linear, which randomly drops some delta entries and divides survivors by the keep probability before the weighted addition. This preserves each entry in expectation. [merge.py](merge.py) implements the arithmetic and checks its boundary cases.

**Why the coefficients are interesting.** They scale parameter changes independently. They need not sum to one. In Table 4, the Japanese objective with nonnegative weights assigns 0.569 to IT, 0.055 to Japanese and 0.489 to math, even before counting the other sources. The largest CPT coefficient need not match the objective’s name. In a separate search allowing negative weights, the math coefficient for that Japanese objective is −0.060. A negative update has no literal equivalent as a share of training examples.

## 3. How does the search work?

The target is the coefficient vector that maximizes a development score. That score can involve discrete answers or passing a unit test, so the search can work without differentiating through the benchmark. Each trial builds one candidate and checks its behavior.

The **Tree-structured Parzen Estimator (TPE)** splits previous trials into high performers and the rest. It estimates two densities over the weights, ℓ for the high performers and g for the others. A high ℓ/g ratio favors a candidate that resembles the good trials more than the others. This is more tractable than testing every combination when the number of datasets grows.

### Formal pseudocode

Based on Algorithm 1 and §4.2. The loop below presents the trials sequentially for clarity. The authors parallelized the search across eight GPUs.

```text
INPUT  pretrained checkpoint B, instruction checkpoint I,
       datasets D[1..n], proxy tasks P, configured DARE-Linear operator
FOR i = 1..n:
    C[i] = continue_pretraining(copy(B), D[i])
    delta[i] = C[i] - B
delta[IT] = I - B
bounds = [0.3, 1.0] for IT and [0, 1] for each CPT coefficient
history = empty
FOR t = 1..100:
    IF t <= 20:
        a = random_sample(bounds)
    ELSE:
        good, rest = split_by_score_quantile(history)
        l, g = fit_TPE_densities(good.weights, rest.weights)
        a = select_candidate_favoring_high_ratio(l, g, bounds)
    M = copy(B)
    FOR each eligible tensor k:
        M[k] = B[k] + sum_j(a[j] * drop_and_rescale(delta[j][k]))
    s = evaluate(M, first 100 examples of each task in P)
    record(history, a, s, candidate_reference(M))
finalists = three records with highest s
FOR f in finalists:
    f.dev = evaluate(restore(f), first 300 examples of each task in P)
RETURN weights and checkpoint of finalist with highest dev
```

A candidate reference must restore the same merge, including any random masks. The full tensor implementation needs batched evaluation and checkpoint management. The small [reference code](merge.py) takes the drop probability as an explicit input. The paper does not specify a numeric drop probability in §4.2, so this review does not assume one. The larger development pass includes the first 100 examples again. It provides a broader check. A fresh independent test would require different examples.

## 4. Try changing one parameter

Open [the presentation](index.html) and select **Try the weight demo**. This is the English CPT sweep in [Table 6](data/table6.csv). The authors keep the English coefficient at 1.0 and vary the IT coefficient. The sweep includes values below the main TPE search bound. Every selectable point is an actual row in this table.

1. At 0.6, predict how a stronger IT contribution will affect coding. Move the slider to 0.9. HumanEval falls from 66.46 to 8.54, while the math score moves from 80.82 to 80.36.
2. Choose **GSM8K** and **Find best setting**. Math peaks at 0.7. Switch to **Mean** and search again. The nine-score mean peaks at 0.6.
3. Try **Japanese**. Its highest measured value is 54.36 at 1.0, where the overall mean falls to 39.17. Which result should govern deployment?

This activity looks up measured settings and computes differences. It illustrates why the objective matters. It does not run Gemma or replicate the multivariable TPE search. The line connects measured points for readability.

![English CPT sweep. The reported mean and HumanEval peak at 0.6 while GSM8K peaks at 0.7.](figures/sweep.svg)

## 5. What evidence supports the claim?

The main study starts with Gemma 3 27B and uses roughly one billion tokens per dataset from LLM-jp Corpus v4. For two sources, the authors trained two separate one-billion-token models or a single two-billion-token mixed model. DataMix uses an IT coefficient of 0.6. OptiMer can tune IT jointly with the distribution weights. Four other baselines use uniform weights for merging, including the IT model.

The one-shot evaluation covers 16 benchmarks across five groups. The paper averages the eight Japanese tasks first, then gives that result the same weight as each of eight other scores. Consequently, the four English columns contribute four ninths of the mean and the entire Japanese leaderboard contributes one ninth.

| CPT datasets | Equal DataMix | DataMix retrained with learned ratios | Uniform DARE-Linear | OptiMer | Gain over equal mix |
|---|---:|---:|---:|---:|---:|
| Japanese + math | 67.86 | 68.70 | 67.65 | **69.98** | +2.12 |
| Japanese + code | 67.23 | 67.44 | 65.58 | **69.68** | +2.45 |
| Japanese + Chinese + math | 63.71 | 68.66 | 65.48 | **70.37** | +6.66 |

Source: [Table 1](data/table1.csv), p. 25038. The CSV includes all seven methods per combination plus the base and single-source rows. Gains use differences of published averages in score points. The wins apply within each combination. The single Japanese CPT + IT row scores 70.19, above two of the three OptiMer averages. A team with a narrow goal should keep a single-source baseline.

### How sensitive is the headline result?

- **Choice of baseline.** In the three-source case, retraining with ratios derived from OptiMer raises DataMix from 63.71 to 68.66. OptiMer’s remaining lead is 1.71 points. Some of the headline advantage depends on how well the comparison model’s data mix was chosen.
- **Choice of benchmark.** HumanEval improves by 34.75 points in that case, contributing 34.75 / 9 ≈ 3.86 points to the mean gain. Recomputing both means without HumanEval leaves a 3.15-point gap. This sensitivity check uses the eight remaining columns and changes the question. It cannot tell us how much of the gain reflects better reasoning.
- **What the benchmark accepts.** In Table 9, DataMix produces a correct sorting algorithm with stray Markdown, which breaks execution. OptiMer produces runnable code. Raw pass rates matter when code runs automatically. To isolate algorithm quality, report both raw scores and scores after a common, predefined formatting cleanup. One example cannot establish the frequency of this issue.

### Can the same updates serve another goal?

Table 2 reuses four CPT vectors in separate searches. Moving from the Japanese to the Chinese objective raises C-Eval from 62.85 to 63.60 but lowers HumanEval from 68.29 to 11.59. A team supporting both languages and code could require a minimum coding score before ranking candidates by C-Eval.

**Arithmetic check.** Applying the nine-column mean from §4.4 to [Table 2](data/table2.csv) gives the following comparison. The paper does not explain the differences here. Individual columns are the basis for the tradeoff above.

| Objective | Printed Avg. | Mean of nine displayed scores |
|---|---:|---:|
| English | 65.35 | 67.02 |
| Math | 58.37 | 60.14 |
| Japanese | 69.07 | 70.04 |
| Chinese | 44.29 | 49.83 |

### Where does the time saving come from?

Figure 2 compares **one additional DataMix run** with **100 OptiMer trials** after the initial training cost. For two datasets, the figure reports 129.3 versus 8.5 hours. Section 5.1 gives slightly different times of 128.9 versus 8.6 hours. Both support about a 15-fold difference. Across the configurations the authors report **15–35× faster ratio search**. Evaluation takes 89.8% of each OptiMer trial. The figures do not establish equivalent savings in total training or inference time.

## 6. Which model would you pilot for a Japanese math tutor?

In the **Class decision** section of the presentation, pick a candidate before moving the second slider. The Japanese + math comparison gives DataMix 73.34 on Japanese and 83.62 on GSM8K. OptiMer scores 72.53 and 84.46. Are these the right tests for a tutor?

<details>
<summary>Compare your reasoning with the proposed answer</summary>

I would pilot both. OptiMer’s lead across all nine columns is 2.12 points, but Japanese falls 0.81 and math rises 0.84. For a hypothetical Japanese evaluation share w and math share 1 − w, the OptiMer lead is 0.84 − 1.65w. That flips near 50.9% Japanese. At equal shares it is only +0.015 points. At 70% Japanese it is −0.315. These are calculations from rounded scores, with no claim of statistical significance. Weighting a report card changes the ranking without changing the model.

A tutor must do both tasks in the same response. I would collect unseen math questions written in Japanese, with difficulty levels defined in advance. Bilingual reviewers would independently score correctness and clarity without knowing which model wrote each answer. The main outcome would be the proportion meeting both criteria. I would compare on the same prompts, report paired uncertainty intervals and keep the final set separate from search.

</details>

## 7. What would make the claim stronger?

The low cosine similarities in Figure 3, about 0.03 for IT versus CPT and 0.29–0.31 among the displayed single CPT vectors, make combining updates plausible. Different directions can still interact through nonlinear layers. Larger updates may also move too far from the shared base. Both tested models are in the Gemma family.

A stronger comparison would give DataMix and OptiMer the same compute budget, let both tune the IT coefficient, include an independent mixing method such as DoReMi and repeat searches with multiple seeds. Test the selected models on untouched tasks and vary CPT length. This would help separate the effect of merging from the effect of extra tuning.

**Takeaway.** When a team expects to revisit its objectives, separate checkpoints let it test new combinations without repeating CPT. The case for deployment still depends on the task, the baseline and what the evaluation rewards.

## Reproduce the checks

The browser activity is self-contained. To run the optional checks, use Python 3.9 or newer in the repository directory. Both scripts use the standard library.

```bash
python analysis.py
python merge.py
```

The first script recomputes averages from the CSVs, checks Tables 1 and 6, reports the Table 2 mismatch, and calculates gains, peak settings and the tutor tradeoff. The second runs algebraic checks using small test inputs. Neither requires a training dataset or a model download. The diagrams summarize the paper and the plot uses its published results. No new training runs are claimed.

## References and credits

1. Haiyue Song, Huy Hien Vu, and Masao Utiyama. 2026. [OptiMer: Optimal Distribution Vector Merging Is Better than Data Mixing for Continual Pre-Training](https://aclanthology.org/2026.emnlp-main.1090/). In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pp. 25034–25054, Budapest, Hungary. Association for Computational Linguistics. DOI [10.18653/2026.emnlp-main.1090](https://doi.org/10.18653/2026.emnlp-main.1090). The primary source for the algorithm, benchmarks and costs. The [authors’ project page](https://shyyhs.github.io/optimer/) links to supporting material.
2. Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Section 3.2 explains why altering a projection matrix can change attention.
3. Ilharco et al. (2023). [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089). This paper explains the checkpoint subtraction behind distribution vectors.
4. Xie et al. (2023). [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429). This work provides an example of optimizing proportions before the target training run.
5. Yu et al. (2024). [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/abs/2311.03099). This paper explains DARE’s random dropping and rescaling.
6. Bergstra et al. (2011). [Algorithms for Hyper-Parameter Optimization](https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization). This is the technical background for the search strategy.

**Scope and attribution.** I, Iman Asfaw, am the solo presenter. Generative AI assisted with the explanation, code, figures, arithmetic checks and presentation design. The classroom exercise and sensitivity calculations interpret the published scores. The authors of OptiMer conducted the model experiments. This repository includes no model weights, benchmark prompts or training corpus. See the paper’s Appendix I for the terms covering the underlying artifacts.
