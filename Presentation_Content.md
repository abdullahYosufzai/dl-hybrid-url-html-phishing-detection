# Copy-ready Presentation Content

This presentation content is based on the project implementation, saved training artifacts, dataset partitions, and supplied literature materials. The relevant project files include the model implementation, training configuration and pipeline, preprocessing code, saved checkpoint, test metrics, training history, project notebook, and literature review. The presentation distinguishes measured project results from results reported by papers on different datasets and protocols.

---

## 1. Title Slide

### Hybrid Deep Learning System for Phishing Detection Combining URL and Webpage Content Features

**A two-branch neural classifier using a Character-level CNN and HTML CNN-BiLSTM with concatenation fusion**

- Presenter: *[Your Name]*
- Programme / Department: *[Programme and University]*
- Supervisor: *[Supervisor Name]*
- Date: *[Presentation Date]*

**Opening statement**

This project investigates whether learning from both URL characters and readable webpage text can provide a useful basis for phishing detection. The model uses separate neural encoders for the two inputs and combines their learned representations before classification.

**Suggested visual:** Two input streams—URL and webpage text—flowing into separate neural branches, then into a shared phishing/legitimate prediction block.

---

## 2. Introduction & Motivation

### What is the problem?

- Phishing websites imitate legitimate services to persuade people to disclose credentials, payment information, or other sensitive data.
- A phishing website can present evidence in more than one place:
  - The **URL** may contain suspicious character sequences, unusual subdomains, or deceptive tokens.
  - The **webpage text** may resemble a login page, claim to represent a known service, or request sensitive information.
- Relying on only one input source can leave useful evidence unused.

### Why use deep learning?

- Traditional machine-learning approaches often depend on manually designed features.
- Attack patterns change, making fixed feature lists and blacklist-only approaches difficult to maintain.
- Deep neural networks can learn representations from sequences of characters and tokens rather than requiring every relevant pattern to be specified in advance.

### Why combine URL and webpage content?

- **URL signals** can be analyzed directly from the address, even when page content is unavailable.
- **Page text signals** can help identify deceptive content that is not evident from the URL alone.
- Combining them offers a way to use both address-level and content-level evidence in a single classifier.

### Project goal

Build and evaluate a hybrid model using:

1. A character-level CNN to represent the URL.
2. A CNN followed by a bidirectional LSTM to represent readable text extracted from HTML.
3. Concatenation of the branch representations for classification.

**Speaker notes:**  
The project focuses on the relationship between the input modalities and the classifier’s measured performance. It does not claim that URL and text cover every signal available to a browser. It does not analyze screenshots, live network behaviour, or the full rendered page.

---

## 3. Problem Statement

URL-only detectors cannot directly use evidence present in webpage content. Content-only detectors, in turn, may miss informative patterns in the address. Handcrafted features require designers to anticipate useful signals, and different systems in the literature use different datasets and evaluation protocols, making their results difficult to compare directly.

**Research problem:**  
Can a hybrid deep-learning classifier learn useful representations from URL characters and readable webpage text through separate, modality-appropriate encoders, combine those representations through concatenation, and perform well on the held-out test partition of the recovered multi-source dataset?

**Practical problem addressed:**  
The detector should use readable HTML-derived text when it is available while retaining a defined URL-only prediction path when it is not.

**Scope clarification**

- The model classifies examples from the supplied labelled dataset.
- It receives a URL and optional HTML; the deployed application does **not** visit or fetch the submitted site.
- The evaluation measures performance on the available held-out partition; it does not establish performance on all websites or future phishing campaigns.

---

## 4. Research Objectives

1. **Represent URL strings directly:** use character embeddings and convolutional layers to learn URL patterns.
2. **Represent webpage text contextually:** use a CNN for local token patterns and a BiLSTM for sequence context.
3. **Combine both inputs:** concatenate the URL and HTML feature vectors and pass them to a binary classifier.
4. **Support missing HTML:** include an HTML-availability indicator so the model can distinguish missing text from an ordinary page representation.
5. **Evaluate systematically:** report accuracy, precision, recall, F1-score, AUC, and a confusion matrix on the held-out test partition.
6. **Situate results critically:** compare with relevant studies while accounting for differences in data, model design, and evaluation protocol.

**Speaker notes:**  
The objectives include model development and evaluation, but the available test results do not include branch ablation. Therefore, the presentation can report the hybrid model’s performance, but should not claim that the URL or HTML branch independently caused a specific portion of that performance.

---

## 5. Literature Review Summary

The project’s literature materials review 39 papers. The selected studies span content-only detection, raw URL-and-HTML fusion, graph-based multimodal models, federated learning, self-supervised features, and deployable URL detection.

### Main findings from prior work

- **HTMLPhish** (Opara et al., 2020) showed that a CNN can learn from raw HTML content. Its results also illustrate a limitation: reported performance declined on a later-period dataset, raising questions about temporal generalisation.
- **WebPhish** (Opara et al., 2023) is the closest direct precedent. It learns from URL character sequences and HTML word sequences, reporting 98.1% accuracy on its own balanced dataset. Its numbers are not directly comparable with this project’s recovered multi-source test result.
- **Yoon et al. (2024)** combine URL features with HTML DOM graphs using CNN, transformer, and graph-based components. This shows a more structurally complex alternative to text-based fusion.
- **MultiText-LP** (Çolhak et al., 2024) concatenates different webpage-content representations, but does not incorporate URL-character input.
- **Wang et al. (2025)** study URL, HTML, and image modalities in a federated setting, focusing in part on privacy and missing modalities.
- **PhishGuard** (Nguyen et al., 2026) combines URL and HTML components in an application, but its design is staged rather than a single jointly trained URL-plus-text representation.
- Other studies explore URL-only edge deployment, multi-level page graphs, cross-attention with symbolic rules, or self-supervised learning over engineered URL/HTML features.

### Research gaps motivating this project

- Scores from different papers are difficult to compare because datasets, class balances, collection periods, and test protocols vary.
- Some “hybrid” approaches combine features in stages or use handcrafted tables rather than separate raw-sequence encoders.
- Missing or unusable webpage content is not always addressed explicitly.
- High clean-test performance alone does not demonstrate temporal generalisation, resistance to adversarial changes, or domain independence.
- Fusion benefits should be measured through controlled, same-split branch ablations.

**Critical interpretation:**  
The literature supports combining address and page evidence, but it does not provide a common benchmark on which the reported headline accuracy scores can be ranked reliably. The present project is best positioned as a focused implementation and evaluation of a separate-branch URL-plus-text design.

**Useful comparison studies:** WebPhish [2], HTMLPhish [1], MultiText-LP [4], Yoon et al. [3], Dam et al. [7], and Kavya and Sumathi [8]. Full references appear in Section 12.

---

## 6. Proposed Methodology

### Overall architecture

The classifier uses two branches:

- **URL branch:** URL characters → embeddings → CNN layers → URL representation.
- **HTML branch:** cleaned visible text → token embeddings → CNN → BiLSTM → HTML representation.
- **Fusion:** concatenate the two vectors and an HTML-availability indicator.
- **Output:** dense classifier → phishing probability → legitimate/phishing label.

The saved model contains approximately **3.07 million parameters**. The project checkpoint is approximately **12.88 MB**.

### A. URL branch: Character-level CNN

- The URL is processed as a sequence of characters, not as a precomputed set of URL features.
- Characters are mapped to trainable **48-dimensional embeddings**.
- Two one-dimensional convolutional layers apply filters of sizes **3** and **5**, each producing **96 channels**.
- ReLU activations introduce non-linearity.
- Global max pooling compresses the sequence to a fixed **96-dimensional URL representation**.
- Dropout is used to reduce over-reliance on individual activations during training.

**Why character-level CNN?**

- It can learn local patterns such as punctuation, character combinations, and fragments of suspicious tokens.
- It avoids dependence on a manually enumerated set of URL indicators.
- It provides a fixed-size vector even when URLs have different lengths.

**Important boundary:**  
The network only sees up to **256 URL characters**. Longer URLs are truncated.

### B. HTML branch: CNN plus BiLSTM

- The provided HTML is limited to **20,000 raw characters** before cleaning.
- BeautifulSoup removes script, style, noscript, and template elements.
- The system extracts visible text and normalizes whitespace.
- Text is lowercased and tokenized into words and punctuation.
- Tokens are mapped to trainable **96-dimensional embeddings**.
- A one-dimensional CNN with **128 output channels** and kernel size **5** learns local token patterns.
- A **bidirectional LSTM** with 96 hidden units in each direction processes the convolved sequence.
- Masking and packed sequences allow the recurrent layer to handle different effective sequence lengths.
- Pooling produces a fixed **192-dimensional HTML representation**.

**Why combine CNN and BiLSTM?**

- The CNN can detect local patterns in nearby tokens.
- The BiLSTM adds context from both earlier and later sequence positions.
- Together they represent local text patterns and their broader sequence context.

**Important boundary:**  
This is readable-text analysis, not a full DOM-graph, screenshot, or rendered-layout model. The encoded HTML is capped at **384 tokens** after tokenization.

### C. Concatenation fusion and classifier

The model concatenates:

- 96-dimensional URL vector
- 192-dimensional HTML vector
- 1 HTML-availability indicator

This gives a **289-dimensional fused representation**. A fully connected layer with 128 units and ReLU is followed by dropout and a single output logit. Applying a sigmoid to that logit gives a phishing probability.

**Why concatenate?**

- It preserves a separate encoder for each type of input.
- The classifier can learn how URL and page-text features work together.
- It is a comparatively simple fusion method, making it easier to explain and implement than graph construction or cross-attention.

When HTML is unavailable, the model uses a zeroed HTML representation and the availability indicator. In the application, the prediction then uses the URL only.

**Suggested visual:**  
A two-lane architecture diagram with layer names and vector sizes; show concatenation as the point where the branches meet.

---

## 7. Dataset Description

### Dataset and partitions

The recovered active dataset contains 476,048 rows from six sources: CompPhish, LegitPhish, OpenPhish, PhiUSIIL, PhishTank, and Tranco. Each row contains a URL, optional HTML, a binary label, and a source. The train/validation/test files exactly partition the recovered combined CSV by row content. Collection dates and original split-generation procedures are not fully documented.

| Partition | Total records | Legitimate (label 0) | Phishing (label 1) |
|---|---:|---:|---:|
| Train | 333,233 | 166,617 | 166,616 |
| Validation | 71,409 | 35,704 | 35,705 |
| Test | 71,406 | 35,703 | 35,703 |
| **Total** | **476,048** | **238,024** | **238,024** |

- The split sizes are approximately **70% training, 15% validation, and 15% testing**.
- The combined classes are balanced: **50% legitimate** and **50% phishing**.
- The six sources are represented in all partitions; this is not a source-held-out experiment.
- Only **12,611 rows (2.65%)** have readable HTML after preprocessing; the remaining rows are URL-only inputs.
- An audit found no duplicate URLs within or across the three splits, and verified all combined-source rows appear exactly once.

### Preprocessing

- URLs are stripped of surrounding whitespace and encoded as characters.
- HTML is truncated to 20,000 raw characters, cleaned, and converted into visible text.
- The HTML token vocabulary is capped at 30,000 entries, with a minimum token frequency of two.
- The current checkpoint contains a URL vocabulary of 106 entries and an HTML vocabulary of 28,744 entries.
- Padding uses index 0; unknown characters or tokens use index 1.
- Vocabularies are built from the **training partition only**, then reused for validation and test.

### Data-quality caveat worth presenting

- There were no exact URL duplicates across the train, validation, and test files in the audit.
- Hostname/domain-level split isolation has not been measured; exact URL uniqueness does not establish domain independence.
- HTML scarcity means aggregate metrics mainly reflect URL-only prediction and cannot establish the HTML branch's incremental benefit.
- Raw HTML is limited to 20,000 characters before cleaning; later content can be omitted.

**Speaker notes:**  
These checks do not prove that the test result is invalid. They identify limitations in what the current partition can establish. Domain-disjoint and time-separated evaluation would provide stronger evidence of generalisation. The old 14,685-row CompPhish-only result describes a previous experiment and should not be mixed with the recovered-data result.

**Suggested visual:** Stacked bars showing the near-equal class counts per partition, plus a callout: “2.65% readable HTML; exact URLs isolated, domains not evaluated.”

### Practical demonstration cases

The web interface provides a selector backed by
`frontend/public/presentation_test_samples.json`. It contains **50 balanced
examples (25 legitimate and 25 phishing)** from the held-out test split. The
examples include sanitized visible-text HTML where available and empty HTML
for URL-only cases. The selector loads the URL and HTML into the scanner; the
page then displays the model prediction alongside the dataset ground-truth
label. The examples are a balanced demo sample and are not representative of
the full dataset's 2.65% HTML coverage.

---

## 8. Experimental Setup & Training Details

### Training configuration

- Framework: **PyTorch**
- Loss: **binary cross-entropy with logits**
- Optimizer: **Adam**
- Learning rate: **0.001**
- Weight decay: **0.00001**
- Batch size: **128**
- Configured default: **12 epochs**; the current recovered-data run used **1 epoch** (`--epochs 1`) on CPU
- Random seed: **42**
- Dropout: **0.35**
- Decision threshold: **0.5**
- Checkpoint selection: highest validation F1

For the current one-epoch run, training accuracy was **97.53%**, validation accuracy was **98.06%**, and validation F1 was **98.03%**. The checkpoint was selected using validation F1.

The 12-epoch default remains available for longer runs or GPU-equipped systems. The current saved checkpoint and result report were produced by a one-epoch CPU run; do not describe them as a 12-epoch experiment.

### Evaluation protocol

- The training partition is used to fit model weights and construct vocabularies.
- Validation is used for model selection.
- The separate test partition is evaluated with the saved checkpoint.
- Threshold-based metrics use the saved **0.5 threshold**.
- AUC is computed from continuous predicted probabilities.

**Interpretation:**  
The training and validation curves indicate learning and strong validation performance. The difference between final training accuracy and validation accuracy is a reason to consider overfitting risk, though the available results alone do not quantify uncertainty.

**Suggested visual:** Training/validation loss and accuracy for the one completed epoch, with the checkpoint-selection criterion annotated.

---

## 9. Results

### Held-out test metrics

| Metric | Result |
|---|---:|
| **Accuracy** | **98.23%** |
| **Precision** | **99.79%** |
| **Recall** | **96.67%** |
| **F1-score** | **98.21%** |
| **AUC** | **99.62%** |

The test partition contains **71,406 examples**.

### Confusion matrix

Rows are actual classes; columns are predicted classes.

| Actual class | Predicted legitimate | Predicted phishing |
|---|---:|---:|
| Legitimate | **35,630** true negatives | **73** false positives |
| Phishing | **1,188** false negatives | **34,515** true positives |

- Correct predictions: **70,145 / 71,406**
- False positive rate among legitimate examples: approximately **0.20%**
- False negative rate among phishing examples: approximately **3.33%**
- AUC of 99.62% indicates strong ranking discrimination on this test partition; it does not by itself establish probability calibration.

### Plain-language metric explanations

- **Accuracy:** proportion of all examples classified correctly.
- **Precision:** among examples flagged as phishing, proportion that are phishing.
- **Recall:** among actual phishing examples, proportion detected.
- **F1-score:** harmonic mean of precision and recall.
- **AUC:** how well the model ranks phishing above legitimate examples across decision thresholds.

**Speaker notes:**  
Precision and recall are both high, but the confusion matrix makes clear that errors remain. A false positive can interrupt legitimate access; a false negative can allow a phishing example to pass undetected.

---

## 10. Discussion

### Strengths

- Uses two complementary inputs rather than relying solely on URL or webpage text.
- Uses modality-specific architectures: character CNN for URL patterns and CNN-BiLSTM for text sequences.
- Provides an explicit HTML-missing pathway.
- The saved checkpoint and test metrics make the reported test outcome verifiable.
- The project includes an application interface: a FastAPI backend serves prediction requests, while a React frontend accepts a URL and optional HTML. The service does not fetch the submitted website.

### Comparison with selected prior work

| Study | Reported result in its own evaluation | Relevance and comparability |
|---|---|---|
| WebPhish [2] | 98.1% accuracy on a balanced URL + HTML dataset | Closest direct multimodal precedent; different corpus and protocol |
| HTMLPhish [1] | About 98% on initial data; about 93% on later-period data | Content-only; highlights temporal drift |
| Yoon et al. [3] | About 98.1% accuracy for graph/URL fusion | Uses DOM graphs and a different dataset |
| MultiText-LP [4] | 97.18% accuracy; 96.80% F1 | Page-content fusion; no URL-character branch |
| PhishGuard [6] | 98.86% for its URL CNN-BiLSTM; separate HTML result | Application-oriented, staged architecture; bachelor’s thesis |
| Dam et al. [7] | 99.44% accuracy | URL-only system; not a URL-plus-page-text comparison |
| Kavya & Sumathi [8] | 97.0% accuracy; 96.8% F1 | Uses multi-level graphs, URL features, and stronger temporal/domain controls |
| PhishSSL [10] | AUC 0.960 on a tabular benchmark | Self-supervised engineered hybrid features, not raw sequence fusion |

**Critical comparison:**  
The project’s 98.23% accuracy is within the range of several reviewed reports, but it should not be ranked against them as if they shared a benchmark. Dataset composition, class balance, collection period, split design, and model inputs differ. The high AUC is promising for this test set; it is not evidence that the model generalizes to unseen domains or later phishing campaigns. Only 2.65% of rows contain readable HTML, so this aggregate result mostly reflects URL-only cases.

### Limitations

1. **No same-split branch ablation:** the available report does not quantify URL-only, HTML-only, and fused results using the same partitions.
2. **HTML sparsity:** just 1,874 of 71,406 test samples have readable HTML; multimodal benefit has not been established.
3. **Single random partition:** results come from one recovered multi-source dataset and one held-out test partition. Domain-level independence and temporal generalisation are not established.
4. **No temporal or external validation:** performance on newer phishing campaigns and other datasets remains unknown.
5. **No adversarial robustness test:** deliberate URL obfuscation, HTML mutation, or cloaking was not evaluated.
6. **HTML truncation:** only the first 20,000 raw characters are considered, which may omit later content.
7. **No repeated-run uncertainty estimates:** the saved results do not include confidence intervals or multiple-seed averages.
8. **No recorded latency benchmark:** model size is known, but inference time is not included in the test report.
9. **Representation scope:** the model does not analyze screenshots, full DOM graphs, browser behaviour, or network reputation.

**Suggested speaker note:**  
Present the limitations as boundaries on the claims, not as reasons to disregard the results. They indicate the next experiments needed to establish broader reliability.

---

## 11. Conclusion & Future Work

### Conclusion

- This project implements a hybrid phishing classifier with a character-level URL CNN and a webpage-text CNN-BiLSTM.
- The learned branch representations are combined through concatenation and classified by a dense prediction head.
- On the recovered multi-source dataset's 71,406-row held-out test partition, the one-epoch model achieved:
  - **98.23% accuracy**
  - **99.79% precision**
  - **96.67% recall**
  - **98.21% F1-score**
  - **99.62% AUC**
- The findings support the feasibility of the hybrid design on the available test data.
- Since only 2.65% of rows contain readable HTML, these aggregate results do not establish a benefit over a URL-only baseline.
- They do not establish superiority over prior work or generalisation to all future phishing websites.

### Future work

1. Run URL-only, HTML-only, and fused-model ablations on identical data partitions.
2. Create and evaluate a hostname-disjoint test partition.
3. Evaluate on a time-separated dataset and an external dataset.
4. Measure inference latency and resource use on target hardware.
5. Test robustness to URL obfuscation, HTML changes, and missing or truncated page content.
6. Evaluate probability calibration and threshold trade-offs for different operational needs.
7. Investigate later-page-content sampling or alternative truncation strategies for long HTML documents.
8. Report repeated-seed results and uncertainty intervals.

**Closing statement:**  
The project demonstrates a practical way to combine URL character evidence with webpage-text evidence. Its next step is not simply to pursue a higher score, but to determine how consistently that performance holds across domains, time periods, and changing attacker behaviour.

---

## 12. Thank You / Questions

### Thank you

## Questions?

**Discussion prompts**

- Would a hostname-disjoint evaluation change how we interpret the current test score?
- Which matters most for deployment: fewer missed phishing sites or fewer false alarms?
- Would graph, visual, or external reputation features improve the model enough to justify their additional cost?

### References

1. Opara, C., Wei, B., & Chen, Y. (2020). *HTMLPhish: Enabling Phishing Web Page Detection by Applying Deep Learning Techniques on HTML Analysis*. arXiv:1909.01135.
2. Opara, C., Chen, Y., & Wei, B. (2023). *Look Before You Leap: Detecting Phishing Web Pages by Exploiting Raw URL and HTML Characteristics*. arXiv:2011.04412.
3. Yoon, J.-H., Buu, S.-J., & Kim, H.-J. (2024). *Phishing Webpage Detection via Multi-Modal Integration of HTML DOM Graphs and URL Features Based on Graph Convolutional and Transformer Networks*. *Electronics, 13*, 3344.
4. Çolhak, F., Ecevit, M. İ., Uçar, B. E., Creutzburg, R., & Dağ, H. (2024). *Phishing Website Detection through Multi-Model Analysis of HTML Content*. arXiv:2401.04820.
5. Wang, B., Khan, I., White, M., & Beloff, N. (2025). *Role-Aware Multi-modal Federated Learning System for Detecting Phishing Webpages*. Preprint.
6. Nguyen, B., Vo, V., & Doan, T. (2026). *An AI-Based Hybrid URL Phishing Detection System Using Machine Learning, Deep Learning, and Website Content Analysis*. Bachelor’s thesis, Oulu University of Applied Sciences.
7. Dam, M. L., Ha, D. H., Huynh, T. T., Tran, C. H., & Voznak, M. (2026). *Adaptive Cloud-Edge Coordination for Real-Time Phishing URL Detection With Distributed Caching and ONNX-Based Inference*. *IEEE Access, 14*, 67492–67517.
8. Kavya, S., & Sumathi, D. (2026). *Improved Graph-Based Model for Phishing Website Detection Using Multi-Level Web Page Graphs and Dynamic Heterogeneous Graph Attention Network*. *Frontiers in Artificial Intelligence, 9*, 1880282.
9. Lakshmi, G., & Swetha, P. (2026). *NeuroSymbolicPhishDefend for Adaptive Multimodal Phishing Detection Against Evolving Artificial Intelligence Driven Threats*. *Scientific Reports, 16*, 28177.
10. Li, W., Manickam, S., Chong, Y.-W., Karuppayah, S., Nanda, P., & Li, B. (2025). *PhishSSL: Self-Supervised Contrastive Learning for Phishing Website Detection*. arXiv:2510.05900.

*Before presenting, verify citation and publication-status details for preprints and working papers against their original PDFs or publisher records.*
