# Natural Language Processing Experiment

<p align="center">
  <img src="assets/repo_banner.png" alt="Natural Language Processing Experiment banner" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0f1720?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.x-1f6feb?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/notebooks-Jupyter-f37726?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebooks">
  <img src="https://img.shields.io/badge/NLP-spaCy%20%7C%20NLTK-0b7285?style=for-the-badge" alt="NLP Stack">
  <img src="https://img.shields.io/badge/LLM-Transformers-6f42c1?style=for-the-badge" alt="Transformers">
  <img src="https://img.shields.io/badge/App-Streamlit-c42b1c?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

Practical NLP repository containing a structured set of lab experiments, visual result artifacts, and a full mini project for research-paper question answering. The repository is designed for coursework, demos, and portfolio presentation, with every experiment organized in a consistent folder layout.

## Why this repo stands out

- Covers classic NLP and modern Transformer workflows in one place
- Keeps each experiment self-contained with notebook, output summary, and result files
- Includes a full product-style mini project beyond notebook-only work
- Uses clear naming, predictable structure, and presentation-ready assets
- Easy to browse for reviewers, contributors, recruiters, or faculty

## Featured Mini Project

### [Research Paper Question Answering System](MINI-PROJECT-Research-Paper-QA-System/)

Upload a research paper PDF, build a semantic index, retrieve relevant evidence chunks, and answer questions with citations, confidence scores, and source context.

<p align="center">
  <img src="MINI-PROJECT-Research-Paper-QA-System/assets/research_paper_qa_preview.png" alt="Research Paper QA System preview" width="760">
</p>

## Experiment Catalog

| No. | Experiment | Key Focus | Dataset / Corpus |
| --- | --- | --- | --- |
| 1 | [Morphological Analyzer](EXP-01-Morphological-Analyzer/) | sentence structure, segmentation, morphology | UD English Treebank |
| 2 | [NLP Preprocessing Pipeline](EXP-02-NLP-Preprocessing-Pipeline/) | tokenization, sentence splitting, POS tagging | UD English Treebank |
| 3 | [Named Entity Recognition](EXP-03-Named-Entity-Recognition/) | people, organizations, locations | CoNLL-2003 |
| 4 | [N-gram Sparse Data Analysis](EXP-04-NGram-Sparse-Data-Perplexity/) | unigram, bigram, trigram, perplexity | Brown Corpus |
| 5 | [N-gram Smoothing](EXP-05-NGram-Laplace-Smoothing/) | Laplace smoothing, sparsity handling | Google Ngram-style corpus |
| 6 | [Spelling Correction](EXP-06-Spelling-Correction-NGram/) | morphology plus n-gram probabilities | Birkbeck Spelling Error Corpus |
| 7 | [TF-IDF and Cosine Similarity](EXP-07-TFIDF-Cosine-Similarity/) | document similarity and matrix visualization | 20 Newsgroups |
| 8 | [Word2Vec Embedding Visualization](EXP-08-Word2Vec-Embedding-Visualization/) | training embeddings, PCA, t-SNE | Text8 |
| 9 | [HMM POS Tagging](EXP-09-HMM-POS-Tagging/) | sequence labeling with HMM | UD Treebank |
| 10 | [BERT Sentiment Analysis](EXP-10-BERT-Sentiment-Analysis/) | tweet sentiment classification | Sentiment140 |
| 11 | [WhatsApp and Email Analysis](EXP-11-WhatsApp-Chat-Email-Analysis/) | sentiment, keywords, conversation patterns | user-generated chat and email data |
| 12 | [Email Keyword and Sentiment Analysis](EXP-12-Email-Keyword-Sentiment-Analysis/) | topic analysis, conversational insights | user-generated email data |
| 13 | [BERT Question Answering](EXP-13-BERT-Question-Answering/) | extractive QA with pre-trained transformers | SQuAD |

## Quick Preview

| Experiment | Preview |
| --- | --- |
| [Morphological Analyzer](EXP-01-Morphological-Analyzer/) | <img src="EXP-01-Morphological-Analyzer/results/morphology_summary.png" width="380" alt="Morphology preview"> |
| [NLP Preprocessing Pipeline](EXP-02-NLP-Preprocessing-Pipeline/) | <img src="EXP-02-NLP-Preprocessing-Pipeline/results/pos_distribution.png" width="380" alt="Preprocessing preview"> |
| [Named Entity Recognition](EXP-03-Named-Entity-Recognition/) | <img src="EXP-03-Named-Entity-Recognition/results/entity_counts.png" width="380" alt="NER preview"> |
| [N-gram Sparse Data Analysis](EXP-04-NGram-Sparse-Data-Perplexity/) | <img src="EXP-04-NGram-Sparse-Data-Perplexity/results/perplexity_comparison.png" width="380" alt="N-gram preview"> |
| [N-gram Smoothing](EXP-05-NGram-Laplace-Smoothing/) | <img src="EXP-05-NGram-Laplace-Smoothing/results/smoothing_perplexity.png" width="380" alt="Smoothing preview"> |
| [Spelling Correction](EXP-06-Spelling-Correction-NGram/) | <img src="EXP-06-Spelling-Correction-NGram/results/correction_accuracy.png" width="380" alt="Spelling correction preview"> |

More preview assets are available inside each experiment folder.

## Repository Layout

```text
Natural-Language-Processing-Experiment/
|-- assets/
|   `-- repo_banner.png
|-- EXP-01-Morphological-Analyzer/
|   |-- code.ipynb
|   |-- output.txt
|   |-- results/
|   `-- README.md
|-- EXP-02-NLP-Preprocessing-Pipeline/
|-- ...
|-- EXP-13-BERT-Question-Answering/
|-- MINI-PROJECT-Research-Paper-QA-System/
|-- .github/
|-- CONTRIBUTING.md
|-- CODE_OF_CONDUCT.md
|-- LICENSE
|-- requirements.txt
`-- README.md
```

## Getting Started

1. Clone the repository.
2. Open any experiment folder.
3. Run `code.ipynb` in Jupyter or Google Colab.
4. Review the generated files under `results/`.
5. For the mini project, install dependencies and run the Streamlit app.

## Mini Project Run

```powershell
cd MINI-PROJECT-Research-Paper-QA-System
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack

- Python
- Jupyter Notebook
- NLTK
- spaCy
- scikit-learn
- gensim
- Hugging Face Transformers
- PyTorch
- Streamlit

## For Contributors

If you want to add new experiments, improve documentation, fix notebooks, or expand the mini project, start with [CONTRIBUTING.md](CONTRIBUTING.md). GitHub issue templates and a pull request template are included to keep collaboration organized.

## License

This project is available under the [MIT License](LICENSE).
