# Research Paper Question Answering System

Full mini project built as an NLP product for asking grounded questions over research papers. The system lets a user upload a PDF or start with a bundled demo paper, builds a semantic search index, retrieves the most relevant evidence chunks, and returns an extractive answer with citations and confidence.

![Research Paper QA Product Preview](assets/research_paper_qa_preview.png)

## Product Highlights

- Upload research paper PDFs or use a bundled demo paper
- Semantic retrieval with `sentence-transformers/all-MiniLM-L6-v2`
- Extractive question answering with `deepset/roberta-base-squad2`
- Section-aware citations with page references and evidence text
- Chunk index explorer and CSV export
- Clean Streamlit UI with document metrics and recent Q&A history

## How It Works

1. Load a PDF or the bundled demo paper.
2. Extract and normalize document text.
3. Chunk the content with overlap for better retrieval coverage.
4. Encode chunks as semantic embeddings.
5. Retrieve top matching chunks for a user question.
6. Run extractive QA on each retrieved chunk.
7. Return the highest-confidence answer with citation and supporting evidence.

## Architecture

```mermaid
flowchart LR
    A["PDF Upload or Demo Paper"] --> B["Text Extraction and Cleaning"]
    B --> C["Chunking with Overlap"]
    C --> D["Sentence-Transformer Embeddings"]
    D --> E["Semantic Retrieval"]
    E --> F["Extractive QA Reader"]
    F --> G["Grounded Answer + Citation + Evidence"]
```

## Tech Stack

- `Streamlit` for the product UI
- `PyPDF2` for PDF extraction
- `sentence-transformers` for semantic embeddings
- `scikit-learn` cosine similarity for retrieval ranking
- `transformers` and `torch` for extractive question answering

## Project Structure

```text
MINI-PROJECT-Research-Paper-QA-System/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .streamlit/
|   `-- config.toml
|-- assets/
|   `-- research_paper_qa_preview.png
`-- src/
    |-- __init__.py
    |-- config.py
    |-- demo_content.py
    |-- processing.py
    |-- qa.py
    `-- retrieval.py
```

## Local Run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the local Streamlit URL, index the demo paper or an uploaded PDF, and ask questions such as:

- What is the main contribution of the paper?
- Which dataset was used in the experiments?
- What results are reported?
- What are the limitations?
- What future work is suggested?

## Verification Notes

- The QA layer was tested against the bundled demo paper and returned grounded answers with section and page metadata.
- The app is extractive by design, which helps keep outputs tied to source text instead of free-form hallucinated summaries.
- Large papers work best with moderate chunk sizes and a `Top K` retrieval value between 3 and 6.
