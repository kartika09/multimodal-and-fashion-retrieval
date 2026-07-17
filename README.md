# Multimodal Fashion & Context Retrieval

A search engine that retrieves fashion images from natural language descriptions — handling not just
garment type and color, but also scene/context ("office", "casual city walk").

## Why not just CLIP?

Vanilla CLIP produces one blended embedding per image, so it struggles to tell "red tie, white shirt"
apart from "white tie, red shirt." This project fixes that by combining CLIP (for scene/style) with a
structured per-garment attribute checklist (type + color) for compositional matching — no fine-tuning
required.

## Structure
The two are independent — `indexer/` produces `fashion_index.faiss` and `metadata.pkl`; `retriever/`
only ever reads those files and has no knowledge of how they were built.

## How it works

1. **Indexing**: each image gets a CLIP embedding (scene/vibe) plus a checklist of `{garment type, color}`
   pulled from Fashionpedia's existing box labels, with color extracted via HSV median of each garment crop.
2. **Retrieval**: the query is embedded with CLIP *and* parsed into the same `{type, color, scene}` format
   by an LLM. Final ranking = weighted CLIP similarity + checklist match score.

## Dataset

[Fashionpedia](https://huggingface.co/datasets/detection-datasets/fashionpedia) (5,000-image subset).

## Setup

```bash
pip install open_clip_torch faiss-cpu datasets pillow numpy groq
```

Run `indexer/indexer.ipynb` first, then `retriever/retriever.ipynb`.

## Write-up

See the submitted PDF for approach comparisons, architecture rationale, evaluation results, and future work
(scaling to 1M images, adding location/weather, improving precision).
