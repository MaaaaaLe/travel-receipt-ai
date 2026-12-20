# Travel Receipt AI

Turn a pile of travel receipt photos into a checked expense report. A vision-language model (VLM) reads each receipt, plain code applies the expense policy, and the traveller fixes anything the model got wrong before downloading an Excel report.

It runs against a hosted model API or against an open-weight VLM served inside a closed network, with the same code.

## Why

After a long overseas business trip I had a stack of paper receipts in several currencies and date formats, and an expense template to fill in by hand. Most of the work is reading the receipt and deciding which rule applies. The reading is a good fit for a VLM; the rules are not, because they have to be predictable and auditable. This project splits the job that way.

## What it does

1. Create a trip and drop in receipt photos (several at once).
2. The VLM returns merchant, total, currency, date, category, whether alcohol was ordered, and its own confidence, as JSON.
3. The output is validated: amounts and dates are normalised (`23/03/2026` becomes `2026-03-23`), unknown currencies and categories are rejected. If the JSON is unusable, the model is asked once more with its own error.
4. A rules engine sorts each receipt into **auto approve**, **needs reason** (for example alcohol or client entertainment) or **needs review** (over the limit, low confidence, missing fields), and says why.
5. The traveller edits any field in the browser. A failed extraction can be filled in by hand, so the report never depends on the model being up.
6. Download the report as `.xlsx`, with per-currency totals and the policy outcome for every line.

## Architecture

```
 browser (web/index.html)
     |  upload images, edit fields, download .xlsx
     v
 FastAPI (receipt_ai/api.py)
     |
     +--> Extractor (receipt_ai/extract.py)
     |       prompt -> VLM -> JSON -> pydantic validation -> retry once on bad output
     |       |
     |       +-- AnthropicClient           Anthropic Messages API
     |       +-- OpenAICompatibleClient    OpenAI, Azure OpenAI via a gateway,
     |                                     vLLM / Ollama / LiteLLM (self-hosted, closed network)
     |
     +--> Policy engine (receipt_ai/policy.py)   deterministic rules, no model involved
     +--> Excel export (receipt_ai/export.py)
```

Design choices:

- **The model reads, code decides.** The model never approves anything. Limits and categories that need a reason live in `Policy`, so a finance team can change them without touching a prompt.
- **One interface, two API shapes.** Most self-hosted inference servers speak the OpenAI chat format, so pointing `LLM_BASE_URL` at a vLLM server is enough to move from a hosted model to an open-weight one that never leaves the network.
- **Validate, don't trust.** Every field goes through a pydantic validator, and the model's confidence feeds the policy: a low-confidence read always goes to a person.
- **Graceful failure.** Network errors and bad output mark that one receipt as failed; the rest of the batch carries on and the user can type the values in.

## Run it

Requires Python 3.10+.

```bash
pip install -e ".[dev]"
cp .env.example .env        # then edit, see below
set -a; source .env; set +a
uvicorn receipt_ai.api:app --reload --port 8080
# open http://localhost:8080
```

Configuration (environment variables):

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `anthropic` or `openai` (any OpenAI-compatible server) |
| `LLM_MODEL` | model name, must accept images |
| `LLM_BASE_URL` | server URL; leave unset for the public APIs |
| `LLM_API_KEY` | API key; self-hosted servers usually accept any value |

### With an open-weight VLM on your own GPU

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000 --max-model-len 8192

export LLM_PROVIDER=openai
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
```

No receipt image leaves the machine in this setup.

### Command line

```bash
python -m receipt_ai.cli receipt1.jpg receipt2.jpg
```

### Docker

```bash
docker build -t travel-receipt-ai .
docker run -p 8080:8080 --env-file .env travel-receipt-ai
```

## Evaluation

Real receipts contain personal data, so the repo ships a generator for synthetic ones with known answers: cafes, bars, taxis, hotels, convenience stores and office supplies in AUD, KRW, USD, JPY and EUR, with day-first, month-first and year-first dates, slight rotation and blur.

```bash
python eval/make_synthetic.py --n 60 --out eval/data
python eval/run_eval.py --data eval/data --out eval/results.md
```

The script reports per-field accuracy, the share of receipts with every field right, how often the policy outcome matches the one the true values would give, the valid-JSON rate and p50/p95 latency, and lists the misses. Run it once per model to compare a hosted model with an open-weight one before choosing. The same script works on any folder of your own labelled receipts (`labels.jsonl` format is in the script's docstring).

The hardest cases are the ones a human also has to think about: `06/08/2026` on a Melbourne receipt is 6 August, not 8 June, and a `$` is AUD in Australia.

## Tests

```bash
pytest
```

The tests use a fake model client, so they run offline: JSON parsing, date and amount normalisation, the retry path, every policy outcome, and the full upload, edit and export flow through the API.

## Project layout

```
receipt_ai/
  schema.py    Receipt model and normalisation
  extract.py   prompt, model clients, validation and retry
  policy.py    expense rules
  export.py    Excel report
  api.py       FastAPI app
  cli.py       command line
web/index.html single-page UI, no build step
eval/          synthetic data generator and evaluation script
tests/         offline tests
```

## Limits and next steps

- Storage is in memory to keep the demo to one command; a real deployment would use a database and per-user auth.
- Currency conversion to a home currency is not done; totals are per currency.
- Next: card-transaction matching (receipt to card line by amount, date and merchant), and pushing approved lines to an ERP or approval workflow through its API.

## How this was built

Built with AI coding assistants (Claude). I set the requirements from a real expense workflow, then reviewed, ran and tested the result.

## License

MIT
