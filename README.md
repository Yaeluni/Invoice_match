# Invoice Match

An AI agent that helps an accounts payable clerk decide whether a supplier invoice can be paid. It compares three documents, the purchase order, the goods receipt and the invoice (a *3-way match*), explains every discrepancy with the numbers from the documents, and recommends a decision. Nothing is recorded until the clerk presses a button.

**[Live demo](https://invoice-match.streamlit.app/)** · **[Project page](https://shilo-burgansky.github.io/Invoice_match/)**. The demo runs on free hosting, so the first load can take tens of seconds.

![The app: invoices on the left, the agent on the right, and the three documents below](docs/app-screenshot.png)

Final project for the *Vibe Coding* course, project 1: matching invoices to purchase orders.
Team: Yael Albin, Uriel Zino, Shilo Burgansky.

## What it does

- Shows all invoices with their match status next to a chat with the agent. Selecting a row fills in the question.
- Finds five kinds of discrepancy: missing purchase order, missing goods receipt, duplicate invoice, billed quantity above received quantity, and a unit price more than 2% above the order.
- Shows the three documents side by side and highlights the field that is wrong.
- Shows every step of the agent: which tool it called, with which arguments, and what came back.
- Records Approve, Hold or Reject only after a button press, and keeps a downloadable log.

## How it works

```mermaid
flowchart LR
    U[Clerk] <--> A[app.py<br>Streamlit]
    A <--> L[src/agent.py<br>agent loop, up to 6 steps]
    L <--> M[Model on Groq]
    L <--> T[src/tools.py<br>4 tools]
    T --> D[(CSV files)]
    A -- button press --> R[record_decision] --> C[(decisions.csv)]
```

The model decides which tool to call and explains the result. All matching and arithmetic happen in the tools, in plain Python.

| Tool | Input | Output |
| --- | --- | --- |
| `list_invoices` | `supplier?`, `from_date?`, `to_date?`, `status?` | Invoices with status and discrepancy types, up to 30 rows and the full count |
| `get_document` | `doc_type` (po / gr / invoice), `doc_id` | The full document |
| `match_invoice` | `inv_id` | Status, and each discrepancy with its expected and actual value |
| `record_decision` | `inv_id`, `decision`, `reason` | A proposal that waits for the user. The file is written only when a button is pressed |

Models and providers are defined in `MODELS` and `PROVIDERS` at the top of `src/agent.py`. The app and the evaluation both read them from there.

## Run it

You need Python 3.12 or later and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/shilo-burgansky/Invoice_match.git
cd Invoice_match
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # Windows: copy .env.example .env
streamlit run app.py
```

Put the key in `.env` before starting the app. On Streamlit Community Cloud, put it in the app's Secrets instead.

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Key for the model provider |
| `GROQ_API_KEY_1`, `_2`, `_3` | No | More keys. The app moves to the next one when a key reaches its limit |
| `GROQ_RPM` | No | Requests per minute during the evaluation. Default: 8 |
| `EVAL_MODELS` | No | JSON list of other models to evaluate |

## Data

All data is synthetic. `python data/generate.py` creates it with a fixed seed, so every run gives the same files: 150 purchase orders and 120 invoices, 25% of them with a deliberate discrepancy.

## Evaluation

```bash
python eval/run_eval.py --fresh        # new run, calls the API
python eval/run_eval.py --rescore      # scores the saved answers again, no API calls
python -m unittest discover -s tests   # tests, no API calls
```

The evaluation asks each model the same 30 questions: 10 regular, 10 edge cases, and 10 that the agent should refuse or ask about. Each question starts a new conversation. `is_correct` checks the answer in code against the output of the tools, and each model gets a 95% Wilson interval. A full run takes about 60 requests per model.

Results of the run on 29 December 2026:

| Model | Correct | 95% Wilson interval | Regular | Edge cases | No answer |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-20b (default) | 30/30 | 88.6%-100% | 10/10 | 10/10 | 10/10 |
| gpt-oss-120b | 29/30 | 83.3%-99.4% | 9/10 | 10/10 | 10/10 |

The intervals overlap, so 30 questions are not enough to say that one model is more accurate. The one failure: gpt-oss-120b put the heading "Decision Recorded" above a decision that was still waiting for confirmation. Nothing had been saved.

A review of all 60 answers found four correct ones that the checker had rejected. The checker was fixed, with a test for each kind of mistake, and the saved answers of both models were scored again with `--rescore`.

Questions are in `eval/questions.json`, and every run with its tool calls is in `eval/results.json`.

## Project structure

```
app.py               Streamlit interface and the decision buttons
src/agent.py         Models, system prompt and agent loop
src/tools.py         The tools and the matching rules
data/                Synthetic data and the script that creates it
eval/                Questions, evaluation code and results
tests/               Tests of the rules, without a model
docs/                Landing page
CLAUDE.md            Instructions for the AI coding tool
```
