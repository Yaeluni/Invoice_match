# Instructions for AI coding tools

Invoice Match is a Streamlit app with one tool-calling agent. It helps an accounts payable clerk check invoices against purchase orders (PO) and goods receipts (GR).

## Commands

- Run the app: `streamlit run app.py`
- Run the tests: `python -m unittest discover -s tests`
- Run the evaluation: `python eval/run_eval.py --fresh`. It uses about 120 API requests from a small daily quota, so ask before running it.
- Score the saved answers again after a checker fix: `python eval/run_eval.py --rescore`. It makes no API requests.

## Rules

1. **The agent never writes.** Its `record_decision` tool is mapped to `propose_decision`. Only a button callback in `app.py` may call `tools.record_decision`. Do not rely on the system prompt for this: in an earlier evaluation, a model approved a blocked invoice although the prompt forbade it.
2. **Calculations belong in `src/tools.py`, not in the model.** Tools are deterministic and return JSON. On failure they return `{"error": "..."}` and never raise.
3. **At most four tools.** Extend an existing tool before adding a new one.
4. **Matching rule:** an invoice is matched if its PO and GR exist, it is not a duplicate, `qty_billed <= qty_received`, and its unit price is at most 2% above the PO.
5. **The app offers only models that were evaluated.** `MODELS` in `src/agent.py` is the single list for the app and for `eval/`.
6. **Keep tool output short.** The free tier limits tokens per minute, and every character a tool returns is sent back to the model.
7. **Never show a traceback to the user**, and never put an API key in code. Keys come from `.env` or from Streamlit Secrets.
8. The interface is in English, and amounts are in shekels (₪).

## When you change the agent

A change to the system prompt, the tools or `MODELS` makes `eval/results.json` out of date. Say so, and run the evaluation again before reporting any score. Do not change questions or expected answers after seeing the results. If the checker rejects a correct answer, fix the checker, add a test for that case and for a wrong answer that must still fail, and rescore all models.

## Git

Work on a branch and open a pull request that says what changed and why. Another team member reviews it. Do not commit to `main`.
