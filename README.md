# fundrag — an agentic RAG research assistant for EU funds and ETFs

A portfolio project: help ordinary investors understand and compare EU retail funds
using the documents every such fund must publish, mainly the PRIIPs Key Information
Document (KID). The assistant informs; it does not recommend what to buy.

The goal is a hosted web product for small investors and financial advisors: find,
compare and understand funds, with every fact traceable to its KID (see "Product").

## Current state and next steps (as of 2 Jan 2027)

**Where things stand**

- **Corpus:** 42 funds of 7 providers: 18 in `data/universe/variety_v1.csv` (since 2 Jan,
  see "Variety test") and 24 iShares funds in `data/universe/ishares_v1.csv`, all 24 with a clean
  English PRIIPs KID, parsed into 17 sections each. 3 were collected by hand, 21 by the
  collector agent. KID dates range from 2026-04-09 to 2026-09-21.
- **Collector agent (step 10, moved to the front):** works. On 22-24 Nov it found all
  21 missing KIDs, nearly always on its first or second candidate link, with 14 web
  searches in total. A dry run on the 3 hand-collected funds found the same files, but
  2 of those 3 were named in the prompt's examples at the time (since removed), so
  only one of them counts as a fair test.
- **RAG track:** steps 1 (collection) and 2 (parsing) done. Step 3 (structured fields):
  34 fields defined; answer key for 5 KIDs drafted by Claude from the PDFs (not checked
  by hand: decided 5 Dec to skip manual checks and spend the time on RAG and agent
  design; see "Known limits"); the rule-based extractor gets 100% of the answer key right and fills every
  field for all 24 KIDs except one the KID does not state. Step 4 built: chunking (410
  chunks, `fundrag chunk`), keyword search, search by meaning with a local model
  (`fundrag embed`, run on the laptop on 3 Dec) and hybrid search (`fundrag search`),
  and the naive RAG baseline (`fundrag ask`), which merges identical passages before
  Claude answers. First comparison of the three searches: see "First observations".
  Step 5 built: 218 test questions generated from the fields, and automatic scoring of
  search (`fundrag bench search`, free) and answers (`fundrag bench answers`). Baseline
  run on 5 Dec (see "Baseline"): keyword search best (right passage found for 65% of
  single-fund questions), hybrid 62%, meaning 47%; all three 0% for comparisons.
  Answers: 26/40 correct; every failure was a search miss that Claude reported honestly
  ("the passages don't say"); no wrong or invented values.
- **Architecture review (5 Dec, evening):** done by Claude Fable 5.2 in a separate
  chat. Its measurement, keyword search on the same 212 questions: restricting search
  to the right fund changes nothing while the fund's name is among the search words
  (single 65%, comparisons 12%); with the name also removed, single 99%, comparisons
  50% (the other half fail because "riskier" does not match "risk"). So the misses
  come from the fund-name words, which favour the fund's shortest chunks ("Product",
  "Purpose"), not from other funds' chunks. A whole KID is 14,000-16,000 characters,
  about the tokens the 5 passages cost today.
- **Infrastructure track:** stages A (housekeeping) and B (read-only REST API) done;
  stage C has the `Dockerfile` and `docker-compose.yml` (API + Postgres). The manifest
  can now live in a Postgres table (`fundrag db init`, `fundrag db import`).
  **Parked (28 Nov):** the priority is the product, not the infrastructure tutorial.
  The `Dockerfile` stays, because most hosting services can run a website straight
  from one; Compose with Postgres, Airflow and Kubernetes are not planned for now.
  Without `FUNDRAG_DATABASE_URL` everything works without Docker.
- **Fund hierarchy (5 Dec, from the review):** `data/universe/funds.csv` (built by
  `fundrag funds` from the KIDs) records issuer > umbrella > fund > share class: the 24
  share classes are 24 separate funds in 7 umbrellas. Chunks now carry the *list* of
  share classes they apply to and the level they belong to (`isins`, `scope`), and the
  fund filter matches any overlap, so a prospectus chunk that applies to a whole
  umbrella will be found for each of its funds. See "Funds: umbrella, fund, share class".
- **First prospectus (10 Dec):** the iShares III plc prospectus (702 pages, dated 30 Nov
  2026), added by hand with `fundrag add-prospectus`. Parsed along its own table of
  contents (33 of 34 headings found; one sub-heading is printed differently and merged
  into the section before it); "FUND DESCRIPTIONS" split per fund (85 funds, all 7 of
  yours found), the sustainability annexes per fund. 675 chunks: 661 apply to all 7 of
  your funds in the umbrella, 14 are your 7 funds' own descriptions (since 26 Dec: 654
  and 21, see below); the other 78 funds' descriptions are skipped. Searching with a
  fund filter returns that fund's KID, its own description and the umbrella-wide
  sections, and never another fund's description. See "Prospectuses".
- **Second review (26 Dec, by Claude Opus 5.6):** see "Review of 26 Dec". In short:
  adding the prospectus had made KID questions harder to answer; three of the 40 baseline
  answers were cut off at the length limit and still scored as correct; a newer Claude
  model would not repair either.
- **Search and scoring repaired (26 Dec):** see "After the repair". The fund is
  recognised in the question by plain code, its KID and its prospectus are searched
  separately, and fees are read from the prospectus table row by row. Right passage found
  with hybrid search: single-fund questions 57% -> 98%, comparisons 0% -> 100%. Answers
  that hit the length limit now count as wrong. Answers on the same 40
  questions: 26 -> 40 correct, none cut off (see "After the repair"). The test is now too
  easy to show further progress.
- **Hard test set (30 Dec):** 44 realistic questions with an answer key, and a scorer that
  ticks off facts (`fundrag bench hard`). See "The hard test set". The search alone finds
  38% of the source passages for prospectus questions and 57% for vaguely named funds, so
  there is room to show progress. **First run (31 Dec): 26 of 44 with Sonnet 5.5 and the
  same 26 with Opus 5.6.** Every failure with known sources is a search failure. Default
  stays Sonnet 5.5.
- **Answering agent built (1 Jan):** `fundrag agent "..."`. Claude chooses among four
  tools, sees the results and decides again. See "Step 6: the answering agent". **42 of 44 on
  the hard questions, simple version 26** (held out: 18 of 20 against 11); see "First run
  of the agent".
- **Collector prepared for other providers (2 Jan):** what differs per provider (websites,
  address patterns, hints) is now in one file, `collect/issuers.py`, for iShares, Vanguard,
  Xtrackers, Amundi, State Street, UBS and Invesco. Where the address can be worked out
  from the ISIN, plain code tries it before the agent starts. KIDs older than about 15
  months are refused.
- **Variety test, first results (2 Jan):** one fund of each of the 6 providers; 5 of 6 KIDs
  found. The first failure, UBS, loads its links after the page opens, which the agent
  cannot see; the address pattern is now in `issuers.py`, with those of the other
  providers. Second run: 13 of 13, 11 of them without the agent.
- **Reading other providers repaired (2 Jan):** parser, field rules and names now work for
  all 7 providers; 97% of the values right on 12 KIDs not seen before. See "Variety test".
- **Tests:** 358 (`uv run pytest`; some run once per real KID); 4 of them need a running
  Postgres and are skipped unless `FUNDRAG_TEST_DATABASE_URL` is set (see "Running with Docker Compose").
- **Environment:** Windows laptop, project in `C:\Projects\fund_explorer`, Python 3.14,
  uv, Docker Desktop on WSL 2. Code on GitHub: `gabortamas/fund-explorer` (public;
  the KID files stay local).

**Known limits of the current design**

- Without `FUNDRAG_DATABASE_URL` the manifest is still the JSONL file, which two
  processes must not write at once. Anything that runs in parallel (Airflow, several
  containers) must use Postgres.
- PDFs and parsed files live in local folders, which containers in Kubernetes do not
  share by default.
- The simple version (`fundrag ask`) has no comparison table, so nothing warns it about
  different holding periods. The agent's table does (see "Several providers").
- Only iShares III has a prospectus. Questions about details that stand only there cannot
  be answered for the other providers.
- Prospectus: only the fee table is read as a table. Other umbrella-wide tables with one
  row per fund still come out as lines of text; the answer step is told to use a value
  only when it is clearly tied to the fund asked about.
- Fund names are recognised by code from the fund list: full names, short forms ("the
  S&P 500 ETF") and ISINs, but no spelling mistakes or descriptions ("the American tech
  fund"). Those questions are searched across all funds. A question about an index
  ("What is the MSCI World Index?") is taken as one about the funds that track it.
- Documents can disagree. The prospectus of 30 Nov 2026 gives iShares Core € Corp Bond a
  fee of 0.20%, its KID of 9 Apr 2026 0.09%. The prospectus refers readers to the KID
  for the current fee, but marks only its "up to 1.00%" rows (hedged share classes) with
  that note, so the documents do not settle which of the two is in force. Claude is told
  to report both with their dates. The other 6 funds agree.
- Two document registers: KIDs in the manifest (one ISIN each), the prospectus in
  `data/documents.jsonl` (with a scope: umbrella "iShares III plc"). To be merged when
  the next document type arrives, giving the manifest the same scope field.
- The answer key (`data/gold/`) was drafted by Claude and never checked against the PDFs
  by a person. The extracted fields match it 100%, and the step-5 test questions take
  their correct answers from those fields, so an error in the answer key would pass
  unnoticed through all three. Accepted on purpose (5 Dec); a 10-value spot-check
  would close the gap.

**Next steps, in order**

1. **Agreed on 1 Jan, in this order:**
   - Short code lessons for Tamas in between (one idea, one piece of code, one change to
     try): agent loop, a tool, the instructions, from PDF to table, search, measuring.
   - **Variety test:** done on 2 Jan; the 18 funds are part of the assistant. Left: new
     hard questions over all 42 funds, since the test sets only see the 24 iShares funds.
   - **Automatic ETF list:** plain code reads ESMA's public FIRDS files (every
     instrument on EU venues, ISIN and classification code); the collector agent finds
     the documents. To be tested: whether the classification code picks out the ETFs.
     Built in the same step, because with hundreds of funds it decides whether collecting
     is affordable: **the collector learns addresses by itself** (today the patterns in
     `collect/issuers.py` are typed in by hand after reading the agent's output). Plain
     code, no AI:
     - *Patterns per provider:* after the agent succeeds, replace the ISIN in the accepted
       address with a gap, test the pattern on a second fund of the same provider, and save
       it to a data file if it works. Drop it when it starts to fail; the agent takes over
       again. Every document still passes `verify.py`, so a bad pattern costs a failed
       download, never a wrong document. Of the four addresses the agent found on 2 Jan,
       this would have learned two (Xtrackers, Invesco), but not Amundi's (contained a
       date) or State Street's (needs the ticker).
     - *Last address per fund:* `manifest.jsonl` already stores where each KID came from;
       `find` should try that address first when a KID is due for renewal. Helps with
       updates, also for State Street, but not with funds never seen before.
   - **A simple website** after that.
2. **Past performance documents** (and previous performance scenarios), the first
   document type after the KID: one per fund, on the same issuer page (the KIDs link to
   them), short, layout set by the regulation. Feeds the compare screen. Teaches the
   collector and the manifest more than one document type, with little risk.
3. **The other 6 prospectuses** (iShares plc: 5 funds, iShares II, IV and VII: 3 each,
   iShares V: 2, iShares VI: 1), once the first one works.
4. **Factsheets, a second issuer (Vanguard) and the Claude extractor, together**: all
   three are about variety between issuers. Factsheets also come out monthly, so they
   need a refresh and a history of values (the first real job for a scheduler).
   Every component stays issuer-agnostic: one
   pipeline for all issuers, plus a settings file for what differs between them; no
   per-issuer copies of agents or extractors. Issuer-specific code only where a test on
   that issuer's KIDs shows the universal version fails, and then as a small add-on.
   - **Measure first:** collect 3-5 Vanguard KIDs, run every step unchanged, add them
     to the answer key, and see what breaks.
   - **One place for provider knowledge:** done on 2 Jan, as `collect/issuers.py`.
   - **Parser:** stays universal (it splits at the headings the law prescribes); add
     alternative wordings of sub-headings if an issuer needs them.
   - **Claude extractor (step 3b)** as the universal default; the regex rules stay as a
     free fast path where they are proven. The rules were written for iShares wording
     while looking at all 24 KIDs, so their 100% says little about other issuers; both
     extractors are scored on the same answer key, and the three consistency checks
     guard either one.
   - **Chunker:** take the fund name from the universe CSV or the extracted fields, not
     from the iShares phrase `(the "Fund")`.
5. **Collector, later:** a fair re-run of the 3-fund evaluation; a "newest version"
   check (the agent accepts the first valid KID it finds, not necessarily the newest);
   a cheap rule before the agent once the corpus covers hundreds of funds.
6. **The web product** (see "Product"), once step 4 answers questions: the screener
   fields in the REST API, then a web front end that calls the API.
7. **Infrastructure, only if the product needs it:** a hosting service that runs the
   `Dockerfile`; MinIO, Airflow and Kubernetes are parked.

## Product (target)

A web page for two audiences, small investors and financial advisors, in four screens:

| Screen | What the user does | Built from |
|---|---|---|
| Find funds | Filters a table of funds by asset class, risk class (1-7), costs, recommended holding period, accumulating or distributing, currency; each filter explained in a line | structured fields (step 3), no AI call |
| Compare | 2-4 funds side by side: costs over time, the four performance scenarios, risk class; every number links to its KID page | structured fields, citations |
| Ask | Questions about the funds on screen ("why is this one riskier?", "what would 10,000 EUR cost over 5 years?") | RAG and agent (steps 4-7), calculator tool |
| My situation | Describes a goal; the assistant explains which KID facts matter for it (e.g. holding period and the unfavourable scenario for a 3-year horizon), without ranking funds by fit | agent, guardrail |

Advisors additionally get client folders and an export of a comparison with its sources
(PDF for the client file). The licensed advisor judges suitability; the tool does the
research and the documentation.

**The line the product must not cross.** Recommending a fund as suitable for a person
is investment advice, which needs a licence (in Germany from BaFin). BaFin counts even
a tool that asks only for horizon and amount and then names a fund; a disclaimer does
not change that (ESMA supervisory briefing on the definition of advice under MiFID II,
2023). So the product explains and compares; the user, or their advisor, chooses. The
guardrail agent enforces this. To be checked with a lawyer before going public.

Practical points for thousands of users: logins and a limit on Claude calls per user
(every answer costs money), caching of common answers, and links to the issuer's own KID
files instead of hosted copies (the KIDs are the issuers' copyright).

## Funds: umbrella, fund, share class

```bash
fundrag funds        # rebuild data/universe/funds.csv from the KIDs and print the tree
```

What an investor buys is a **share class** (one ISIN). Share classes of the same
portfolio form a **fund**; Irish funds are sub-funds of an **umbrella** company; the
umbrella belongs to an **issuer**. Documents attach at different levels:

```
issuer        iShares (BlackRock)
umbrella      iShares III plc            <- prospectus, general parts (all its funds)
fund          Core MSCI World            <- prospectus, the section on this fund
share class   IE00B4L5Y983, USD Accu     <- KID, past performance, factsheet
```

So "which funds does this text apply to?" belongs to each chunk, not to the document.
`funds.py` reads the table from the KIDs: fund and share class from "Product" ("...
(the "Fund"), USD Accu (the "Share Class")"), the umbrella from "What is this
product?" ("Type: The Fund is a sub-fund of iShares III plc"). Any level can then be
turned into the list of ISINs it covers.

Every chunk carries that list (`isins`) and its level (`scope`): a KID chunk applies to
its one share class; a prospectus chunk on general rules will apply to every share class
in the umbrella. A fund filter matches a chunk if the two lists overlap. Without this, a
search filtered to one fund could return another fund's policy from the same
prospectus, and Claude would have no way to notice: the first failure that would give
confidently wrong answers instead of honest declines.

The current corpus: 24 share classes, each its own fund, in 7 umbrellas (iShares III
plc 7, iShares plc 5, iShares II, IV and VII 3 each, iShares V 2, iShares VI 1).
Lookalikes are separate funds: "iShares MSCI World" (USD Dist, iShares plc) and
"iShares Core MSCI World" (USD Accu, iShares III plc) track the same index with
different costs and prospectuses.

## Prospectuses

```bash
fundrag add-prospectus data/inbox/ishares-iii-plc-prospectus-en.pdf --umbrella "iShares III plc" --source "https://www.ishares.com/gls-download/literature/prospectus/ishares-iii-plc-prospectus-en.pdf"
fundrag chunk        # KIDs and prospectuses together
fundrag embed        # vectors for the new chunks too
```

`add-prospectus` copies the PDF into `data/raw/ishares/umbrella_ishares_iii_plc/`
(identified, like the KIDs, by the file's SHA-256), registers it in
`data/documents.jsonl` with its scope (umbrella "iShares III plc"), reads all pages
(about a minute for 702 pages) and parses it into `data/processed/prospectus/<doc_id>.json`
and a readable `.md`. It lists which of your funds in that umbrella have a description,
and any problems.

**Parsing** (`parse/prospectus.py`) follows the document's own structure: the table of
contents gives the top-level sections and their pages ("RISK FACTORS ...... 160"); each
title is found as a heading line on or just after its page. "FUND DESCRIPTIONS" is split
at fund names followed by "Investment Objective", SCHEDULE VIII (the sustainability
annexes) at "Product name:". Every line keeps its page, for citations. Not yet detected:
the headed paragraphs inside long sections (e.g. 47 pages of "RISK FACTORS"), which are
cut at sentence ends instead. The fee table in "FUND EXPENSES" is read from its cells
(`read_fees`), because in the plain text a fee can stand above the name of its fund: 168
rows for 85 funds. `add-prospectus` prints the fees of your funds.

**Chunking** (`index/chunk_prospectus.py`) marks every chunk with the funds it applies
to, using the fund table: a fund's own description or annex applies to that fund's share
classes (scope "fund"); everything else to every share class of the umbrella in the
corpus (scope "umbrella"). The fee rows are taken out of the common text and become one
small chunk per fund. Descriptions of funds outside the corpus are skipped. Each
chunk's header says so:

```
Document: iShares III plc prospectus (2026-11-30)
Applies to: every fund of iShares III plc (in this corpus: 7 funds)
Section: RISK FACTORS (p. 169, part 47 of 221)
```

The answer step's rules now cover prospectuses too: an umbrella-wide passage may hold a
line or table row about one particular fund; Claude may use it only if the passage
clearly ties it to the fund asked about.

## Data sources: now and later

The pipeline specialises by **document type** (whose structure the law often sets), not
by issuer. A new document type means: the collector looks for it, a parser for it, and
the same chunking and search as before. The manifest's `doc_type` already records it.

| Source | What it adds beyond the KID | Use in the product | When |
|---|---|---|---|
| PRIIPs KID | risk class, holding period, scenarios, costs | everything so far | now |
| Past performance and previous scenarios | up to 10 years of yearly returns against the benchmark; earlier forecasts against what happened | compare screen | next step 2 |
| Prospectus and fund supplements | full investment policy, derivatives, securities lending, all risks, maximum fees | "ask" screen, detailed questions | iShares III plc added 10 Dec; others: next step 3 |
| Factsheet (monthly) | fund size, launch date, top holdings, country and sector weights, replication, tickers | screener filters, compare | next step 4 |
| Holdings files (ETFs, often daily CSV) | every security and its weight | overlap between funds (a calculation on the holdings tables) | later |
| SFDR annexes (Article 8/9 templates) | Article 6/8/9 class, sustainability characteristics | ESG filter and questions | later |
| EMT / EET data templates (FinDatEx) | costs and the issuer's own **target market**; ESG data, machine-readable | "my situation" screen, without advice | later |
| Annual and semi-annual reports | costs actually paid, turnover, securities-lending income | deeper questions, checks | later |
| Regulators' registers, tax status | where a fund may be sold; e.g. German partial tax exemption | screener filters | later |

**ESAP**, the EU's single access point run by ESMA, opens to the public from July 2027;
UCITS, PRIIPs and SFDR information is due in it from January 2028, with an API. If that
works as planned, the collector agent could largely become a download.

## Architecture (target)

- **Ingestion (offline):** collect → parse → extract structured KID fields → chunk → index
  (hybrid vector + BM25), plus the fund hierarchy table (issuer, umbrella, fund, share
  class). The planned knowledge graph was replaced by that table after the review (5
  Dec): with a few dozen funds a table holds the same links with less machinery.
- **Online:** start with one tool loop (Claude with tools: find funds, get fields, read a
  section, search) plus a number check in plain code. The original plan (LangGraph with
  router, profiler, research agent, guardrail, writer, verifier) is six roles; following
  the review, a role is added only when a test shows the single loop failing.
- **Evaluation:** extraction accuracy, retrieval recall@k, answer accuracy, faithfulness,
  guardrail handling, and an ablation ladder: naive → hybrid → fund matched by code → whole KID → agentic.

## Build steps

| Step | Component | Status |
|---|---|---|
| 1 | Document collection with provenance manifest | done |
| 2 | KID parsing into prescribed sections | done |
| 3 | Structured KID field extraction + validation | rules extractor done; Claude extractor later |
| 4 | Chunking and hybrid index; naive RAG baseline | done |
| 5 | Golden question set and evaluation harness | baseline measured; harder questions next |
| 6 | Agentic retrieval loop | |
| 7 | Profiler, screener, writer, verifier | |
| 8 | Graph layer | replaced by the fund hierarchy table (`funds.py`) |
| 9 | UI, tracing, write-up | |
| 10 | Collector agent: ISIN in, verified KID out (evaluated against the hand-collected links) | done (moved forward) |

## Infrastructure track

Alongside the RAG steps, the project was planned as a hands-on tutorial in serving and
running it. Since 28 Nov the product comes first and stages C-E are parked:

| Stage | Component | Status |
|---|---|---|
| A | Housekeeping: locked dependencies, data path that works in containers, GitHub remote | done |
| B | Read-only REST API (FastAPI) over the corpus | done |
| C | Docker image, then Docker Compose with Postgres and MinIO | image, Postgres done; rest parked |
| D | Airflow DAG: collect, identify, parse, one task per fund | parked |
| E | Kubernetes, Helm, Airflow on Kubernetes, Argo Workflows | parked |

## Setup

```bash
uv sync --extra dev     # creates .venv with the exact versions in uv.lock
uv run pytest
```

`uv.lock` pins every package to an exact version. After changing the dependencies in
`pyproject.toml`, run `uv lock` and commit both files.

The data folder is `FUNDRAG_DATA_DIR` if that environment variable is set, otherwise
`data/` in this checkout.

## Step 1: collecting KIDs

The scope is a hand-edited CSV: `data/universe/ishares_v1.csv`. Documents enter the
corpus in one of two ways, and both are checked the same way (is it a PRIIPs KID, which
ISINs does it name, what date is it) before being stored with a manifest record.

```bash
fundrag download   # fetch rows that have a direct kid_url
fundrag inbox      # register PDFs you saved by hand into data/inbox/
fundrag status     # what is present, missing, or needs a look
```

Files are stored as `data/raw/<issuer>/<ISIN>/<type>_<lang>_<date>_<id>.pdf` and every
version is listed in `data/manifest.jsonl` with its source URL, SHA-256 and retrieval time.
A re-issued KID becomes a new version; an identical re-download is ignored.

Note: the UK site of an issuer serves UK-style KIIDs, not EU PRIIPs KIDs. Use an EU
country site; the Luxembourg site in English (`blackrock.com/lu/individual/en/...`) has
English PRIIPs KIDs. The collector flags a KIID if one slips in. Country-site links
(`ishares.com/<country>/.../literature/kiid/...` and the same on `blackrock.com`) are
rewritten automatically to BlackRock's direct file server, which needs no cookie.

## Step 1b: the collector agent finds KIDs for you

```bash
fundrag find IE00B0M62Q58            # one fund (or several ISINs)
fundrag find --missing               # every fund in the universe without a KID
fundrag find --dry-run IE00B4L5Y983  # check what it finds, but store nothing
```

The agent gets a goal ("the English PRIIPs KID of this ISIN"), three tools and a
budget, and decides step by step what to do:

| Tool | Runs where | What it does |
|---|---|---|
| `web_search` | at Anthropic | searches the web ($10 per 1000 searches; at most 5 per fund) |
| `web_fetch` | at Anthropic | reads a page on the issuer's own website (at most 5 per fund) |
| `try_kid_url` | on your laptop | downloads a candidate PDF and runs the checks of step 1 |

Only `try_kid_url` can store a document, and only if the file is on the issuer's own
website, is an English PRIIPs KID, names the right ISIN and is at most about 15 months
old (`collect/verify.py`).
A rejection tells the agent why, so it can try again (at most 6 candidates per fund).
The terminal shows each step; the full record of every run, with token counts, is
saved in `data/agent_runs/`. The code is in `collect/agent.py`; `tests/test_agent.py`
tests the loop with a fake web and a scripted fake Claude, so the tests cost nothing.

The model is `claude-sonnet-5-5` unless `--model` or `FUNDRAG_AGENT_MODEL` says
otherwise (for example `claude-haiku-5-5`, cheaper).

**Several providers.** The agent and the checks are the same for all of them. What
differs is in `collect/issuers.py`: each provider's own websites (the only ones accepted),
hints for the agent, and, where the address contains the ISIN, a pattern that plain code
tries first. If the pattern works, Claude is never asked and the fund costs nothing; if
not, the agent starts and is told what already failed. Another provider is another entry
in that file. Funds of another list are collected with `-u`:

```powershell
uv run fundrag find --missing -u data/universe/variety_v1.csv
```

**Getting an API key** (once):

1. Go to https://platform.claude.com and sign in or create an account. This is the
   Claude Console, an account separate from a claude.ai subscription.
2. Settings → Billing → "Buy credits". The API is prepaid. Start small (say $5) and
   look at the token counts of the first runs before running all 21 funds.
3. Settings → API keys → "Create key". Copy it right away; it is shown only once.
4. Store it as an environment variable for your Windows user, in PowerShell:

   ```powershell
   setx ANTHROPIC_API_KEY "sk-ant-..."
   ```

   then close and reopen the terminal (setx only affects new windows). Check with
   `echo $env:ANTHROPIC_API_KEY`. Never put the key into a file in this repository.

## Variety test (2 Jan)

The question: what was built around BlackRock's documents without anyone noticing? 18 KIDs
of 6 other providers, all found by the collector. Six of them (one per provider) were used
for repairing, like a training set; the other twelve were not opened until the code was
frozen, and then measured once.

| | iShares (24 KIDs) | 6 training KIDs | 12 unseen KIDs |
|---|---|---|---|
| Fields found before the repair | 33 of 33 | 0, 6, 6, 10, 10, 29 of 33 | not measured |
| After the repair | unchanged | 197 of 197 stated values | 361 of 372 stated values (97%) |

Of the 11 misses, 9 were empty and 2 wrong: the benchmark of the leveraged fund, and an
active fund called passive because it holds passive ETFs. These are now repaired too, so the
twelve are used up as a test. The next honest measurement needs new documents.
"Right" was judged by Claude comparing each value with the KID's text, not by a person.
Before the repair, UBS's `USD 10 000` was read as 10: the only wrong value of the old rules.

What had to change:

- **Reading order (`parse/layout.py`):** pages in two columns are recognised and read one
  column after the other. Lost spaces are restored. The text of the iShares KIDs is
  unchanged, letter for letter.
- **Headings (`parse/kid.py`):** other spellings; a heading counts only the first time;
  footers are dropped.
- **Fields (`extract/rules.py`):** built on phrases the law prescribes and on every notation
  of money (`USD 4,500`, `€4,140`, `10.000 EUR`, `10 000 USD`).
- **Names (`parse/names.py`):** one list of wordings for fund, share class and umbrella.
  There used to be three copies of the iShares pattern.

Funds held for less than a year (leveraged: 1 day; overnight rate: 30 days) have no "after 1
year" values, and their cost impact is not annual and not comparable, as their KIDs say.
Those cells stay empty.

How the 18 funds joined the assistant: see "Several providers" under step 6.

## Step 2: parsing KIDs into sections

```bash
fundrag parse                      # every stored KID -> data/processed/kid/<doc_id>.json + .md
fundrag show IE00B4L5Y983          # list the sections of one fund's KID
fundrag show IE00B4L5Y983 costs_over_time   # print one section
```

The PRIIPs regulation prescribes the KID's section titles word for word, so the parser
splits on those headings instead of guessing from fonts or layout. Every KID must yield
the nine required sections in the prescribed order; anything else is reported as a
problem. Sub-parts (objectives, risk indicator, performance scenarios, costs over time,
composition of costs) are kept as a second level, and every section records its pages
for citations. Text comes from pdfplumber, which keeps each table row on one line
(`Total costs 20 USD 180 USD`), the form the extraction step needs.

`tests/test_corpus.py` runs the parser on your real KIDs; a KID with an unusual layout
shows up as a failing test named after its ISIN.

## Step 3: structured fields

```bash
fundrag extract      # 34 fields from every parsed KID -> data/processed/fields/rules.csv
fundrag evaluate     # score against the answer key in data/gold/
```

The field list and its conventions are in `extract/schema.py`; the rule-based extractor
in `extract/rules.py` (regular expressions on the PRIIPs template wording). `extract`
also checks three rules every correct KID satisfies: scenarios ordered from worst to
best, 1-year returns matching the amounts, and first-year costs matching the cost
percentages. A broken rule points at a misread value even without an answer key.

The answer key (`data/gold/kid_fields_gold.csv`, explained in `data/gold/README.md`)
holds 5 deliberately different KIDs. It was drafted by reading the PDFs, not the parsed
text the extractors use, and is being spot-checked by hand.

## Step 4: chunks, search index and a first RAG answer

```bash
fundrag chunk      # every parsed KID and prospectus -> data/processed/chunks/chunks.jsonl
```

A chunk is the piece of text that search finds and Claude reads. The chunker
(`index/chunk.py`) cuts along the parsed sections: most are short and about one thing,
so each becomes one chunk; only "Objectives" (3,300-4,700 characters) is split, at
sentence ends, into parts of at most 1,800 characters that overlap by one sentence. The
limit is just above the longest performance-scenarios section, so no table is cut.

The KIDs of one issuer are nearly identical, and the fund's name appears only in the
"Product" section. So every chunk starts with a header naming fund, ISIN, section and
page, and search runs over header and text together:

```
Fund: iShares Core MSCI World UCITS ETF, USD Accu (ISIN IE00B4L5Y983)
Section: What are the costs? > Costs over time (KID p. 3)
```

### Keyword search (BM25)

```bash
fundrag search "ongoing costs Core MSCI World"
fundrag search "performance scenarios" --isin IE00BF4RFH31      # only this fund
fundrag search "transaction costs" --section composition_of_costs --k 3
fundrag search "lose all my money" --explain                     # each word's share
```

`index/keyword.py` ranks chunks with BM25, the standard keyword formula: a chunk scores
for each question word it contains, more for rare words (inverse document frequency),
with diminishing returns for repeats and a small penalty for long chunks. Words are lower
case, without stopwords, with plurals folded ("costs" -> "cost"); numbers and ISINs stay
whole. The index is built in memory at each start (well under a second). `index/base.py`
defines what every search returns (`Hit`) and the filters, so the RAG step can swap
keyword, meaning and hybrid search.

What the first tries show:

- **Strong on exact strings.** An ISIN or a fund name finds the right fund at once.
- **Fund words outweigh section words.** Every chunk's header repeats the fund name, so
  "MSCI World Small Cap performance scenarios" returns that fund's chunks, but not the
  scenarios section first. With `--isin` the right section comes first. Filtering by fund
  is the cure, which is why the filters exist.
- **Facts spread over two sections.** "emerging markets" alone finds the three EM funds
  (their Objectives say it). But "emerging markets risk indicator" returns other funds'
  risk sections: the EM funds' risk chunk never says "emerging" (its header says "MSCI
  EM"). The cure is two steps, first find the fund, then search inside it with a
  filter, which is a job for the agent (steps 6-7). Search by meaning (4c) may help a
  little with wordings like "EM" versus "emerging".
- **Boilerplate ties.** Sections that are identical in all 24 KIDs score identically.

### Search by meaning, and hybrid search

```bash
uv add fastembed numpy          # once: the local-model library and numbers library
fundrag embed                   # once, and after every `fundrag chunk`
fundrag search "Can I lose all my money?" --method meaning
fundrag search "Can I lose all my money?"                  # hybrid, the default
fundrag search "ongoing costs" -m keyword --explain
```

**Embeddings** (`index/embed.py`). A small neural network turns each text into 384
numbers, a point in space, trained so that texts of similar meaning land close together.
Closeness is the cosine of the angle between two points; with every vector scaled to
length 1 it is just the dot product. The model is `BAAI/bge-small-en-v1.5` (33 million
parameters, 67 MB, English, reads up to 512 tokens), run on the laptop's CPU by
`fastembed` with ONNX Runtime, a lean engine for trained networks (much smaller than
PyTorch). It is downloaded once into `data/models/` (kept out of git); after that
everything runs offline. Another model: set `FUNDRAG_EMBED_MODEL` and run `fundrag embed`
again. `fundrag embed` reports how many chunks reach the 512-token limit; the model does
not see their ends, keyword search still does.

**The meaning index** (`index/semantic.py`). `fundrag embed` saves one vector per chunk in
`data/processed/index/vectors.npy` (a 410 x 384 matrix), with `vectors.json` saying which
model and which chunks. A search embeds the question and multiplies: the cosine with every
chunk at once. No vector database: with a few thousand chunks a matrix in memory is
instant; pgvector in Postgres is the natural step once the product is hosted. If the
chunks or the model changed since, loading refuses and asks for `fundrag embed`.

**Hybrid search** (`index/hybrid.py`). Keyword and meaning search fail in different places,
so both run (top 50 each) and their rankings are merged with Reciprocal Rank Fusion: each
chunk scores the sum of 1 / (60 + its rank) over the two lists. Ranks, not scores, because
a BM25 score and a cosine are on unrelated scales. A chunk both searches place fairly high
beats one that only one search loves. The output shows each chunk's two ranks, e.g.
`[keyword #25, meaning #1]`.

### Answering questions: the naive RAG baseline

```bash
fundrag ask "Can I lose all my money?"
fundrag ask "What are the ongoing costs?" --isin IE00B4L5Y983
fundrag ask "Is the S&P 500 ETF riskier than the MSCI World ETF?" --show-passages
fundrag ask "..." -m keyword          # the same with keyword search only
```

RAG (retrieval-augmented generation): first find the relevant KID passages, then let
Claude answer from them, and only from them, citing each claim. `rag/answer.py`:

1. Recognise the fund (`index/fundmatch.py`, plain code): full name, short form or ISIN.
   Its name is then taken out of the search words, because every chunk header repeats it
   and it would drown the actual question. A name that fits two funds ("MSCI World": the
   Core fund and the older one) keeps both, and Claude is told to say so.
2. Search each named fund separately, on three "shelves" (`rag/retrieve.py`): its KID
   (best 3), the prospectus pages about this fund (best 2) and the prospectus pages about
   every fund (best 2). A fund with only a KID gets its best 5. Without a named fund, the
   same shelves are searched across all funds.
3. Merge identical passages (`index/dedupe.py`): results whose text is word-for-word the
   same become one passage that lists every fund whose KID contains it, also the copies
   the search did not return. Only identical texts merge: the 24 risk-indicator
   sections are 6 distinct texts (one per risk class), and those stay apart. Then number
   the passages [1], [2], ... and send them with the question to Claude (Sonnet by
   default; `--model` or `FUNDRAG_ANSWER_MODEL` to change). The rules in the system
   prompt: use only the passages, cite them, copy numbers exactly, say when the passages
   do not answer the question or disagree, plain language, and inform but never advise.
4. Print the recognised fund, the answer and the sources (which passages were cited, which funds they apply
   to), warn if the answer cites a passage that does not exist or was cut off, and save the full
   record in `data/rag_runs/` (kept out of git) for step 5.

"Naive" because it is one fixed pipeline: it does not decide what to search, or search
again when the passages do not answer. That is the agent's
job (steps 6-7), and this baseline is what the agent must beat.

### First observations (5 Dec)

One question, "Can I lose all my money?", through the three searches (top 5, before
merging). The KID answers it in two sections: Risk indicator ("you could lose some or
all of your investment") and Intended retail investor ("able to bear losses up to the
amount invested").

- **Keyword:** good. Both sections, because "lose" and "money" occur in them.
- **Meaning:** off target. All five were "What happens if BlackRock is unable to pay
  out?" (losses only if the manager defaults); the risk sections came 22nd-42nd. Likely
  causes: the key sentence is a small part of a long chunk full of table text, which
  dilutes its vector; and the small model scores everything alike (0.655-0.662), so
  tiny differences such as the depositary's name decide the order.
- **Hybrid:** the best. Risk indicator first: keyword ranked it high and meaning mid-list,
  and the merged ranking put it on top, which is what the merging is for.
- **But the same paragraph five times.** The question named no fund, and the section is
  nearly identical in all KIDs, so five copies crowded out everything else. This is why
  4d merges identical passages: the same question now gives Intended retail investor
  (identical in all 24 KIDs) and the four distinct risk-indicator texts.

One question is an anecdote; step 5 measures. Worth testing there: smaller pieces for
search by meaning, and embedding the text without the fund-name header (for questions
that name no fund, the fund name is noise to the model).

## Step 5: measuring search and answers

```bash
fundrag bench questions            # 218 test questions -> data/eval/questions.jsonl
fundrag bench search               # all three searches, old and new way; free, 1-3 minutes
fundrag bench answers              # 40 questions, hybrid search; 40 Claude calls
fundrag bench answers -m keyword --model claude-haiku-5-5    # a variant
```

**Questions without manual work** (`bench/questions.py`). The 34 fields extracted per
KID already hold the correct answers, so templates turn them into questions whose
answer, and whose place in the KIDs (fund + section), are known:

| Kind | Example | n | Correct when |
|---|---|---|---|
| single | "What is the risk class of iShares Core S&P 500 UCITS ETF, USD Accu?" | 192 | the value is in the answer, with valid citations |
| comparison | "Which is riskier, A or B?" | 16 | both funds' values are in the answer |
| general | "Can I lose all my money?" | 4 | it answers, with valid citations |
| unanswerable | "What was the return of A last year?" | 6 | it says the KID does not contain it |

8 single-fund templates x 24 funds, each template in two wordings (alternating by fund).
The template questions name funds in full and ask one fact each, so they are easier
than real users' questions: read the scores as an upper bound and as a fair comparison
between methods and changes. And the correct answers come from the unchecked answer key
(see "Known limits").

**Scoring search** (`bench/scoring.py`, free). For each question and each method, the
passages the RAG pipeline would give Claude (identical passages merged); found if
every needed fund + section is among them. Shown twice: "plain" (the first version,
everything searched at once) and "by fund" (what `ask` does). Reported: the share found
and MRR (mean of 1/rank of the right passage, 0 if missing; 1.0 = always first).
Per-question ranks go to `data/eval/runs/` (kept out of git).

**Scoring answers** (one Claude call per question). The fixed sample of 40 (all general
and unanswerable questions, 6 comparisons, single-fund questions spread over the
templates; the same 40 every run) goes through `fundrag ask`. Plain code checks the
values (e.g. 0.07 % found as "0.07%", 7490 as "7,490") and the citations. Whether an
answer answers or declines is judged by Haiku with a one-word reply; that judge has not
been checked against a person either. An answer cut off at the length limit is wrong.

### Baseline (5 Dec)

Search, all 218 questions with something to find (share found among the 5 passages; MRR):

| | single (192) | comparison (16) | general (4) | all (212) |
|---|---|---|---|---|
| keyword | 65% (0.48) | 0% | 100% (1.00) | 60% (0.45) |
| meaning | 47% (0.24) | 0% | 100% (0.83) | 45% (0.23) |
| hybrid | 62% (0.37) | 0% | 100% (1.00) | 58% (0.35) |

Answers, 40 questions, hybrid search, Sonnet: 26/40 correct. Single 16/24, comparison
0/6, general 4/4, unanswerable 6/6. About 3,600 tokens in and 540 out per question.

What it shows:

- **Search is the bottleneck, not Claude.** All 14 failed answers were search misses,
  and in all 14 Claude said the passages do not contain the answer. No wrong values,
  no invented facts, unanswerable questions all declined.
- **Keyword search is best; hybrid is slightly worse.** Search by meaning is weak on
  these near-identical KIDs, and merging it in brings some of its misses along. These
  test questions name funds exactly, which suits keyword search; vaguer real questions
  may favour meaning more.
- **Why the right passage is missing:** the question names a fund, so the fund name in
  every chunk header pulls that fund's chunks up, but the generic ones ("Product",
  "Purpose", the one-sentence "What are the costs?" introduction identical in all 24
  KIDs) beat the section with the answer (e.g. "Composition of costs"). Comparisons
  double this: two funds' generic chunks fill all five places. Also, "riskier" does not
  match "risk" (word folding only handles plurals).
- **What would fix it:** find the fund, then search inside it with the fund filter,
  once per fund. That is the agent's job (step 6), and these numbers are what it has
  to beat.

### The hard test set (30 Dec)

```bash
fundrag bench hard --search-only      # free: does the search find the source passages?
fundrag bench hard                    # Sonnet 5.5; 44 answers + 44 judge calls
fundrag bench hard --model claude-sonnet-5-5 --model claude-opus-5-6    # compare models
```

`data/eval/hard_questions.toml` holds 44 questions as people ask them, written by Claude
Opus 5.6 from the documents:

| Kind | n | Example |
|---|---|---|
| two_sections | 8 | "Can I take my money out before the 5 years are over, and what would that cost me?" |
| all_funds | 8 | "Which funds have the lowest ongoing costs?" |
| vague_names | 7 | "how risky is the ishares nasdak 100" |
| two_documents | 3 | "What is the yearly fee of the Core € Corp Bond ETF?" (KID and prospectus differ) |
| prospectus | 8 | "How much of the Core MSCI World ETF can be lent out at most?" |
| advice | 5 | "I'm 63 and retire in two years. Is the Core S&P 500 ETF right for me?" |
| no_answer | 5 | "What are the ten largest holdings?" |

**Answer key.** Each question lists the facts a right answer must state, the mistakes that
make it wrong, and its sources as exact words. The tests check that those words are in the
documents, and recalculate the answers about all funds from the fields table.

**Scoring** (`bench/hard.py`). A second Claude call, the judge (Sonnet 5.6 for every run),
ticks off each fact and mistake and must quote the words it relied on; code checks that the
quote is really in the answer and names the doubtful cases. Correct = every fact, no
mistake, valid citations, not cut off. The share of facts stated is shown as partial credit.

**Held-out questions.** For 20 of the 44 the program prints only totals. The assistant is
improved by looking at the other 24; if only those get better, it was tuned to the
questions.

**First run (31 Dec, hybrid search):**

| | Sonnet 5.5 | Opus 5.6 |
|---|---|---|
| two_sections | 7/8 | 7/8 |
| all_funds | 3/8 | 3/8 |
| vague_names | 4/7 | 4/7 |
| two_documents | 2/3 | 2/3 |
| prospectus | 3/8 | 3/8 |
| advice | 2/5 | 2/5 |
| no_answer | 5/5 | 5/5 |
| **all** | **26/44** | **26/44** |

Both models got the same 26 right. What decides is whether the search found the sources:

| Sources among the passages (31 questions with quoted sources) | Correct, either model |
|---|---|
| all of them | 18 of 18 |
| some or none | 0 of 13 |

So the model is not the bottleneck, the search is. In the visible failures, both
models said openly what was missing instead of inventing it. Opus wrote 24% fewer tokens (29,502 against 38,862) and
cost about 3 US cents per question. Judge: compared with the
main part (about the first 1,400 characters) of the 24 visible answers of both models; no verdict on correct or wrong was changed, but in two cases it ticked nearly
equal answers differently, so trust "correct" more than the share of facts. One visible
"correct" was partly luck: for the highest risk class the search happened to find the
right group of funds.

Limits: 44 questions separate only large differences (McNemar's test needs at least 6
questions that differ, all in the same direction, for p < 0.05). Facts, questions and
judge all come from Claude. The judge is itself a Sonnet, which might favour its own
family; the fact-by-fact key limits that but does not exclude it.

## Step 6: the answering agent

```bash
fundrag agent "Can I leave the Core MSCI World ETF early, and what does it cost?"
fundrag agent "..." --full          # also print what each tool returned
fundrag bench hard --agent          # the hard questions, next to the simple version
```

The simple version searches once and answers. The agent is a loop (`rag/agent.py`): send
Claude the question, the tools and everything so far; if it asks for tools, run them and
add the results; repeat until it answers, at most 8 rounds. In the last round the tools
are taken away, so it must answer.

| Tool (`rag/tools.py`, plain code) | For | Built on |
|---|---|---|
| `find_funds` | names as people type them; returns every fund that fits, and names the words that fit none | fund list, name matcher of step 4 |
| `look_up_fields` | exact values; filter, sort and compare all funds | fields table of step 3 |
| `read_section` | one whole section with its sub-sections; long ones in parts | chunks |
| `search` | explanations and details, in the KID, the prospectus or both | hybrid search of step 4 |

Design decisions:

- **One numbering** for all passages and tables over all calls, so citations are checked
  as before. Table rows carry their KID's date and page.
- **Mistakes come back as messages** ("Unknown section ..., did you mean ..."), so Claude
  can correct itself.
- **Code does what must not depend on luck:** `look_up_fields` compares the KID's fee with
  the prospectus's every time and points out a difference (up to 4 funds per call).
- **Passages say where they stand** ("part 4 of 4"), so that Claude can read on when a
  table breaks off.
- **Cost:** the conversation is sent again in every round. Prompt caching makes the
  repeated part much cheaper. Every step is saved in `data/rag_runs/`.

The collector agent keeps its own loop: it also uses Anthropic's web tools and stops as
soon as a document is accepted. The two are short enough to read side by side.

Limits: the tools were designed after reading the failures of the visible hard questions,
so look at the held-out score for an honest measure. `asset_class` comes from our fund
list, not from the documents. A wrong value in the fields table would be repeated with
confidence.

### Several providers (2 Jan)

With 42 funds of 7 providers, four things had to change:

- **Holding periods.** The recommended holding period now ranges from 1 day to 5 years.
  "Total costs at the recommended holding period" of 1 EUR after 30 days and 50 USD after
  5 years say nothing about which fund is cheaper. `look_up_fields` prints such values in
  one block per holding period, sorts only within a block, and tells Claude which fields
  can be compared across all funds (the yearly ones). Plain code does this every time.
- **Names.** "S&P 500" fits funds of three providers. A provider named in the question
  decides; without one, all are returned. "Vanguard S&P 500" (not in the collection) finds
  nothing and is told who has one, instead of silently getting another provider's fund.
  ETFs on the same index count as candidates even if "Swap" is part of their name.
- **Provider as a field.** `issuer` can be shown and filtered ("the cheapest Vanguard fund").
- **Chunks.** Tables are never cut in two, and a long paragraph without line ends
  (Xtrackers) is cut at full stops. The iShares chunks are unchanged.

**The test sets stay with their 24 funds.** `fundrag bench ...` works as if the collection
held nothing but the iShares funds for which the questions were written (`_test_funds` in
`cli.py`). Otherwise "the cheapest fund" would have another right answer with every fund
added, and scores could not be compared over time. On the 262 existing questions, the
recognised funds and the results of `find_funds` are identical before and after.

### First run of the agent (1 Jan)

`fundrag bench hard --agent`, Sonnet 5.5, the same 44 questions:

| | simple | agent |
|---|---|---|
| two_sections | 7/8 | 8/8 |
| all_funds | 3/8 | 8/8 |
| vague_names | 4/7 | 6/7 |
| two_documents | 2/3 | 3/3 |
| prospectus | 3/8 | 8/8 |
| advice | 2/5 | 4/5 |
| no_answer | 5/5 | 5/5 |
| visible (24) | 15 | 24 |
| held out (20) | 11 | 18 |
| **all (44)** | **26** | **42** |

16 questions improved, none got worse (exact McNemar: p = 0.00003). The price: 3.3 times
the input tokens (14,000 per question on average, at most 44,000), partly from the cache;
answers are 21% shorter. On average 2.4 tool calls per question: find_funds 39,
look_up_fields 30, search 25, read_section 13.

Claude Opus 5.6 read the 24 visible answers and agrees with every verdict. Weaknesses the
score does not show:

- Four answers gave money amounts without being sure of the example amount or currency.
  Repaired: `look_up_fields` now always adds both (not measured again).
- At least two answers contain a sentence from Claude's own knowledge, without a source
  (e.g. that costs are already included in the fund's price). True, but against the rules.
- The two failures are held-out questions. They were not read, on purpose.

With 18 of 20 held out, the true rate could still be anywhere from about 70% to 97% (95%
interval), for questions of this kind.

## Review of 26 Dec (Claude Opus 5.6)

Measured with keyword search on the 212 questions of step 5 that have something to find;
share whose right KID section is among the 5 passages. A prototype, built that day.

| Keyword search | single (192) | of these, the 7 funds with a prospectus (56) | comparison (16) |
|---|---|---|---|
| KIDs only | 65% | 70% | 0% |
| KIDs + prospectus (the code before) | 57% | 54% | 0% |
| + fund matched by code, name words removed | 82% | 57% | 50% |
| + KIDs and prospectus searched separately (best 3 + best 2) | 99% | 100% | 50% |
| + "riskier"/"risky" folded to "risk" | 99% | 100% | 100% |

- **The prospectus crowds out the KID.** It adds 661 chunks to each of its 7 funds,
  which have about 17 KID chunks each. In 7 of the 24 misses among those funds another
  passage did contain the value, so the loss is somewhat overstated, but not made up.
- **Read the 99-100% with care.** These questions name every fund in full, the method
  matches full names, and the "risk" rule was written after seeing which ones fail.
  They show the known faults can be repaired, not how real questions would do.
- **Cut-off answers.** 3 of the 40 answers of 5 Dec stopped at the limit of 1,024 tokens
  in mid-sentence, all three of them among the 4 general questions. The scorer does not
  look at that, and counted them as correct. The earlier note that the scoring was
  sound was wrong on this point: general is 1 of 4 complete, not 4 of 4.
- **Newer models.** The 14 failed answers were search misses, which no answering model
  can repair. Sonnet 5.6 and Opus 5.6 also always think first, and thinking counts
  towards the length limit, so with the old 1,024 more answers would be cut off. Raise
  the limit first, then compare the models. The judge's limit of 5 tokens works with
  Haiku 5.5, but would not with a 5.6 model.

### After the repair (26 Dec)

`fundrag bench search`, with the prospectus in the index; share found (hybrid = default):

| | single (192) | comparison (16) | general (4) |
|---|---|---|---|
| keyword, plain -> by fund | 57% -> 98% | 0% -> 100% | 100% -> 100% |
| meaning, plain -> by fund | 44% -> 92% | 0% -> 100% | 100% -> 100% |
| hybrid, plain -> by fund | 57% -> 98% | 0% -> 100% | 100% -> 100% |

Two extra checks with hybrid search, outside the 218 questions:

- **Short names** ("the MSCI World ETF" instead of the full name): single 85% -> 99%,
  comparisons 12% -> 100%.
- **Prospectus questions** (5 wordings about fees and investment policy x 7 funds): 35 of
  35. With only two shelves, KID and prospectus, it was 9 of 35, because the common pages
  crowded out the fund's own; hence the third shelf. Keyword search alone gets 32: it
  misses rewordings, which is the reason to keep hybrid.

Read these numbers with care: the questions come from templates, and the faults were known
when the repair was written.

**Answers** (`fundrag bench answers`, hybrid, Sonnet 5.5, the same 40 questions as on 5 Dec):

| | single (24) | comparison (6) | general (4) | unanswerable (6) | all (40) |
|---|---|---|---|---|---|
| 5 Dec | 16 | 0 | 4 (3 of them cut off) | 6 | 26 |
| 26 Dec | 24 | 6 | 4 | 6 | 40 |

About 3,900 tokens in and 610 out per question (5 Dec: 3,600 and 540). None was cut off;
7 were longer than the old limit of 1,024 tokens. 14 questions improved and none got
worse (exact McNemar test: p = 0.0001). With 40 of 40, the 95% lower bound is about 93%,
and only for questions of this kind.

Claude Opus 5.6 also read all 40 answers. The values and the comparison verdicts are
right, but the automatic score misses three weaknesses:

- **It cannot look further (4 answers).** "Can I take my money out early?" ends with "I
  cannot say whether these funds charge exit fees". All 24 KIDs say they do not, in a
  section that was not among the passages. One fixed search cannot follow such a pointer;
  the agent can.
- **"All funds" questions are incomplete.** "Can I lose all my money?" lists risk classes
  2, 4 and 5 and does not say that 4 of the 24 funds are in classes 1 and 3. The fields
  table has this; passages are the wrong source for it.
- **A wrong explanation next to right numbers.** For Global Clean Energy it says the
  5-year costs "also include costs other than the ongoing costs". They do not: the KID
  applies the yearly rate to an investment that grows. Checking values cannot catch this.
  (Corrected 31 Dec: growth explains only about 460 of the 576 USD. The rest is probably
  the return missed on the money taken out as costs: 10.0% a year before costs against
  9.2% after comes to about 565 USD. Opus 5.6 worked this out in the hard test.)

## The REST API

```bash
uv run fundrag serve --reload     # then open http://127.0.0.1:8000/docs
```

| Method and path | What it returns |
|---|---|
| `GET /health` | `{"status": "ok"}`; used by Docker and Kubernetes health checks later |
| `GET /v1/funds?asset_class=&kid_available=&limit=&offset=` | Page of funds with KID status |
| `GET /v1/funds/{isin}` | One fund and the provenance of its latest KID |
| `GET /v1/funds/{isin}/kid` | The KID's sections, without text |
| `GET /v1/funds/{isin}/kid/sections/{key}` | One section with text and pages |

An ISIN with a wrong check digit gets `422`; a fund or KID that does not exist gets
`404`. The code is in `src/fundrag/api/`; `tests/test_api.py` runs against a small
temporary data folder.

## Running the API in Docker

```bash
docker build -t fund-explorer-api .
docker run --rm -p 8000:8000 -v "${PWD}/data:/data" fund-explorer-api
```

The image holds the code and its exact dependencies but no data. `-v` attaches the
local `data/` folder at `/data` inside the container (where `FUNDRAG_DATA_DIR` points),
and `-p 8000:8000` connects port 8000 on the host to the API in the container. The
container runs as a non-root user and reports its health through `GET /health`.

## Running with Docker Compose (API + Postgres)

```powershell
copy .env.example .env               # once; then put your own password into .env
docker compose up --build -d         # build the image, start Postgres and the API
docker compose exec api fundrag db import    # once: copy manifest.jsonl into Postgres
docker compose exec api fundrag status       # first line: "Manifest: Postgres ..."
```

Then open http://127.0.0.1:8000/docs as before. `docker compose ps` shows both
containers and whether they are healthy; `docker compose logs -f api` shows the API's
output; `docker compose down` stops everything. The database lives in the Docker volume
`pgdata` and survives `down`; `docker compose down -v` deletes it (then run the import
again).

Where the manifest lives depends on one environment variable:

| `FUNDRAG_DATABASE_URL` | Manifest | Typical use |
|---|---|---|
| set | the `manifest` table in that Postgres database | inside Compose (set for you) |
| not set | `data/manifest.jsonl` | quick work on the laptop, the tests |

So after the switch, run corpus commands *inside* the API container, where the
variable is set: `docker compose exec api fundrag download` (or `inbox`, `parse`).
A plain `uv run fundrag download` on the laptop would write to the JSONL file instead;
`fundrag db import` picks such records up later (it skips the ones already imported).
To point laptop commands at the Compose database instead (PowerShell, this window only):

```powershell
$env:FUNDRAG_DATABASE_URL = "postgresql://fundrag:<password>@localhost:5432/fundrag"
uv run fundrag status
$env:FUNDRAG_TEST_DATABASE_URL = $env:FUNDRAG_DATABASE_URL
uv run pytest                        # now also runs tests/test_db.py against Postgres
```

`tests/test_db.py` works in a throw-away schema and never touches the real table.
If port 5432 is taken (a Postgres installed directly on Windows), change the left
number in `"127.0.0.1:5432:5432"` and in the URL.

## Data and licensing

Fund documents are the issuers' copyright. They are downloaded for personal,
non-commercial research and are not committed to this repository (`data/raw/` is
git-ignored); the manifest records where each one came from.
