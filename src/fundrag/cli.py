"""Command line entry point: `fundrag <command>`.

This file only reads what you typed and calls the real code in the other modules.
"""

from __future__ import annotations

from pathlib import Path

import typer

from fundrag import config, db
from fundrag.collect import manifest
from fundrag.collect.sources import Outcome, download_all, ingest_inbox
from fundrag.collect.universe import load_universe
from fundrag.parse import pipeline

app = typer.Typer(help="Fund research assistant: corpus tools.", no_args_is_help=True)

UniverseOpt = typer.Option(config.DEFAULT_UNIVERSE, "--universe", "-u", help="Universe CSV")
VerboseOpt = typer.Option(False, "--verbose", "-v", help="Also list skipped rows")
JsonlOpt = typer.Option(config.MANIFEST_PATH, "--path", help="JSONL manifest to import")
IsinsArg = typer.Argument(None, help="ISINs to look for")
MissingOpt = typer.Option(False, "--missing", help="Every fund in the universe without a KID")
DryRunOpt = typer.Option(False, "--dry-run", help="Check the links found, but store nothing")
MethodOpt = typer.Option("rules", "--method", help="Extractor: rules")
MethodSearchOpt = typer.Option("hybrid", "--method", "-m", help="keyword, meaning or hybrid")
IsinFilterOpt = typer.Option(None, "--isin", help="Only this fund (repeat for several)")
SectionFilterOpt = typer.Option(None, "--section", help="Only this section key")
ModelOpt = typer.Option(None, "--model", help="Claude model (default: FUNDRAG_AGENT_MODEL or claude-sonnet-5-5)")


def _report(outcomes: list[Outcome], verbose: bool = False) -> None:
    for o in outcomes:
        if o.status == "skipped" and not verbose:
            continue
        line = f"{o.status:<10} {o.isin}"
        if o.record:
            line += f"  {o.record.doc_type}  {o.record.doc_date or 'undated'}"
        typer.echo(line)
        if o.detail:
            typer.echo(f"{'':<11}{o.detail}")
    counts: dict[str, int] = {}
    for o in outcomes:
        counts[o.status] = counts.get(o.status, 0) + 1
    typer.echo("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


@app.command()
def download(universe: Path = UniverseOpt, verbose: bool = VerboseOpt) -> None:
    """Download every KID that has a kid_url in the universe CSV."""
    _report(download_all(load_universe(universe)), verbose)


@app.command()
def inbox(universe: Path = UniverseOpt, keep: bool = typer.Option(False, help="Keep files")) -> None:
    """Register PDFs saved by hand into data/inbox/."""
    config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    outcomes = ingest_inbox(load_universe(universe), remove_after=not keep)
    if not outcomes:
        typer.echo(f"Inbox is empty: {config.INBOX_DIR}")
        return
    _report(outcomes)


@app.command()
def status(universe: Path = UniverseOpt) -> None:
    """Show which products in the universe have a usable KID, and what needs attention."""
    products = load_universe(universe)
    typer.echo(f"Manifest: {manifest.location()}\n")
    latest = manifest.latest_by_isin(manifest.load())
    ready = 0
    for p in products:
        r = latest.get(p.isin)
        if r is None:
            typer.echo(f"MISSING  {p.isin}  {p.name}")
            continue
        flag = "OK     " if not r.problems else "CHECK  "
        ready += not r.problems
        typer.echo(f"{flag}  {p.isin}  {r.doc_date or 'undated'}  {p.name}")
        for prob in r.problems:
            typer.echo(f"{'':<23}- {prob}")
    typer.echo(f"\n{ready}/{len(products)} products have a clean PRIIPs KID.")


@app.command()
def parse(force: bool = typer.Option(False, help="Re-parse even if output exists")) -> None:
    """Split every stored KID into its sections (data/processed/kid/)."""
    outcomes = pipeline.parse_all(force=force)
    if not outcomes:
        typer.echo("No KIDs in the manifest yet. Run `fundrag download` first.")
        return
    for o in outcomes:
        flag = {"parsed": "parsed   ", "unchanged": "unchanged", "failed": "FAILED   "}[o.status]
        extra = f"  {o.n_sections} sections" if o.status == "parsed" else ""
        typer.echo(f"{flag}  {o.isin}  {o.doc_id}{extra}")
        for prob in o.problems:
            typer.echo(f"{'':<13}- {prob}")
    clean = sum(not o.problems and o.status != "failed" for o in outcomes)
    typer.echo(f"\n{clean}/{len(outcomes)} KIDs parsed cleanly. Output: {config.PROCESSED_DIR / 'kid'}")


@app.command()
def show(isin: str, section: str = typer.Argument(None, help="Section key, e.g. costs")) -> None:
    """Print the parsed sections of one fund's latest KID (all, or just one)."""
    record = manifest.latest_by_isin(manifest.load()).get(isin.strip().upper())
    if record is None:
        raise typer.BadParameter(f"no KID in the manifest for {isin}")
    try:
        doc = pipeline.load(record.doc_id)
    except FileNotFoundError:
        raise typer.BadParameter(f"{isin} is not parsed yet. Run `fundrag parse` first.") from None
    for s in doc.sections:
        if section and s.key != section:
            continue
        pages = f"p.{s.page_start}" + (f"-{s.page_end}" if s.page_end != s.page_start else "")
        typer.echo(f"\n{'  ' * max(s.level - 1, 0)}[{s.key}] {s.title}  ({pages}, {len(s.text)} chars)")
        if section:
            typer.echo(s.text)
    if section and not doc.section(section):
        keys = ", ".join(s.key for s in doc.sections)
        typer.echo(f"No section '{section}'. Available: {keys}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="0.0.0.0 makes it reachable from outside"),
    port: int = typer.Option(8000, help="Port number"),
    reload: bool = typer.Option(False, help="Restart automatically when you edit the code"),
) -> None:
    """Start the REST API. Then open http://127.0.0.1:8000/docs in your browser."""
    import uvicorn  # imported here so the other commands start fast

    uvicorn.run("fundrag.api.app:app", host=host, port=port, reload=reload)


@app.command()
def find(
    isins: list[str] = IsinsArg,
    missing: bool = MissingOpt,
    dry_run: bool = DryRunOpt,
    model: str = ModelOpt,
    universe: Path = UniverseOpt,
) -> None:
    """Let the collector agent search the web for KIDs (needs ANTHROPIC_API_KEY)."""
    import os

    from fundrag.collect import agent  # imported here: the other commands stay fast

    if not os.environ.get("ANTHROPIC_API_KEY"):
        typer.echo("ANTHROPIC_API_KEY is not set. See 'Step 1b' in the README for how to get one.")
        raise typer.Exit(1)

    products = load_universe(universe)
    if missing:
        have = manifest.latest_by_isin(manifest.load())
        targets = [p for p in products if p.isin not in have]
    else:
        by_isin = {p.isin: p for p in products}
        unknown = [i for i in (isins or []) if i.strip().upper() not in by_isin]
        if unknown:
            typer.echo(f"Not in the universe CSV: {', '.join(unknown)}")
            raise typer.Exit(1)
        targets = [by_isin[i.strip().upper()] for i in (isins or [])]
    if not targets:
        typer.echo("Nothing to do. Name some ISINs, or use --missing.")
        return

    labels = {"think": "think", "search": "search", "fetch": "read", "try": "try",
              "verdict": "", "error": "ERROR"}  # fmt: skip
    found = 0
    total_searches = 0
    for n, product in enumerate(targets, start=1):
        typer.echo(f"\n[{n}/{len(targets)}] {product.isin}  {product.name}")

        def show(step, _labels=labels):
            text = step.detail if len(step.detail) < 300 else step.detail[:300] + " ..."
            typer.echo(f"  {_labels[step.kind]:<7}{text}")

        result = agent.find_kid(
            product, model=model or agent.DEFAULT_MODEL, store=not dry_run, on_step=show
        )
        run_file = agent.save_run(result)
        found += result.found
        total_searches += result.searches
        outcome = "FOUND" if result.found else "not found"
        typer.echo(
            f"  => {outcome}: {result.requests} requests, {result.searches} searches, "
            f"{result.fetches} pages read, {result.input_tokens:,} tokens in / "
            f"{result.output_tokens:,} out. Record: {run_file.name}"
        )
        if result.verdict and result.verdict.status == "duplicate":
            typer.echo("     (the same file is already in the corpus)")

    typer.echo(
        f"\n{found}/{len(targets)} found. {total_searches} web searches "
        f"(${total_searches * 0.01:.2f}) plus tokens; exact costs: Usage page of the Console."
    )
    if found and not dry_run:
        typer.echo("Next: `fundrag parse` to split the new KIDs into sections.")


@app.command()
def extract(method: str = MethodOpt) -> None:
    """Pull the structured fields (step 3) out of every parsed KID."""
    from fundrag.extract import table
    from fundrag.extract.schema import COLUMNS, consistency_problems

    if method not in table.EXTRACTORS:
        raise typer.BadParameter(f"unknown method {method!r}; choose from {list(table.EXTRACTORS)}")
    fields = table.extract_all(method)
    if not fields:
        typer.echo("No parsed KIDs. Run `fundrag parse` first.")
        return
    path = table.save(fields, method)
    typer.echo(f"{len(fields)} KIDs -> {path}")

    empty = {c: [i for i, f in fields.items() if getattr(f, c) is None] for c in COLUMNS}
    empty = {c: isins for c, isins in empty.items() if isins}
    if empty:
        typer.echo("\nNot found (empty cells):")
        for column, isins in empty.items():
            typer.echo(f"  {column:<28} {len(isins):>2}  {', '.join(isins[:4])}")
    flagged = {i: consistency_problems(f) for i, f in fields.items()}
    flagged = {i: p for i, p in flagged.items() if p}
    typer.echo(f"\nConsistency rules broken: {len(flagged)} of {len(fields)} KIDs")
    for isin, problems in flagged.items():
        for problem in problems:
            typer.echo(f"  {isin}  {problem}")


@app.command()
def evaluate(method: str = MethodOpt) -> None:
    """Score an extractor against the hand-made answer key (data/gold/)."""
    from fundrag.extract import table
    from fundrag.extract.evaluate import score
    from fundrag.extract.gold import load_gold

    gold = load_gold()
    if not gold:
        typer.echo("The answer key data/gold/kid_fields_gold.csv has no filled-in rows yet.")
        raise typer.Exit(1)
    result = score(table.extract_all(method), gold)
    typer.echo(f"Method: {method}. Answer key: {result.n_funds} KIDs, "
               f"{len(result.correct)} fields each.\n")
    imperfect = {f: n for f, n in result.correct.items() if n < result.n_funds}
    for f, n in imperfect.items():
        typer.echo(f"  {f:<28} {n}/{result.n_funds}")
    if not imperfect:
        typer.echo("  every field correct for every KID")
    typer.echo(f"\nOverall: {result.accuracy:.1%} of values correct.")
    if result.mistakes:
        typer.echo("\nMistakes (ISIN, field, answer key, extracted):")
        for isin, f, expected, got in result.mistakes:
            typer.echo(f"  {isin}  {f}: {expected!r} vs {got!r}")


@app.command()
def funds() -> None:
    """Rebuild the fund hierarchy (umbrella > fund > share class) from the parsed KIDs."""
    from fundrag import funds as fund_table

    rows = fund_table.build_from_kids()
    if not rows:
        typer.echo("No parsed KIDs. Run `fundrag parse` first.")
        raise typer.Exit(1)
    path = fund_table.save(rows)
    tree = fund_table.Funds(rows).umbrellas()
    n_funds = sum(len(f) for f in tree.values())
    typer.echo(f"{len(rows)} share classes, {n_funds} funds, {len(tree)} umbrellas -> {path}\n")
    for umbrella, by_fund in sorted(tree.items()):
        typer.echo(umbrella)
        for fund, classes in sorted(by_fund.items()):
            typer.echo(f"  {fund}")
            for c in classes:
                typer.echo(f"    {c.isin}  {c.share_class}")
    missing = [r.isin for r in rows if not r.umbrella]
    if missing:
        typer.echo(f"\nUmbrella not found in the KID of: {', '.join(missing)}")


@app.command()
def chunk() -> None:
    """Cut every parsed KID and prospectus into chunks for search (data/processed/chunks/)."""
    from collections import Counter

    from fundrag.index.chunk import chunk_all

    path, chunks = chunk_all()
    if not chunks:
        typer.echo("No parsed KIDs. Run `fundrag parse` first.")
        return
    typer.echo(f"{len(chunks)} chunks -> {path}")
    by_type = Counter((c.doc_type, c.doc_id) for c in chunks)
    for doc_type in sorted({t for t, _ in by_type}):
        docs = [d for t, d in by_type if t == doc_type]
        n = sum(by_type[(doc_type, d)] for d in docs)
        scopes = Counter(c.scope for c in chunks if c.doc_type == doc_type)
        typer.echo(f"  {doc_type}: {n} chunks from {len(docs)} documents "
                   f"({', '.join(f'{k} {v}' for k, v in scopes.items())})")  # fmt: skip
    lengths = sorted(len(c.text) for c in chunks)
    typer.echo(f"Text length: shortest {lengths[0]}, median {lengths[len(lengths) // 2]}, "
               f"longest {lengths[-1]} characters")  # fmt: skip


ProspectusPdfArg = typer.Argument(..., help="The prospectus PDF, e.g. data/inbox/....pdf")


@app.command("add-prospectus")
def add_prospectus(
    pdf: Path = ProspectusPdfArg,
    umbrella: str = typer.Option(..., "--umbrella", help='As in funds.csv: "iShares III plc"'),
    issuer: str = typer.Option("iShares", "--issuer"),
    source: str = typer.Option("added by hand", "--source", help="Where it came from (URL)"),
) -> None:
    """Add an umbrella prospectus by hand: copy, register, parse (about a minute)."""
    from fundrag import documents
    from fundrag import funds as fund_table
    from fundrag.parse.kid import extract_pages
    from fundrag.parse.prospectus import document_date, parse_pages

    if not pdf.exists():
        typer.echo(f"No such file: {pdf}")
        raise typer.Exit(1)
    if not fund_table.funds_path().exists():
        typer.echo("No fund table yet. Run `fundrag funds` first.")
        raise typer.Exit(1)
    table = fund_table.Funds.load()
    ours = sorted({r.fund for r in table.rows if r.umbrella == umbrella})
    if not ours:
        known = sorted({r.umbrella for r in table.rows})
        typer.echo(f"None of your funds is in {umbrella!r}. Umbrellas in funds.csv: "
                   + ", ".join(known))  # fmt: skip
        raise typer.Exit(1)

    typer.echo(f"Reading {pdf.name} (a long PDF takes about a minute)...")
    pages = extract_pages(pdf)
    record, new = documents.add(
        pdf, doc_type="prospectus", issuer=issuer, scope_level="umbrella", scope_name=umbrella,
        doc_date=document_date(pages), source=source,
    )  # fmt: skip
    typer.echo(("Registered" if new else "Already registered") + f" as {record.doc_id} -> "
               f"data/{record.path}")  # fmt: skip
    doc = parse_pages(pages, doc_id=record.doc_id, issuer=issuer, umbrella=umbrella,
                      source=source, raw_path=record.path, pdf=pdf)  # fmt: skip
    path = documents.save_parsed(doc)
    described = set(doc.funds_described())
    typer.echo(f"{doc.n_pages} pages, dated {doc.doc_date}, {len(doc.sections)} sections, "
               f"{len(described)} fund descriptions -> {path.with_suffix('')}.json/.md")  # fmt: skip
    typer.echo(f"Your funds in {umbrella}:")
    for fund in ours:
        fees = [f"{f.share_classes} {f.ter}" for f in doc.fees if f.fund == fund]
        typer.echo(f"  {'found  ' if fund in described else 'MISSING'} {fund}")
        typer.echo(f"          fees: {'; '.join(fees) or 'NOT FOUND'}")
    for problem in doc.problems:
        typer.echo(f"  Problem: {problem}")
    typer.echo("Next: `fundrag chunk`, then `fundrag embed`.")


@app.command()
def embed() -> None:
    """Build the meaning-search index: one vector per chunk, from a local model."""
    import time

    from fundrag.index.chunk import chunks_path, load_chunks
    from fundrag.index.embed import LocalEmbedder
    from fundrag.index.semantic import SemanticIndex

    if not chunks_path().exists():
        typer.echo("No chunks yet. Run `fundrag chunk` first.")
        raise typer.Exit(1)
    chunks = load_chunks()
    typer.echo(f"Loading {config.EMBED_MODEL} (downloaded into {config.MODELS_DIR} "
               "on first use)...")  # fmt: skip
    embedder = LocalEmbedder()
    start = time.perf_counter()
    index = SemanticIndex.build(chunks, embedder)
    seconds = time.perf_counter() - start
    path = index.save()
    typer.echo(f"{len(chunks)} chunks -> vectors of {index.vectors.shape[1]} numbers "
               f"in {seconds:.1f} s -> {path}")  # fmt: skip
    tokens = embedder.token_counts([c.search_text for c in chunks])
    limit = max(tokens)
    cut = [c.chunk_id for c, t in zip(chunks, tokens, strict=True) if t >= limit]
    typer.echo(f"Tokens per chunk: median {sorted(tokens)[len(tokens) // 2]}, longest {limit}.")
    if limit >= 512:
        typer.echo(f"{len(cut)} chunks reach {limit} tokens, the most this model reads; "
                   "their ends are seen only by keyword search.")  # fmt: skip


@app.command()
def search(
    query: str = typer.Argument(..., help='The question, in quotes: "ongoing costs MSCI World"'),
    k: int = typer.Option(5, "--k", help="How many chunks to show"),
    method: str = MethodSearchOpt,
    isin: list[str] = IsinFilterOpt,
    section: list[str] = SectionFilterOpt,
    explain: bool = typer.Option(False, "--explain", help="Keyword: each word's share"),
) -> None:
    """Search the chunks: keyword (BM25), meaning (embeddings) or hybrid (both, merged)."""
    from fundrag.index.base import Filters
    from fundrag.index.chunk import chunks_path
    from fundrag.index.hybrid import open_retriever
    from fundrag.index.keyword import KeywordIndex, tokenize
    from fundrag.index.semantic import StaleIndexError

    if not chunks_path().exists():
        typer.echo("No chunks yet. Run `fundrag chunk` first.")
        raise typer.Exit(1)
    try:
        retriever = open_retriever(method)
    except (StaleIndexError, ValueError) as err:
        typer.echo(str(err))
        raise typer.Exit(1) from err
    filters = Filters(isins=isin or None, section_keys=section or None)
    hits = retriever.search(query, k=k, filters=filters)
    if method != "meaning":
        typer.echo(f"Search words: {' '.join(tokenize(query))}")
    typer.echo(f"Method: {method}\n")
    if not hits:
        typer.echo("Nothing found.")
        return
    keyword_index = KeywordIndex.from_file() if explain and method != "meaning" else None
    for h in hits:
        c = h.chunk
        snippet = " ".join(c.text.split())[:160]
        where = ""
        if h.ranks:
            where = "  [" + ", ".join(f"{m} #{r}" for m, r in h.ranks.items()) + "]"
        who = c.isins[0] if c.scope == "share_class" else f"{c.doc_type}: {c.fund_name}"
        typer.echo(f"{h.rank}. score {h.score:.4g}{where}  {who}  {c.section_title}  "
                   f"({c.citation})")  # fmt: skip
        typer.echo(f"   {c.fund_name}")
        typer.echo(f"   {snippet}...")
        if keyword_index:
            parts = keyword_index.explain(query, c.chunk_id)
            typer.echo("   " + ", ".join(f"{w} {s:.2f}" for w, s in parts.items() if s))
        typer.echo("")


def _test_funds() -> set[str]:
    """The 24 iShares funds for which the test questions were written. The `bench` commands
    see nothing but them, however large the collection has become. Otherwise "the cheapest
    fund" would have another right answer with every fund we add, and a score could not be
    compared with last month's."""
    from fundrag.collect.universe import load_universe

    return {p.isin for p in load_universe(config.DEFAULT_UNIVERSE)}


def _matcher(only: set[str] | None = None):
    """Recognises fund names in a question; needs data/universe/funds.csv."""
    from fundrag import funds as fund_table
    from fundrag.index.fundmatch import FundMatcher

    if not fund_table.funds_path().exists():
        typer.echo("No fund table yet. Run `fundrag funds` first.")
        raise typer.Exit(1)
    funds = fund_table.Funds.load()
    return FundMatcher(funds if only is None else funds.only(only))


def _toolboxes(method: str, only: set[str] | None = None):
    """Returns a function that makes a new, empty toolbox for the answering agent.
    `only`: as if the collection held nothing but these share classes."""
    from fundrag import funds as fund_table
    from fundrag.bench.questions import load_fields
    from fundrag.collect.universe import load_all
    from fundrag.index.chunk import chunks_path, load_chunks
    from fundrag.index.hybrid import open_retriever
    from fundrag.index.semantic import StaleIndexError
    from fundrag.rag.tools import Toolbox

    if not chunks_path().exists():
        typer.echo("No chunks yet. Run `fundrag chunk` first.")
        raise typer.Exit(1)
    if not (config.PROCESSED_DIR / "fields" / "rules.csv").exists():
        typer.echo("No fields table yet. Run `fundrag extract` first.")
        raise typer.Exit(1)
    try:
        retriever = open_retriever(method, only)
    except (StaleIndexError, ValueError) as err:
        typer.echo(str(err))
        raise typer.Exit(1) from err
    matcher, corpus, fields = _matcher(only), load_chunks(), load_fields()
    funds = fund_table.Funds.load()
    if only is not None:
        funds = funds.only(only)
        corpus = [c for c in corpus if only & set(c.isins)]
    kinds = {p.isin: p.asset_class for p in load_all()}
    return lambda: Toolbox(funds, fields, corpus, retriever, matcher, kinds)


@app.command()
def agent(
    question: str = typer.Argument(..., help="The question, in quotes"),
    method: str = MethodSearchOpt,
    model: str = typer.Option(None, "--model", help="Claude model (default: Sonnet)"),
    full: bool = typer.Option(False, "--full", help="Print the tool results in full"),
) -> None:
    """Answer a question with the agent: Claude chooses its tools, and you can watch."""
    from fundrag.rag.agent import DEFAULT_MODEL, ask_agent
    from fundrag.rag.answer import save_answer

    signs = {"think": "Claude:", "tool": "-> uses", "result": "<- gets", "error": "<- ERROR"}

    def show(step) -> None:
        text = step.text
        if step.kind in ("result", "error") and not full:
            first = text.strip().splitlines()[0]
            text = f"{first[:150]}  ({len(text):,} characters)"
        typer.echo(f"{signs[step.kind]} {text}")

    toolbox = _toolboxes(method)()
    answer = ask_agent(question, toolbox, model=model or DEFAULT_MODEL, on_step=show)
    typer.echo(f"\n{answer.text}\n")
    if answer.cut_off:
        typer.echo("Warning: the answer hit the length limit and is not complete.\n")
    typer.echo("Sources cited:")
    for p in answer.passages:
        if p.n not in answer.cited:
            continue
        if p.chunks[0].doc_type == "kid_fields":  # a look-up: show its rows, with KID and page
            typer.echo(f"  [{p.n}] Values from the KIDs:")
            rows = p.text.splitlines()
            for row in rows[:8]:
                typer.echo(f"        {row}")
            if len(rows) > 8:
                typer.echo(f"        ... and {len(rows) - 8} more rows")
        else:
            typer.echo(f"  [{p.n}] {p.section_title}: {p.source}")
    if answer.unknown_citations:
        typer.echo(f"Warning: cites sources that do not exist: {answer.unknown_citations}")
    path = save_answer(answer)
    typer.echo(f"\n{answer.rounds} rounds, {answer.model}, "
               f"{answer.input_tokens} + {answer.output_tokens} tokens -> {path}")  # fmt: skip


@app.command()
def ask(
    question: str = typer.Argument(..., help='The question, in quotes'),
    method: str = MethodSearchOpt,
    k: int = typer.Option(5, "--k", help="Passages per fund that has only a KID"),
    isin: list[str] = IsinFilterOpt,
    model: str = typer.Option(None, "--model", help="Claude model (default: Sonnet)"),
    show_passages: bool = typer.Option(False, "--show-passages", help="Print the passages"),
) -> None:
    """Answer a question from the fund documents (naive RAG): search, then Claude answers."""
    from fundrag.index.base import Filters
    from fundrag.index.chunk import chunks_path, load_chunks
    from fundrag.index.hybrid import open_retriever
    from fundrag.index.semantic import StaleIndexError
    from fundrag.rag.answer import DEFAULT_MODEL, save_answer
    from fundrag.rag.answer import ask as rag_ask

    if not chunks_path().exists():
        typer.echo("No chunks yet. Run `fundrag chunk` first.")
        raise typer.Exit(1)
    try:
        retriever = open_retriever(method)
    except (StaleIndexError, ValueError) as err:
        typer.echo(str(err))
        raise typer.Exit(1) from err
    answer = rag_ask(question, retriever, method=method, k=k, corpus=load_chunks(),
                     matcher=_matcher(),
                     filters=Filters(isins=isin or None), model=model or DEFAULT_MODEL)  # fmt: skip
    for m in answer.mentions:
        typer.echo(f'Fund recognised: "{m.text}" -> ' + " or ".join(m.names))
    if answer.mentions:
        typer.echo(f"Searched for: {answer.query}")
    typer.echo(f"\n{answer.text}\n")
    if answer.cut_off:
        typer.echo("Warning: the answer hit the length limit and is not complete.\n")
    typer.echo("Sources:")
    n_funds = len({i for c in load_chunks() for i in c.isins})
    for p in answer.passages:
        mark = "" if p.n in answer.cited else "   (not cited)"
        typer.echo(f"  [{p.n}] {p.section_title}: {p.source}{mark}")
        if len(p.isins) == n_funds and n_funds > 1:
            typer.echo(f"      funds: all {n_funds}")
        elif len(p.isins) > 6:
            typer.echo(f"      funds: {', '.join(p.isins[:6])} and {len(p.isins) - 6} more")
        elif len(p.isins) > 1:
            typer.echo(f"      funds: {', '.join(p.isins)}")
        if show_passages:
            typer.echo("      " + " ".join(p.text.split())[:400] + "...")
    if answer.unknown_citations:
        typer.echo(f"Warning: the answer cites passages that do not exist: "
                   f"{answer.unknown_citations}")  # fmt: skip
    path = save_answer(answer)
    typer.echo(f"\n{answer.method} search, {answer.model or 'no Claude call'}, "
               f"{answer.input_tokens} + {answer.output_tokens} tokens -> {path}")  # fmt: skip


# ---------------------------------------------------------------------------
# `fundrag db ...`: commands for the Postgres manifest
# ---------------------------------------------------------------------------

db_app = typer.Typer(help="Postgres commands (need FUNDRAG_DATABASE_URL).", no_args_is_help=True)
app.add_typer(db_app, name="db")


def _require_database() -> None:
    if not config.DATABASE_URL:
        typer.echo(
            "FUNDRAG_DATABASE_URL is not set, so there is no database to talk to.\n"
            "Inside Docker Compose it is set for you; on the laptop see the README."
        )
        raise typer.Exit(1)


@db_app.command("init")
def db_init() -> None:
    """Create the manifest table if it does not exist yet (safe to repeat)."""
    _require_database()
    db.ensure_schema()
    typer.echo(f"Table 'manifest' is ready in {db.describe()}.")


@db_app.command("import")
def db_import(path: Path = JsonlOpt) -> None:
    """Copy the records of a JSONL manifest into Postgres. Already imported ones are skipped,
    so running it twice does no harm."""
    _require_database()
    if not path.exists():
        typer.echo(f"No such file: {path}")
        raise typer.Exit(1)
    records = manifest.load(path)  # an explicit path always means the JSONL file
    db.ensure_schema()
    added = db.insert_many(r.model_dump() for r in records)
    typer.echo(f"{len(records)} records in {path.name}: {added} imported, "
               f"{len(records) - added} were already in the database.")



# ---------------------------------------------------------------------------
# `fundrag bench ...`: step 5, measuring search and answers on test questions

bench_app = typer.Typer(help="Step 5: test questions with known answers.", no_args_is_help=True)
app.add_typer(bench_app, name="bench")
MethodsOpt = typer.Option(None, "--method", "-m", help="keyword, meaning, hybrid (repeatable)")


def _bench_inputs():
    from fundrag.bench import questions as bq
    from fundrag.index.chunk import chunks_path, load_chunks

    if not chunks_path().exists():
        typer.echo("No chunks yet. Run `fundrag chunk` first.")
        raise typer.Exit(1)
    if not bq.questions_path().exists():
        typer.echo("No test questions yet. Run `fundrag bench questions` first.")
        raise typer.Exit(1)
    only = _test_funds()
    return bq.load(), [c for c in load_chunks() if only & set(c.isins)], only


def _runs_dir() -> Path:
    path = config.DATA_DIR / "eval" / "runs"
    path.mkdir(parents=True, exist_ok=True)
    return path


@bench_app.command("questions")
def bench_questions() -> None:
    """Generate the test questions from the extracted fields (data/eval/questions.jsonl)."""
    from collections import Counter

    from fundrag.bench import questions as bq
    from fundrag.index.chunk import load_chunks

    names: dict[str, str] = {}
    for c in load_chunks():
        if c.scope == "share_class":
            names.setdefault(c.isins[0], c.fund_name)
    only = _test_funds()
    fields = {isin: values for isin, values in bq.load_fields().items() if isin in only}
    questions = bq.generate(fields, names)
    path = bq.save(questions)
    kinds = Counter(q.kind for q in questions)
    typer.echo(f"{len(questions)} questions -> {path}")
    typer.echo("  " + ", ".join(f"{k}: {n}" for k, n in kinds.items()))


@bench_app.command("search")
def bench_search(method: list[str] = MethodsOpt) -> None:
    """Score the search methods: is the right passage among those Claude would get? Free."""
    import csv
    from datetime import UTC, datetime
    from functools import partial

    from fundrag.bench.scoring import score_search, summarise_search
    from fundrag.index.hybrid import open_retriever
    from fundrag.index.semantic import StaleIndexError
    from fundrag.rag.retrieve import retrieve, retrieve_plain

    questions, corpus, only = _bench_inputs()
    matcher = _matcher(only)
    methods = method or ["keyword", "meaning", "hybrid"]
    try:
        retrievers = {m: open_retriever(m, only) for m in methods}
    except (StaleIndexError, ValueError) as err:
        typer.echo(str(err))
        raise typer.Exit(1) from err
    kinds = ["single", "comparison", "general", "all"]
    typer.echo("Share of questions whose answer is among Claude's passages (MRR in brackets)")
    ways = {"plain": ("everything at once, best 5 (the first version)", retrieve_plain),
            "by fund": ("recognise the fund, search its KID and prospectus apart (used by `ask`)",
                        partial(retrieve, matcher=matcher))}  # fmt: skip
    results = []
    for way, (meaning, select) in ways.items():
        scored = score_search(questions, retrievers, corpus, select)
        results += [(way, r) for r in scored]
        summary = summarise_search(scored)
        typer.echo(f"\n{way}: {meaning}")
        typer.echo(f"{'':10}" + "".join(f"{k:>20}" for k in kinds))
        for m in methods:
            cells = []
            for k in kinds:
                n, hit, mrr = summary.get((m, k), (0, 0.0, 0.0))
                cells.append(f"{hit:>8.0%} ({mrr:.2f}) n={n:<3}" if n else f"{'-':>20}")
            typer.echo(f"{m:10}" + "".join(f"{c:>20}" for c in cells))
    path = _runs_dir() / f"{datetime.now(UTC):%Y%m%d_%H%M%S}_search.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["question_id", "kind", "way", "method", "rank"])
        for way, r in results:
            writer.writerow([r.question_id, r.kind, way, r.method, r.rank or ""])
    typer.echo(f"\nPer question -> {path}")


@bench_app.command("answers")
def bench_answers(
    n: int = typer.Option(40, "--n", help="How many questions (a fixed, balanced sample)"),
    method: str = MethodSearchOpt,
    model: str = typer.Option(None, "--model", help="Claude model for the answers"),
) -> None:
    """Score the answers on a sample of questions. Costs one Claude call per question."""
    import json
    from collections import defaultdict
    from datetime import UTC, datetime

    from fundrag.bench.scoring import sample, score_answers
    from fundrag.index.hybrid import open_retriever
    from fundrag.index.semantic import StaleIndexError

    questions, corpus, only = _bench_inputs()
    matcher = _matcher(only)
    chosen = sample(questions, n)
    try:
        retriever = open_retriever(method, only)
    except (StaleIndexError, ValueError) as err:
        typer.echo(str(err))
        raise typer.Exit(1) from err
    typer.echo(f"{len(chosen)} questions, {method} search; one Claude call each...\n")
    # Each result is written as soon as it arrives, so an interrupted run keeps what it paid for.
    path = _runs_dir() / f"{datetime.now(UTC):%Y%m%d_%H%M%S}_answers_{method}.jsonl"
    fh = path.open("w", encoding="utf-8")

    def show(r):
        fh.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
        fh.flush()
        note = "  (cut off)" if r.cut_off else ""
        typer.echo(f"  {'ok  ' if r.correct else 'FAIL'} {r.kind:12} {r.question[:80]}{note}")

    try:
        results = score_answers(chosen, retriever, corpus, method, model=model,
                                matcher=matcher, on_result=show)  # fmt: skip
    finally:
        fh.close()
    by_kind = defaultdict(list)
    for r in results:
        by_kind[r.kind].append(r.correct)
        by_kind["all"].append(r.correct)
    typer.echo("\nCorrect answers:")
    for kind, oks in by_kind.items():
        typer.echo(f"  {kind:12} {sum(oks)}/{len(oks)}  ({sum(oks) / len(oks):.0%})")
    tokens_in = sum(r.input_tokens for r in results)
    tokens_out = sum(r.output_tokens for r in results)
    typer.echo(f"Tokens: {tokens_in} in, {tokens_out} out (answers only; judge calls are tiny)")
    typer.echo(f"Per question, with the full answers -> {path}")


HardModelOpt = typer.Option(None, "--model", help="Claude model (repeat to compare several)")


@bench_app.command("hard")
def bench_hard(
    model: list[str] = HardModelOpt,
    method: str = MethodSearchOpt,
    search_only: bool = typer.Option(False, "--search-only", help="Free: no Claude calls"),
    n: int = typer.Option(0, "--n", help="Only the first n questions (0 = all)"),
    parallel: int = typer.Option(4, "--parallel", help="Questions answered at the same time"),
    agent: bool = typer.Option(False, "--agent", help="Answer with the agent"),
) -> None:
    """The hard questions (data/eval/hard_questions.toml), for one or several models."""
    from datetime import UTC, datetime

    import anthropic

    from fundrag.bench import hard
    from fundrag.index.chunk import chunks_path, load_chunks
    from fundrag.index.hybrid import open_retriever
    from fundrag.index.semantic import StaleIndexError
    from fundrag.rag.agent import ask_agent
    from fundrag.rag.answer import DEFAULT_MODEL
    from fundrag.rag.retrieve import retrieve

    if not chunks_path().exists():
        typer.echo("No chunks yet. Run `fundrag chunk` first.")
        raise typer.Exit(1)
    questions = hard.load()
    questions = questions[:n] if n else questions
    only = _test_funds()
    corpus, matcher = [c for c in load_chunks() if only & set(c.isins)], _matcher(only)
    try:
        retriever = open_retriever(method, only)
    except (StaleIndexError, ValueError) as err:
        typer.echo(str(err))
        raise typer.Exit(1) from err

    if search_only:
        typer.echo("Share of the source passages that the search hands to Claude:\n")
        by_kind: dict[str, list[float]] = {}
        for q in questions:
            found = retrieve(q.text, retriever, corpus, matcher=matcher)
            share = hard.source_coverage(q, found.passages)
            if share is None:
                continue
            by_kind.setdefault(q.kind, []).append(share)
            if share < 1 and not q.held_out:
                typer.echo(f"  {share:4.0%}  {q.kind:13} {q.text[:75]}")
        typer.echo("")
        for kind, shares in by_kind.items():
            typer.echo(f"  {kind:13} {sum(shares) / len(shares):4.0%}  ({len(shares)} questions)")
        return

    retriever.search("warm up", k=1)  # load the search model once, before working in parallel
    models = model or [DEFAULT_MODEL]
    done: dict[str, list[hard.HardResult]] = {}
    stamp = f"{datetime.now(UTC):%Y%m%d_%H%M%S}"
    new_toolbox = _toolboxes(method, only) if agent else None
    client = anthropic.Anthropic() if agent else None
    for model_name in models:
        name, answer = model_name, None
        if agent:
            name = f"agent {model_name}"
            if before := _latest_hard_run(model_name, questions):
                done[model_name] = before  # shown next to the agent, without asking again

            def answer(question, model_name=model_name):
                return ask_agent(question, new_toolbox(), client=client, model=model_name)

        path = _runs_dir() / f"{stamp}_hard_{name.replace(' ', '_')}.jsonl"
        typer.echo(f"\n{name}: {len(questions)} questions, judged by {hard.JUDGE_MODEL}")
        with path.open("w", encoding="utf-8") as fh:

            def show(r, fh=fh):
                fh.write(r.model_dump_json() + "\n")  # saved at once: a stop loses nothing paid
                fh.flush()
                if r.held_out:
                    return  # only counted, see bench/hard.py
                mark = "ok  " if r.correct else "FAIL"
                typer.echo(f"  {mark} {r.kind:13} {r.question[:75]}")
                for reason in r.why_wrong():
                    typer.echo(f"         {reason[:110]}")

            try:
                done[name] = hard.run(questions, retriever, corpus, matcher=matcher,
                                      model=model_name, answer=answer, parallel=parallel,
                                      on_result=show)  # fmt: skip
            except anthropic.APIError as err:
                typer.echo(f"  Stopped: {type(err).__name__}: {str(err)[:300]}")
                continue
        typer.echo(f"  -> {path}")
    if not done:
        raise typer.Exit(1)
    _print_hard(done)


def _latest_hard_run(model: str, questions: list) -> list | None:
    """The newest run of the simple version with this model over the same questions."""
    from fundrag.bench import hard

    wanted = {q.id for q in questions}
    for path in sorted(_runs_dir().glob(f"*_hard_{model}.jsonl"), reverse=True):
        results = [r for r in hard.load_run(path) if r.question_id in wanted]
        if {r.question_id for r in results} == wanted:
            typer.echo(f"Compared with the simple version: {path.name}")
            return results
    return None


def _print_hard(done: dict) -> None:
    """One column per model: correct answers per group, and the share of facts stated."""
    from itertools import combinations

    from fundrag.bench import hard

    summary = {name: hard.totals(results) for name, results in done.items()}
    typer.echo("\nCorrect answers (in brackets: share of the expected facts stated)")
    typer.echo(f"{'':14}" + "".join(f"{name:>26}" for name in done))
    for group in [*hard.KINDS, "seen", "held out", "all"]:
        cells = []
        for name in done:
            if group in summary[name]:
                right, n, facts = summary[name][group]
                cells.append(f"{f'{right}/{n} ({facts:.0%})':>26}")
            else:
                cells.append(f"{'-':>26}")
        typer.echo(f"{group:14}" + "".join(cells))
    for name, results in done.items():
        look = [r.question_id for r in results if r.look_at]
        typer.echo(f"{name}: {sum(r.input_tokens for r in results)} tokens in, "
                   f"{sum(r.output_tokens for r in results)} out"
                   + (f"; judge unsure, look at: {', '.join(look)}" if look else ""))  # fmt: skip
    for a, b in combinations(done, 2):
        only_a, only_b, p = hard.mcnemar(done[a], done[b])
        typer.echo(f"{a} vs {b}: only the first right {only_a}, only the second {only_b}, "
                   f"p = {p:.2f} (exact McNemar)")  # fmt: skip


if __name__ == "__main__":
    app()
