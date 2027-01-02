"""What we know about each fund provider ("issuer"): the only provider-specific file of
the collector. Everything else (agent.py, verify.py) works the same for all of them, so
a new provider means a new entry here and nothing more.

An entry has three parts:

    domains    the provider's own websites. A document is accepted only from there.
    addresses  address patterns that contain the ISIN. Plain code can try these at once,
               free and in a second. Only if they fail does the agent start searching.
    hints      what the agent should know about this website, in plain words.

The patterns come from the addresses the agent found on its first run (2 Jan 2027): what
the agent discovers once, plain code repeats for free. Websites change: a pattern that
stops working costs nothing, because the agent takes over. Keep funds of the
evaluation set out of the examples, or the hint would give away the answer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Issuer:
    domains: tuple[str, ...]
    hints: str = ""
    addresses: tuple[str, ...] = ()  # {isin} or {isin_lower} is filled in


ISSUERS: dict[str, Issuer] = {
    "ishares": Issuer(
        domains=("ishares.com", "blackrock.com"),
        hints="""\
- KIDs are PDF files whose address contains /literature/kiid/ and whose file name has \
the form eu-priips-<fund name>-<share class>-<isin in lower case>-<language>.pdf, for \
example eu-priips-ishares-ultrashort-bond-ucits-etf-eur-acc-ie000rhyor04-en.pdf. Some \
funds with a single share class have no share-class part.
- If you find the right file in another language (ending in -de.pdf, -lv.pdf, ...), the \
English version has the same name ending in -en.pdf.
- Fund pages such as blackrock.com/lu/individual/en/products/<number>/... list a \
"PRIIP KID" document.
- A good search is the ISIN together with "eu-priips".""",
    ),
    "vanguard": Issuer(
        domains=("vanguard.com", "vanguard.co.uk", "nl.vanguard", "de.vanguard", "ie.vanguard"),
        addresses=("https://fund-docs.vanguard.com/{isin_lower}_priipskid_en.pdf",),
        hints="""\
- KIDs are at fund-docs.vanguard.com/<isin in lower case>_priipskid_<language>.pdf.
- vanguard.co.uk serves UK investors and may show UK documents instead.""",
    ),
    "xtrackers": Issuer(
        domains=("dws.com", "xtrackers.com"),
        addresses=("https://etf.dws.com/Download/PRIIPS%20KID/{isin}/LU/EN",),
        hints="""\
- Xtrackers belongs to DWS; the website is etf.dws.com. Each fund has a page such as \
etf.dws.com/en-lu/<ISIN>/ with its documents.
- KID file names have the form DWS-PRIIPSKID-<ISIN>-<country>-<language>-<date>.pdf, \
below /AssetDownload/Index/<long code>/ or /download/asset/<long code>. The long code \
cannot be guessed: search for the ISIN together with "PRIIPSKID".
- A file named DWS-PASTPERF-... is the past performance sheet, not the KID.""",
    ),
    "amundi": Issuer(
        domains=("amundietf.com", "amundietf.lu", "amundietf.de", "amundietf.fr", "amundietf.it",
                 "amundietf.nl", "amundietf.co.uk", "amundi.com", "amundi.lu"),
        # Seen with a date at the end (/20260702). Without it is a guess.
        addresses=("https://www.amundietf.lu/pdfDocuments/kid-priips/{isin}/ENG/LUX",),
        hints="""\
- ETF documents are on amundietf.<country>, below /pdfDocuments/. KID file names start \
with KIDPRIIPs_ and contain the country and the language, e.g. ..._DEU_ENG_<date>.pdf is \
the English KID for Germany, and ..._FRA_FRA_... is a French one.
- Addresses of the form amundietf.lu/pdfDocuments/kid-priips/<ISIN>/ENG/LUX/<date as \
YYYYMMDD> also work. Others contain no ISIN: check the candidate with try_kid_url.
- Many funds were renamed or merged (Lyxor became Amundi), so search by ISIN.""",
    ),
    "state street": Issuer(
        domains=("ssga.com", "statestreet.com"),
        # Seen with "&ticker=..." at the end. Without it is a guess.
        addresses=(
            "https://www.ssga.com/library-content/kids"
            + "?isin={isin}&documentType=kid&country=fr&language=en",
        ),
        hints="""\
- State Street's ETFs are called SPDR; the website is ssga.com. Fund pages look like \
ssga.com/ie/en_gb/intermediary/etfs/<fund name>-<ticker>-gy and link to the documents.
- The KID link on a fund page has the form ssga.com/library-content/kids?isin=<ISIN>\
&documentType=kid&country=fr&language=en&ticker=<ticker in lower case>-gy. The same with \
/kiids and country=uk is the UK document, not the KID.
- Other PDF files are below /library-content/products/. Files with "factsheet" in the name \
are not KIDs, and files with "sup" are supplements to the prospectus.
- Since February 2026 the fund names begin with "State Street SPDR".""",
    ),
    "ubs": Issuer(
        domains=("ubs.com",),
        addresses=("https://www.ubs.com/2/e/priip/PRIIPSEU_{isin}_en_LU.pdf",),
        hints="""\
- KIDs are at ubs.com/2/e/priip/PRIIPSEU_<ISIN>_<language>_<country>.pdf, e.g. en_LU, and \
listed on ubs.com/lu/en/assetmanagement/funds/kiid.html.
- Fund pages load their document links later, so reading them shows none. They look like \
ubs.com/<country>/en/assetmanagement/funds/etf/\
<isin in lower case>-<fund name>.html.
- Avoid the UK (/uk/) pages, which may show UK documents.
- Funds with nearly the same name exist in Luxembourg (ISIN LU...) and Ireland (IE...): \
only the ISIN tells them apart.""",
    ),
    "invesco": Issuer(
        domains=("invesco.com", "invescomanagementcompany.ie"),
        addresses=(
            "https://www.invesco.com/content/dam/invesco/emea/en/product-documents/etf/"
            + "share-class/kid/{isin}_kid_en.pdf",
        ),
        hints="""\
- KIDs are at www.invesco.com/content/dam/invesco/emea/en/product-documents/etf/\
share-class/kid/<ISIN>_kid_en.pdf.
- Country pages such as invesco.com/hr/en.html list all ETFs by ISIN with a "View KID" \
link.""",
    ),
}  # fmt: skip


def get(name: str) -> Issuer | None:
    return ISSUERS.get(name.strip().lower())


def known_addresses(issuer: str, isin: str) -> list[str]:
    """Addresses worth trying before the agent starts."""
    found = get(issuer)
    patterns = found.addresses if found else ()
    return [p.format(isin=isin, isin_lower=isin.lower()) for p in patterns]
