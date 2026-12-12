"""Tests for ontology term validation.

Offline tests exercise the real ``linkml-term-validator`` code paths without
network access, by pre-seeding its on-disk label cache and running the validator
in offline mode, where it answers exclusively from that cache. (It may build an
OLS adapter to check that a CURIE can be expanded, which makes no request.) Tests that need a live ontology service to assert that an
identifier genuinely does not exist, or that a term has been obsoleted, are
marked ``integration``.

The running example throughout is the failure this feature exists for:
``NCIT:C16814`` is a real NCIT term that resolves cleanly, and it denotes
Malaysia rather than the echocardiography a report claimed for it.
"""

import csv
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deep_research_client.cli import app
from deep_research_client.models import ResearchResult
from deep_research_client.ontologies import OntologyConfig
from deep_research_client.processing import ResultFormatter
from deep_research_client.validation import (
    FoundTerm,
    LabelAgreement,
    TermCheck,
    TermStatus,
    TermValidationReport,
    TermValidator,
    compare_labels,
    extract_terms,
    find_term_ids,
    label_similarity,
    strip_validation_section,
)
from deep_research_client.validation.term_validator import TermNames, _synonyms_for

# Labels as the ontologies actually give them, used to seed the offline cache.
CACHED_LABELS = {
    "NCIT:C16814": "Malaysia",
    "HP:0001250": "Seizure",
    "HP:0001083": "Ectopia lentis",
    "HP:0002616": "Aortic root aneurysm",
    "MONDO:0007947": "Marfan syndrome",
    "GO:0008543": "fibroblast growth factor receptor signaling pathway",
}


@pytest.fixture
def label_cache(tmp_path: Path) -> Path:
    """A pre-seeded label cache, in the layout the validator reads.

    One CSV per prefix, which is what ``linkml-term-validator`` writes after a
    live run, so an offline test reads exactly what an online one would have
    left behind.
    """
    cache_dir = tmp_path / "terms_cache"
    by_prefix: dict[str, dict[str, str]] = {}
    for curie, label in CACHED_LABELS.items():
        by_prefix.setdefault(curie.split(":", 1)[0], {})[curie] = label

    for prefix, entries in by_prefix.items():
        prefix_dir = cache_dir / prefix.lower()
        prefix_dir.mkdir(parents=True, exist_ok=True)
        with open(prefix_dir / "terms.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, ["curie", "label", "retrieved_at"])
            writer.writeheader()
            for curie in sorted(entries):
                writer.writerow(
                    {
                        "curie": curie,
                        "label": entries[curie],
                        "retrieved_at": "2026-01-01T00:00:00",
                    }
                )
    return cache_dir


@pytest.fixture
def offline_validator(label_cache: Path) -> TermValidator:
    """A validator that answers only from the seeded cache."""
    return TermValidator(cache_dir=label_cache, offline=True, cache_labels=False)


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Marfan syndrome (MONDO:0007947) is inherited.", ["MONDO:0007947"]),
        ("See HP:0001250 and NCIT:C16814.", ["HP:0001250", "NCIT:C16814"]),
        ("MESH:D008382 is cited too.", ["MESH:D008382"]),
        ("http://purl.obolibrary.org/obo/UBERON_0002101", ["UBERON:0002101"]),
        ("https://bioregistry.io/HP:0001250", ["HP:0001250"]),
        ("Taxon NCBITaxon:9606 was studied.", ["NCBITaxon:9606"]),
    ],
)
def test_curies_are_extracted(text: str, expected: list[str]) -> None:
    assert [t.term_id for t in find_term_ids(text)] == expected


@pytest.mark.parametrize(
    "text",
    [
        # Bibliographic namespaces belong to reference validation; extracting
        # them here would report every citation twice.
        "Cited as PMID:7913883.",
        "Cited as DOI:10.1038/ng1234.",
        "Cited as PMC11000121.",
        "Deposited under GEO:GSE68086.",
        # Shapes that look like CURIEs and are not.
        "Recorded at 2024-01-02T10:30:00 in the log.",
        "The ratio was 3:14 across sites.",
        "Note: 2019 was the peak year.",
        "See Table 2 for details.",
        "Read https://example.org/page for more.",
    ],
)
def test_non_terms_are_not_extracted(text: str) -> None:
    assert find_term_ids(text) == []


def test_mentions_are_counted() -> None:
    terms = find_term_ids("HP:0001250 recurs; see HP:0001250 again, and HP:0001250.")

    assert [(t.term_id, t.count) for t in terms] == [("HP:0001250", 3)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("| Echocardiography Test | NCIT:C16814 |", "Echocardiography Test"),
        ("| NCIT:C16814 | Echocardiography Test |", "Echocardiography Test"),
        ("- **Ectopia lentis** (HP:0001083)", "Ectopia lentis"),
        ("- Ectopia lentis (HP:0001083)", "Ectopia lentis"),
        ("HP:0001083: Ectopia lentis", "Ectopia lentis"),
        ("HP:0001083 - Ectopia lentis", "Ectopia lentis"),
        ("HP:0001083 (Ectopia lentis)", "Ectopia lentis"),
        ('"Ectopia lentis" (HP:0001083)', "Ectopia lentis"),
    ],
)
def test_labels_are_read_from_label_positions(text: str, expected: str) -> None:
    assert find_term_ids(text)[0].labels == (expected,)


@pytest.mark.parametrize(
    "text",
    [
        # A clause before a bracket is a clause, not a name. Reading it as one
        # manufactures a label mismatch for a correctly cited term.
        "Patients with aortic root dilation (HP:0002616) need monitoring.",
        # A parenthetical that is plainly not a name.
        "HP:0002616 (seen in 4 of 11 probands)",
        "HP:0002616 (see Table 2)",
        # A link target is not a label.
        "[HP:0002616](https://bioregistry.io/HP:0002616)",
    ],
)
def test_prose_is_not_read_as_a_label(text: str) -> None:
    assert find_term_ids(text)[0].labels == ()


@pytest.mark.parametrize(
    "text, expected",
    [
        # A parenthetical aside after a separator is not part of the name. The
        # bracketed form of the same aside was always handled; this is the
        # separator form held to the same standard.
        ("- HP:0001250 - Seizure (observed in 3 patients)", "Seizure"),
        ("| HP:0001250 - Seizure (observed) | note |", "Seizure"),
        # A comma-led clause that opens with a word no label opens with.
        ("HP:0001250: Seizure, reported in 4 of 11 probands.", "Seizure"),
        ("HP:0001250 - Seizure, seen in most patients", "Seizure"),
        # Commas are ordinary inside real labels, so these survive whole.
        ("HP:0001250: Seizure, generalized", "Seizure, generalized"),
        # Long labels are common and legitimate; no word cap may truncate them.
        (
            "GO:0000122 - negative regulation of transcription by RNA polymerase II",
            "negative regulation of transcription by RNA polymerase II",
        ),
    ],
)
def test_prose_after_a_separator_is_not_read_into_the_label(
    text: str, expected: str
) -> None:
    """Reading an aside as the name reports a correctly cited term as wrong."""
    assert find_term_ids(text)[0].labels == (expected,)


# Real MONDO/OMIM-style names, whose later comma-separated segments open with
# function words. Cutting at those would report a correctly cited term as naming
# something else - and rare-disease reports, which this tool is aimed at, are
# full of them.
LABELS_WITH_FUNCTION_WORD_SEGMENTS = [
    "microcephaly, with or without chorioretinopathy, lymphedema, "
    "or intellectual disability",
    "hypotonia, infantile, with psychomotor retardation and characteristic facies",
    "deafness, autosomal recessive, with or without vestibular dysfunction",
]


def test_the_clause_openers_are_a_subset_of_the_first_word_openers() -> None:
    """The two word lists answer different questions, and one implies the other.

    A word that can appear nowhere in a label certainly cannot appear first, so
    the narrow set belongs inside the wider one. They are maintained by hand, so
    this pins the containment rather than leaving the drift silent - and
    reversing the relation is what produced the truncation bug they were split
    apart to fix.
    """
    from deep_research_client.validation.term_extraction import (
        _NON_LABEL_OPENERS,
        _TRAILING_CLAUSE_OPENERS,
    )

    assert _TRAILING_CLAUSE_OPENERS <= _NON_LABEL_OPENERS


@pytest.mark.parametrize("label", LABELS_WITH_FUNCTION_WORD_SEGMENTS)
@pytest.mark.parametrize("layout", ["table", "separator"])
def test_a_real_name_with_function_word_segments_survives_whole(
    label: str, layout: str
) -> None:
    """Trailing-clause trimming must not truncate a name that simply has commas."""
    line = (
        f"| {label} | MONDO:0013452 |"
        if layout == "table"
        else f"MONDO:0013452 - {label}"
    )

    assert find_term_ids(line)[0].labels == (label,)


@pytest.mark.parametrize("label", LABELS_WITH_FUNCTION_WORD_SEGMENTS)
def test_a_real_name_with_function_word_segments_is_not_a_mismatch(
    label: str, label_cache: Path
) -> None:
    """End to end: the report names the term exactly, so nothing may be flagged."""
    prefix_dir = label_cache / "mondo"
    prefix_dir.mkdir(parents=True, exist_ok=True)
    with open(prefix_dir / "terms.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["curie", "label", "retrieved_at"])
        writer.writeheader()
        writer.writerow(
            {
                "curie": "MONDO:0013452",
                "label": label,
                "retrieved_at": "2026-01-01T00:00:00",
            }
        )
    validator = TermValidator(cache_dir=label_cache, offline=True, cache_labels=False)

    report = validator.validate_markdown(f"| {label} | MONDO:0013452 |")

    assert report.checked_terms[0].agreement == LabelAgreement.MATCH
    assert not report.has_problems


def test_a_perfectly_named_term_needs_no_synonym_fetch(
    offline_validator: TermValidator,
) -> None:
    """The fetch guard is a no-op only while compare_labels short-circuits.

    `_compare` skips the synonym lookup when every reported name is already the
    ontology label, which is correct only because `compare_labels` returns on
    an exact canonical match before it reads either synonym sequence - a
    precondition living in another module. If that short-circuit ever moves,
    the guard starts changing verdicts, and only for perfectly-named terms,
    which is a hard shape to notice. Pinned from the side that would break.

    Both hazards the guard faces are covered, and the second one only because
    "Seizures" folds to score exactly 1.0 against "Seizure": `compare_labels`
    returns from its exact-synonym loop on a 1.0 score, so were that loop ever
    moved above the canonical short-circuit, the unguarded side would come back
    naming a synonym while the guarded side would not. That is load-bearing
    rather than incidental, so it is asserted below - a future edit swapping the
    fixture for a synonym that scores less would quietly lose the coverage.
    """
    term = FoundTerm(term_id="HP:0001250", prefix="HP", labels=("Seizure",))
    ontology = offline_validator._build_ontology_access()

    assert label_similarity("Seizure", "Seizures") == 1.0

    guarded = offline_validator._compare(term, "Seizure", ontology)
    with_synonyms = compare_labels("Seizure", "Seizure", ["Seizures"], ["Epilepsy"])

    assert guarded == with_synonyms


def test_an_aside_after_a_separator_does_not_become_a_mismatch(
    offline_validator: TermValidator,
) -> None:
    """End to end: the term is cited correctly, so nothing may be flagged."""
    report = offline_validator.validate_markdown(
        "- HP:0001250 - Seizure (observed in 3 patients)"
    )

    assert report.checked_terms[0].agreement == LabelAgreement.MATCH
    assert not report.has_problems


def test_a_label_column_that_links_out_is_still_the_label() -> None:
    """The CURIE in a label cell's href must not disqualify that cell."""
    row = "| [Seizure](https://bioregistry.io/HP:0001250) | HP:0001250 | rare |"

    assert find_term_ids(row)[0].labels == ("Seizure",)


def test_a_term_named_two_ways_keeps_both_names() -> None:
    report = "| Seizure | HP:0001250 |\n| Convulsion | HP:0001250 |\n"

    assert find_term_ids(report)[0].labels == ("Seizure", "Convulsion")


def test_citations_are_scanned_alongside_the_body() -> None:
    terms = extract_terms("Body cites HP:0001250.", ["Appendix lists MONDO:0007947"])

    assert [t.term_id for t in terms] == ["HP:0001250", "MONDO:0007947"]


# --------------------------------------------------------------------------
# Label comparison
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reported, canonical, expected",
    [
        ("Marfan syndrome", "Marfan syndrome", LabelAgreement.MATCH),
        ("marfan SYNDROME", "Marfan syndrome", LabelAgreement.MATCH),
        ("seizures", "Seizure", LabelAgreement.MATCH),
        ("Seizure, generalized", "generalized seizure", LabelAgreement.MATCH),
        ("T-cell receptor", "T cell receptor", LabelAgreement.MATCH),
        ("Long QT syndrome", "Long QT syndrome 1", LabelAgreement.VARIANT),
        (
            "fibroblast growth factor receptor signalling pathway",
            "fibroblast growth factor receptor signaling pathway",
            LabelAgreement.VARIANT,
        ),
        ("Echocardiography Test", "Malaysia", LabelAgreement.MISMATCH),
        ("water", "oxygen molecule", LabelAgreement.MISMATCH),
    ],
)
def test_label_agreement(reported: str, canonical: str, expected: LabelAgreement) -> None:
    agreement = compare_labels(reported, canonical).agreement

    assert agreement == expected


@pytest.mark.parametrize(
    "reported, canonical, exact, related, expected",
    [
        # An exact synonym is another name for the same thing, so it is a match.
        ("Seizures", "Seizure", ["Seizures"], [], LabelAgreement.MATCH),
        ("seizure", "Seizure", ["Seizures"], [], LabelAgreement.MATCH),
        # A related synonym names something adjacent, not the same thing.
        ("Epilepsy", "Seizure", ["Seizures"], ["Epilepsy"], LabelAgreement.VARIANT),
        # Close to a synonym without being it: still worth a look, not an error.
        ("Long fingers", "Arachnodactyly", [], ["Long slender fingers"], LabelAgreement.VARIANT),
        # Synonyms must not rescue a genuinely wrong identifier.
        (
            "Echocardiography Test",
            "Malaysia",
            ["Malaysia, Federation of"],
            [],
            LabelAgreement.MISMATCH,
        ),
    ],
)
def test_synonyms_are_weighed_by_scope(
    reported: str,
    canonical: str,
    exact: list[str],
    related: list[str],
    expected: LabelAgreement,
) -> None:
    """Exact synonyms are the term's own names; other scopes are only adjacent."""
    assert compare_labels(reported, canonical, exact, related).agreement == expected


def test_a_mismatch_names_no_synonym() -> None:
    """The closest of a bad lot is not a name that was recognised.

    Reporting one puts a clause on the mislabelled line saying the ontology
    lists the report's name among the term's own - which argues against the
    finding, on the line this whole check exists to produce.
    """
    comparison = compare_labels(
        "Echocardiography Test", "Malaysia", exact_synonyms=["Malaysia, Federation of"]
    )

    assert comparison.agreement == LabelAgreement.MISMATCH
    assert comparison.matched_synonym is None
    # The similarity still reflects the closest name, which is what it documents.
    assert comparison.similarity > label_similarity("Echocardiography Test", "Malaysia")


def test_a_mislabelled_line_carries_no_synonym_clause() -> None:
    """The renderer must not be the only thing standing between the two."""
    check = TermCheck(
        term_id="NCIT:C16814",
        prefix="NCIT",
        status=TermStatus.VERIFIED,
        ontology_label="Malaysia",
        reported_labels=["Echocardiography Test"],
        agreement=LabelAgreement.MISMATCH,
        matched_synonym=None,
    )

    line = TermValidationReport._label_lines([check])[0]

    assert "among its other names" not in line
    assert "Malaysia" in line


def test_a_synonym_match_says_which_synonym() -> None:
    """The reader needs to see what the report was reaching for."""
    comparison = compare_labels("Epilepsy", "Seizure", [], ["Epilepsy"])

    assert comparison.matched_synonym == "Epilepsy"
    assert comparison.agreement == LabelAgreement.VARIANT


def test_the_terms_own_label_wins_over_a_synonym() -> None:
    """A name that is the label is a match on the label, with no synonym cited."""
    comparison = compare_labels("Seizure", "Seizure", ["Seizures"], [])

    assert comparison.agreement == LabelAgreement.MATCH
    assert comparison.matched_synonym is None


@pytest.mark.parametrize(
    "mapping, expected_exact, expected_related",
    [
        (
            {
                "rdfs:label": ["Seizure"],
                "oio:hasExactSynonym": ["Seizures"],
                "oio:hasRelatedSynonym": ["Epilepsy"],
                "oio:hasBroadSynonym": ["Neurologic abnormality"],
            },
            ("Seizures",),
            ("Epilepsy", "Neurologic abnormality"),
        ),
        # The label is not a synonym of itself, and is compared against directly.
        ({"rdfs:label": ["Seizure"]}, (), ()),
    ],
)
def test_an_oak_alias_map_is_split_by_scope(
    mapping: dict, expected_exact: tuple, expected_related: tuple
) -> None:
    """The shape OAK's local adapters serve, and ontogpt reads."""
    from deep_research_client.validation.term_validator import _names_from_alias_map

    names = _names_from_alias_map(mapping)

    assert names.exact == expected_exact
    assert set(names.related) == set(expected_related)


def test_a_missing_label_is_not_judged() -> None:
    assert compare_labels("", "Seizure").agreement == LabelAgreement.NOT_ASSESSED
    assert compare_labels("Seizure", "").agreement == LabelAgreement.NOT_ASSESSED


def test_mismatches_score_far_below_near_misses() -> None:
    """The threshold has margin on both sides, so it is not a knife edge."""
    mismatch = label_similarity("Echocardiography Test", "Malaysia")
    near_miss = label_similarity("Type 2 diabetes", "type 2 diabetes mellitus")

    assert mismatch < 0.3 < 0.7 < near_miss


# --------------------------------------------------------------------------
# Validation, offline
# --------------------------------------------------------------------------


def test_a_correctly_named_term_passes(offline_validator: TermValidator) -> None:
    report = offline_validator.validate_markdown("| Seizure | HP:0001250 |")

    check = report.checked_terms[0]
    assert check.status == TermStatus.VERIFIED
    assert check.agreement == LabelAgreement.MATCH
    assert check.ontology_label == "Seizure"
    assert not report.has_problems


def test_a_real_term_named_as_something_else_is_caught(
    offline_validator: TermValidator,
) -> None:
    """The failure from the issue: the identifier resolves and means Malaysia."""
    report = offline_validator.validate_markdown("| Echocardiography Test | NCIT:C16814 |")

    check = report.checked_terms[0]
    assert check.status == TermStatus.VERIFIED
    assert check.agreement == LabelAgreement.MISMATCH
    assert check.ontology_label == "Malaysia"
    assert check.reported_labels == ["Echocardiography Test"]
    assert report.has_problems
    assert [t.term_id for t in report.mislabelled_terms] == ["NCIT:C16814"]


def test_an_unlabelled_term_is_resolved_but_not_judged(
    offline_validator: TermValidator,
) -> None:
    report = offline_validator.validate_markdown("Discussed at length in MONDO:0007947.")

    check = report.checked_terms[0]
    assert check.status == TermStatus.VERIFIED
    assert check.agreement == LabelAgreement.NOT_ASSESSED
    assert report.labels_checked == 0


def test_the_worst_of_several_names_is_the_verdict(
    offline_validator: TermValidator,
) -> None:
    """One correct name does not excuse an incorrect one for the same term."""
    markdown = "| Seizure | HP:0001250 |\n| Malaysia | HP:0001250 |\n"

    check = offline_validator.validate_markdown(markdown).checked_terms[0]

    assert check.agreement == LabelAgreement.MISMATCH
    assert check.reported_labels == ["Seizure", "Malaysia"]


def test_label_checking_can_be_turned_off(label_cache: Path) -> None:
    validator = TermValidator(
        cache_dir=label_cache, offline=True, cache_labels=False, check_labels=False
    )

    check = validator.validate_markdown("| Echocardiography Test | NCIT:C16814 |").checked_terms[0]

    assert check.status == TermStatus.VERIFIED
    assert check.agreement == LabelAgreement.NOT_ASSESSED


def test_an_unreachable_term_is_unverifiable_not_invented(
    offline_validator: TermValidator,
) -> None:
    """Offline, an uncached term teaches us nothing, so it is not an accusation."""
    report = offline_validator.validate_markdown("Cites HP:0000118.")

    assert report.checked_terms[0].status == TermStatus.UNVERIFIABLE
    assert not report.has_problems


def test_offline_fetches_no_synonyms(offline_validator: TermValidator) -> None:
    """Offline means offline, including for the synonym lookup.

    The documented promise rests on `get_adapter` returning None when offline.
    If it ever returned a live adapter, the alias call would raise
    NotImplementedError, the OLS payload route would run, and an offline suite
    would reach the network while staying green - just slower.
    """
    ontology = offline_validator._build_ontology_access()

    assert _synonyms_for(ontology, "HP:0001250") == TermNames()


def test_an_unknown_prefix_is_unverifiable(offline_validator: TermValidator) -> None:
    report = offline_validator.validate_markdown("Cites FAKEONT:0001234.")

    assert report.checked_terms[0].status == TermStatus.UNVERIFIABLE
    assert report.unresolvable_prefixes == ["FAKEONT"]


def test_a_skipped_prefix_is_not_looked_up(label_cache: Path) -> None:
    validator = TermValidator(
        cache_dir=label_cache, offline=True, cache_labels=False, skip_prefixes=["NCIT"]
    )

    report = validator.validate_markdown("| Echocardiography Test | NCIT:C16814 |")

    check = report.checked_terms[0]
    assert check.status == TermStatus.UNVERIFIABLE
    assert "skipped" in (check.message or "")
    # A skipped prefix is a choice, not a gap in coverage, so it is not listed
    # among the prefixes nothing could resolve.
    assert report.unresolvable_prefixes == []


# What earlier runs cached for MeSH and ORDO through OLS, before issue #125:
# OAK's OLS adapter could not expand these CURIEs, so OLS answered with the
# ontology's first term. MESH:D999999999 is made up; the others are real.
# Reports write the prefix both ways, and the issue quotes MeSH:C564811.
POISONED_LABELS = {
    "MESH:D000082702": "bevonium",
    "MESH:D999999999": "bevonium",
    "MeSH:C564811": "bevonium",
    "ORDO:63269": "CC BY 4.0",
}


def _seed_cache(cache_dir: Path, labels: dict[str, str]) -> Path:
    """Add rows to a label cache, in the layout ``linkml-term-validator`` writes."""
    for curie, label in labels.items():
        prefix_dir = cache_dir / curie.split(":", 1)[0].lower()
        prefix_dir.mkdir(parents=True, exist_ok=True)
        path = prefix_dir / "terms.csv"
        is_new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, ["curie", "label", "retrieved_at"])
            if is_new:
                writer.writeheader()
            writer.writerow({"curie": curie, "label": label, "retrieved_at": "2026-01-01T00:00:00"})
    return cache_dir


@pytest.mark.parametrize("offline", [True, False])
def test_a_curie_ols_cannot_expand_is_unverifiable_despite_its_cached_label(
    label_cache: Path, offline: bool
) -> None:
    """The cached "bevonium" rows must not make MeSH or ORDO IDs resolve (issue #125).

    Live, the check runs before the label lookup, which reads the file cache
    first, so no request is made either way. A made-up MeSH ID is the case that
    matters most: it must never count as resolved.
    """
    _seed_cache(label_cache, POISONED_LABELS)
    validator = TermValidator(cache_dir=label_cache, offline=offline)

    report = validator.validate_markdown(
        "| Default Mode Network | MESH:D000082702 |\n"
        "| Made up | MESH:D999999999 |\n"
        "| hereditary spastic paraplegia general category | MeSH:C564811 |\n"
        "| short_form ORDO_63269 | ORDO:63269 |\n"
    )

    statuses = {check.term_id: check.status for check in report.checked_terms}
    assert statuses == dict.fromkeys(POISONED_LABELS, TermStatus.UNVERIFIABLE)
    assert all(check.ontology_label is None for check in report.checked_terms)
    assert all("cannot look up" in (check.message or "") for check in report.checked_terms)
    assert report.unresolvable_prefixes == ["MESH", "MeSH", "ORDO"]
    assert not report.has_problems


def test_terms_ols_can_expand_still_resolve_from_the_cache(label_cache: Path) -> None:
    """The check passes over prefixes OLS expands, so their cached labels stand."""
    _seed_cache(label_cache, POISONED_LABELS)
    validator = TermValidator(cache_dir=label_cache, offline=True, cache_labels=False)

    report = validator.validate_markdown("Seizure (HP:0001250) and MESH:D999999999.")

    statuses = {check.term_id: check.status for check in report.checked_terms}
    assert statuses == {"HP:0001250": TermStatus.VERIFIED, "MESH:D999999999": TermStatus.UNVERIFIABLE}


@pytest.mark.parametrize(
    "validator_args, expected",
    [
        ({"adapter": "sqlite:obo:"}, TermStatus.VERIFIED),
        ({"ontologies": OntologyConfig(ontology_adapters={"MESH": "sqlite:obo:mesh"})}, TermStatus.VERIFIED),
        ({"ontologies": OntologyConfig(ontology_adapters={"MESH": "ols:mesh"})}, TermStatus.UNVERIFIABLE),
        ({"ontologies": OntologyConfig(ontology_adapters={"MESH": None})}, TermStatus.UNVERIFIABLE),
    ],
)
def test_only_a_prefix_served_through_ols_is_checked(
    tmp_path: Path, validator_args: dict, expected: TermStatus
) -> None:
    """A MeSH label cached from an adapter other than OLS is still trusted.

    Offline, so no adapter but OLS is ever built: a ``sqlite:obo:`` one would
    download the ontology. An entry with no value takes the default, ``ols:``.
    """
    cache_dir = _seed_cache(tmp_path / "cache", {"MESH:D000082702": "Default Mode Network"})
    validator = TermValidator(cache_dir=cache_dir, offline=True, cache_labels=False, **validator_args)

    report = validator.validate_markdown("| Default Mode Network | MESH:D000082702 |")

    assert report.checked_terms[0].status == expected


@pytest.mark.parametrize("offline", [True, False])
@pytest.mark.parametrize(
    "configured_prefix, cited",
    [("MESH", "MeSH:C564811"), ("MeSH", "MESH:D999999999"), ("mesh", "MESH:D000082702")],
)
def test_a_configured_prefix_is_checked_whatever_its_case(
    label_cache: Path, offline: bool, configured_prefix: str, cited: str
) -> None:
    """A MeSH ID written in another case than the config's is still checked.

    The label cache is read before any adapter is looked for, and the config
    lookup there is exact, so a "MeSH:" row under a "MESH" entry came back as
    "bevonium" until the check matched the config ignoring case. Found in review.
    """
    _seed_cache(label_cache, POISONED_LABELS)
    validator = TermValidator(
        cache_dir=label_cache,
        offline=offline,
        ontologies=OntologyConfig(ontology_adapters={configured_prefix: None}),
    )

    check = validator.validate_markdown(f"| A label | {cited} |").checked_terms[0]

    assert check.status == TermStatus.UNVERIFIABLE
    assert check.ontology_label is None
    assert "cannot look up" in (check.message or "")


def test_a_term_limit_truncates_and_says_so(offline_validator: TermValidator) -> None:
    offline_validator.max_terms = 1

    report = offline_validator.validate_markdown("HP:0001250 and HP:0001083 and MONDO:0007947")

    assert report.total_terms == 1
    assert report.truncated
    assert "stopped early" in report.to_markdown()


def test_a_previous_section_is_not_re_extracted(offline_validator: TermValidator) -> None:
    """Re-validating an annotated report must not read its own output back in."""
    body = "| Echocardiography Test | NCIT:C16814 |\n"
    once = offline_validator.validate_markdown(body)
    annotated = body + "\n" + once.to_markdown()

    twice = offline_validator.validate_markdown(annotated)

    assert [t.term_id for t in twice.checked_terms] == ["NCIT:C16814"]
    assert twice.checked_terms[0].reported_labels == ["Echocardiography Test"]


def test_a_research_result_is_validated(offline_validator: TermValidator) -> None:
    result = ResearchResult(
        query="Marfan syndrome",
        markdown="| Seizure | HP:0001250 |",
        provider="mock",
        citations=["Appendix: MONDO:0007947"],
    )

    report = offline_validator.validate_result(result)

    assert [t.term_id for t in report.checked_terms] == ["HP:0001250", "MONDO:0007947"]


def test_terms_can_be_supplied_directly(offline_validator: TermValidator) -> None:
    """The library entry point below extraction, for callers with their own terms."""
    report = offline_validator.validate_terms(
        [FoundTerm(term_id="NCIT:C16814", prefix="NCIT", labels=("Echocardiography Test",))]
    )

    assert report.checked_terms[0].agreement == LabelAgreement.MISMATCH


def test_the_extra_is_required() -> None:
    from deep_research_client.validation import term_validator_is_available

    assert term_validator_is_available() is True


# --------------------------------------------------------------------------
# Report model and rendering
# --------------------------------------------------------------------------


def test_an_empty_report_says_it_found_nothing() -> None:
    assert "No ontology term identifiers" in TermValidationReport().to_markdown()


def test_counts_exclude_unverifiable_terms_from_the_rate() -> None:
    """Skipping half a term list must not halve its apparent failure rate."""
    report = TermValidationReport(
        terms=[
            TermCheck(term_id="HP:0000001", prefix="HP", status=TermStatus.NOT_FOUND),
            TermCheck(term_id="HP:0000002", prefix="HP", status=TermStatus.VERIFIED),
            TermCheck(term_id="XX:0000003", prefix="XX", status=TermStatus.UNVERIFIABLE),
        ]
    )

    assert report.resolvable_count == 2
    assert report.confabulation_rate == 0.5


def test_a_clean_sweep_of_failures_is_hedged() -> None:
    report = TermValidationReport(
        terms=[
            TermCheck(term_id=f"HP:999999{n}", prefix="HP", status=TermStatus.NOT_FOUND)
            for n in range(3)
        ]
    )

    assert report.all_terms_failed
    assert "ontology service" in report.to_markdown()


def test_one_failure_is_not_hedged_away() -> None:
    """Hedging a single failure would excuse the mistake the check exists for."""
    report = TermValidationReport(
        terms=[TermCheck(term_id="HP:9999999", prefix="HP", status=TermStatus.NOT_FOUND)]
    )

    assert not report.all_terms_failed


def test_the_summary_states_what_the_rate_hides() -> None:
    """A clean resolution rate must not read as an all-clear for labels."""
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="NCIT:C16814",
                prefix="NCIT",
                status=TermStatus.VERIFIED,
                ontology_label="Malaysia",
                reported_labels=["Echocardiography Test"],
                agreement=LabelAgreement.MISMATCH,
            )
        ]
    )

    summary = report.summary()

    assert summary["confabulation_rate"] == 0.0
    assert summary["labels_mismatched"] == 1
    assert summary["needs_review"] is True
    # Both names, so the finding is legible without opening the report.
    assert summary["mislabelled_terms"] == [
        {
            "term_id": "NCIT:C16814",
            "reported_labels": ["Echocardiography Test"],
            "ontology_label": "Malaysia",
        }
    ]


def test_obsolete_terms_do_not_fail_a_build_but_are_flagged() -> None:
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="GO:0008022",
                prefix="GO",
                status=TermStatus.OBSOLETE,
                ontology_label="obsolete protein C-terminus binding",
                replaced_by="GO:0005515",
            )
        ]
    )

    assert not report.has_problems
    assert report.summary()["needs_review"] is True
    assert report.summary()["obsolete_terms"] == [
        {
            "term_id": "GO:0008022",
            "ontology_label": "obsolete protein C-terminus binding",
            "replaced_by": "GO:0005515",
        }
    ]
    assert "GO:0005515" in report.to_markdown()


def test_an_obsolete_term_without_a_replacement_omits_the_key() -> None:
    """A replacement the ontology does not state is absent, not null."""
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="GO:0000005",
                prefix="GO",
                status=TermStatus.OBSOLETE,
                ontology_label="obsolete ribosomal chaperone activity",
            )
        ]
    )

    assert report.summary()["obsolete_terms"] == [
        {
            "term_id": "GO:0000005",
            "ontology_label": "obsolete ribosomal chaperone activity",
        }
    ]


def test_a_term_named_two_ways_keeps_both_in_the_summary() -> None:
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="NCIT:C16814",
                prefix="NCIT",
                status=TermStatus.VERIFIED,
                ontology_label="Malaysia",
                reported_labels=["Echocardiography Test", "Echocardiogram"],
                agreement=LabelAgreement.MISMATCH,
            )
        ]
    )

    assert report.summary()["mislabelled_terms"][0]["reported_labels"] == [
        "Echocardiography Test",
        "Echocardiogram",
    ]


def test_variant_labels_are_listed_rather_than_judged() -> None:
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="MONDO:0100316",
                prefix="MONDO",
                status=TermStatus.VERIFIED,
                ontology_label="Long QT syndrome 1",
                reported_labels=["Long QT syndrome"],
                agreement=LabelAgreement.VARIANT,
            )
        ]
    )

    assert not report.has_problems
    assert "worth a second look" in report.to_markdown().lower()


def test_inconsistent_naming_is_surfaced() -> None:
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="HP:0001250",
                prefix="HP",
                status=TermStatus.VERIFIED,
                ontology_label="Seizure",
                reported_labels=["Seizure", "Seizures"],
                agreement=LabelAgreement.MATCH,
            )
        ]
    )

    assert [t.term_id for t in report.inconsistently_named_terms] == ["HP:0001250"]
    assert "named inconsistently" in report.to_markdown()


def test_the_markdown_contrasts_both_names() -> None:
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="NCIT:C16814",
                prefix="NCIT",
                status=TermStatus.VERIFIED,
                ontology_label="Malaysia",
                reported_labels=["Echocardiography Test"],
                agreement=LabelAgreement.MISMATCH,
            )
        ]
    )

    markdown = report.to_markdown()

    assert "Echocardiography Test" in markdown
    assert "Malaysia" in markdown


def test_status_is_stored_as_a_string() -> None:
    """Pins the use_enum_values behaviour inherited from the generated base."""
    check = TermCheck(term_id="HP:11", prefix="HP", status=TermStatus.VERIFIED)

    assert check.status == TermStatus.VERIFIED
    assert check.status == "VERIFIED"
    assert not isinstance(check.status, TermStatus)


def test_report_serialises_with_exclude_none() -> None:
    assert TermValidationReport().model_dump(exclude_none=True) == {"truncated": False}


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def test_both_validation_sections_are_stripped() -> None:
    annotated = (
        "# Report\n\nBody.\n\n"
        "## Reference Validation\n\nRefs.\n\n"
        "## Term Validation\n\nTerms.\n"
    )

    assert strip_validation_section(annotated) == "# Report\n\nBody.\n"


def test_a_section_is_cut_at_its_heading_not_at_a_later_mention() -> None:
    """Locating the cut by searching for the heading text can split a section.

    The halves are then both written back, mangling the file - and this runs on
    the path that overwrites the user's report.
    """
    from deep_research_client.validation import render_with_sections, split_validation_sections

    doc = (
        "# Report\n\nBody text.\n\n"
        "## Reference Validation\n\nRefs.\n\n"
        "## Term Validation\n\n"
        "Superseded; see ## Term Validation in the archive.\n"
    )

    body, sections = split_validation_sections(doc)

    assert body == "# Report\n\nBody text.\n"
    assert [heading for heading, _ in sections] == [
        "## Reference Validation",
        "## Term Validation",
    ]
    # Rewriting the other section must not split the term section in two. The
    # count is of heading *lines*: the section's own prose mentions the heading
    # mid-sentence, which is the whole point of the case.
    rewritten = render_with_sections(
        body, sections, "## Reference Validation", "## Reference Validation\n\nNew refs."
    )
    assert len(re.findall(r"^## Term Validation$", rewritten, re.MULTILINE)) == 1
    assert "Superseded; see ## Term Validation in the archive." in rewritten


def test_a_discussed_heading_is_left_alone() -> None:
    body = (
        "# Report\n\n## Term Validation\n\nWe explain the method.\n\n"
        "## Conclusions\n\nText.\n"
    )

    assert strip_validation_section(body) == body


def test_the_formatter_embeds_a_term_section() -> None:
    result = ResearchResult(query="q", markdown="Body", provider="mock")
    report = TermValidationReport(
        terms=[
            TermCheck(
                term_id="NCIT:C16814",
                prefix="NCIT",
                status=TermStatus.VERIFIED,
                ontology_label="Malaysia",
                reported_labels=["Echocardiography Test"],
                agreement=LabelAgreement.MISMATCH,
            )
        ]
    )

    formatted = ResultFormatter().format_full_markdown(result, term_validation=report)

    assert "## Term Validation" in formatted
    assert "term_validation:" in formatted
    assert "needs_review: true" in formatted


def test_both_validation_sections_can_be_embedded_together() -> None:
    """--validate-references and --validate-terms compose in one report."""
    from deep_research_client.validation import (
        ReferenceCheck,
        ReferenceStatus,
        ReferenceValidationReport,
    )

    result = ResearchResult(query="q", markdown="Body", provider="mock")
    references = ReferenceValidationReport(
        references=[ReferenceCheck(reference_id="PMID:1", status=ReferenceStatus.VERIFIED)]
    )
    terms = TermValidationReport(
        terms=[TermCheck(term_id="HP:0001250", prefix="HP", status=TermStatus.VERIFIED)]
    )

    formatted = ResultFormatter().format_full_markdown(
        result, reference_validation=references, term_validation=terms
    )

    assert "## Reference Validation" in formatted
    assert "## Term Validation" in formatted
    assert "reference_validation:" in formatted
    assert "term_validation:" in formatted
    # Both come off again, so re-validating does not read them back in.
    assert strip_validation_section(formatted).endswith("Body\n")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


@pytest.fixture
def report_file(tmp_path: Path) -> Path:
    path = tmp_path / "report.md"
    path.write_text(
        "# Marfan syndrome\n\n"
        "| Assessment | Term |\n"
        "| --- | --- |\n"
        "| Echocardiography Test | NCIT:C16814 |\n"
        "| Seizure | HP:0001250 |\n",
        encoding="utf-8",
    )
    return path


def _offline_args(report_file: Path, label_cache: Path) -> list[str]:
    return [
        "validate-terms",
        str(report_file),
        "--offline",
        "--cache-dir",
        str(label_cache),
    ]


def test_cli_prints_a_report(report_file: Path, label_cache: Path) -> None:
    result = CliRunner().invoke(app, _offline_args(report_file, label_cache))

    assert result.exit_code == 0
    assert "Malaysia" in result.stdout


def test_cli_writes_in_place(report_file: Path, label_cache: Path) -> None:
    result = CliRunner().invoke(app, _offline_args(report_file, label_cache) + ["--in-place"])

    assert result.exit_code == 0
    written = report_file.read_text(encoding="utf-8")
    assert written.startswith("# Marfan syndrome")
    assert "## Term Validation" in written


def test_cli_in_place_is_idempotent(report_file: Path, label_cache: Path) -> None:
    """A second run must replace the section, not stack another one on it."""
    args = _offline_args(report_file, label_cache) + ["--in-place"]
    CliRunner().invoke(app, args)
    CliRunner().invoke(app, args)

    assert report_file.read_text(encoding="utf-8").count("## Term Validation") == 1


def test_cli_in_place_refreshes_a_stale_frontmatter_summary(
    tmp_path: Path, label_cache: Path
) -> None:
    """A summary left by an earlier run must not contradict the fresh section."""
    path = tmp_path / "annotated.md"
    path.write_text(
        "---\n"
        "title: Report\n"
        "term_validation:\n"
        "  total_terms: 99\n"
        "  needs_review: false\n"
        "---\n"
        "| Echocardiography Test | NCIT:C16814 |\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, _offline_args(path, label_cache) + ["--in-place"])

    assert result.exit_code == 0
    written = path.read_text(encoding="utf-8")
    assert "total_terms: 1" in written
    assert "total_terms: 99" not in written
    assert "needs_review: true" in written
    assert "title: Report" in written


def test_cli_in_place_leaves_a_hand_written_frontmatter_alone(
    tmp_path: Path, label_cache: Path
) -> None:
    """A file that never carried a summary is not reformatted by this tool."""
    path = tmp_path / "handwritten.md"
    path.write_text(
        "---\ntitle: Report\nauthor:   Someone\n---\n| Seizure | HP:0001250 |\n",
        encoding="utf-8",
    )

    CliRunner().invoke(app, _offline_args(path, label_cache) + ["--in-place"])

    assert "author:   Someone" in path.read_text(encoding="utf-8")


@pytest.fixture
def report_with_both_sections(tmp_path: Path) -> Path:
    """A report already annotated by both validation commands."""
    path = tmp_path / "both.md"
    path.write_text(
        "---\n"
        "title: Report\n"
        "reference_validation:\n"
        "  total_references: 1\n"
        "term_validation:\n"
        "  total_terms: 1\n"
        "---\n"
        "# Report\n\n"
        "| Seizure | HP:0001250 |\n\n"
        "## Reference Validation\n\n"
        "All extracted references resolved successfully.\n\n"
        "## Term Validation\n\n"
        "Stale section from an earlier run.\n",
        encoding="utf-8",
    )
    return path


def test_cli_in_place_keeps_the_other_commands_section(
    report_with_both_sections: Path, label_cache: Path
) -> None:
    """Stripping both sections to re-extract must not delete the other one.

    Losing it would also leave its frontmatter summary describing a section no
    longer in the file, which is worse than either failure alone.
    """
    result = CliRunner().invoke(
        app, _offline_args(report_with_both_sections, label_cache) + ["--in-place"]
    )

    assert result.exit_code == 0
    written = report_with_both_sections.read_text(encoding="utf-8")
    assert written.count("## Reference Validation") == 1
    assert "All extracted references resolved successfully." in written
    assert "reference_validation:" in written
    # The term section was rewritten, not stacked.
    assert written.count("## Term Validation") == 1
    assert "Stale section from an earlier run." not in written
    # And the reference section keeps its place ahead of the term section.
    assert written.index("## Reference Validation") < written.index("## Term Validation")


def test_cli_validate_references_in_place_keeps_the_term_section(
    report_with_both_sections: Path
) -> None:
    """The mirror image: the reference command must not drop the term section."""
    result = CliRunner().invoke(
        app,
        [
            "validate-references",
            str(report_with_both_sections),
            "--in-place",
            "--no-check-quotes",
            "--skip-prefix",
            "PMID",
            "--skip-prefix",
            "DOI",
        ],
    )

    assert result.exit_code == 0, result.output
    written = report_with_both_sections.read_text(encoding="utf-8")
    assert written.count("## Term Validation") == 1
    assert "Stale section from an earlier run." in written
    assert written.count("## Reference Validation") == 1


def test_cli_writes_json(report_file: Path, label_cache: Path, tmp_path: Path) -> None:
    out = tmp_path / "terms.json"

    result = CliRunner().invoke(app, _offline_args(report_file, label_cache) + ["--json", str(out)])

    assert result.exit_code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["terms"][0]["term_id"] == "NCIT:C16814"
    assert payload["terms"][0]["ontology_label"] == "Malaysia"


def test_cli_fails_the_build_on_a_mislabelled_term(
    report_file: Path, label_cache: Path
) -> None:
    result = CliRunner().invoke(
        app, _offline_args(report_file, label_cache) + ["--fail-on-unresolved"]
    )

    assert result.exit_code == 2


def test_cli_passes_a_clean_report(tmp_path: Path, label_cache: Path) -> None:
    clean = tmp_path / "clean.md"
    clean.write_text("| Seizure | HP:0001250 |\n", encoding="utf-8")

    result = CliRunner().invoke(
        app, _offline_args(clean, label_cache) + ["--fail-on-unresolved"]
    )

    assert result.exit_code == 0


def test_cli_rejects_a_missing_file(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["validate-terms", str(tmp_path / "nope.md")])

    assert result.exit_code == 1


def test_cli_rejects_multiple_files_with_one_output(
    report_file: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.md"
    other.write_text("HP:0001250\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["validate-terms", str(report_file), str(other), "--output", str(tmp_path / "o.md")],
    )

    assert result.exit_code == 1


def test_cli_research_warns_about_a_term_flag_passed_without_validation(
    monkeypatch,
) -> None:
    """The unused-flag warning compares against each option's default.

    A repeatable option whose framework default is not None would make this fire
    on every plain research run; its absence is covered by the reference suite's
    equivalent test, and this pins the other direction for the term flags.
    """
    monkeypatch.setenv("ENABLE_MOCK_PROVIDER", "true")

    result = CliRunner().invoke(
        app,
        [
            "research",
            "widgets",
            "--provider",
            "mock",
            "--no-cache",
            "--term-skip-prefix",
            "HP",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "--term-skip-prefix has no effect" in result.output


def test_lookup_errors_are_reported_as_an_unreachable_service() -> None:
    """A rate-limited or erroring ontology is an outage, not a traceback.

    The resolver raises rather than reporting a term as absent, so the type has
    to be one the CLI catches; catching only OSError and ValueError would let it
    through as a stack trace.
    """
    from deep_research_client.validation import lookup_error_types

    types = lookup_error_types()

    assert types, "the terms extra is installed, so the outage type should resolve"
    assert all(issubclass(t, Exception) for t in types)
    # Precisely the reason it needs naming: it is not already covered.
    assert not any(issubclass(t, (OSError, ValueError)) for t in types)


# --------------------------------------------------------------------------
# Issue #111: an unreachable ontology service is survived, not fatal
# --------------------------------------------------------------------------


def _service_error_type():
    from deep_research_client.validation import lookup_error_types

    types = lookup_error_types()
    if not types:
        pytest.skip("terms extra not installed; cannot raise the outage type")
    return types[0]


def test_an_unreachable_term_is_unverifiable_and_the_run_continues(monkeypatch, tmp_path):
    """Issue #111: one term's service outage must not abort the whole run.

    The unreachable term is kept as UNVERIFIABLE (never NOT_FOUND, which would
    turn an outage into an accusation), and every term the service can still
    answer is validated as usual.
    """
    from deep_research_client.validation.term_validator import TermValidator
    from deep_research_client.validation.term_models import (
        SERVICE_UNREACHABLE_MESSAGE,
        TermStatus,
    )
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()

    class FakeOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            if curie == "HP:0001337":
                raise ServiceUnavailable("connection timed out")
            return "Dystonia" if curie == "HP:0001332" else None

        def is_obsolete(self, curie):
            return False

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=False)
    monkeypatch.setattr(validator, "_build_ontology_access", lambda: FakeOntology())

    report = validator.validate_terms([
        FoundTerm(term_id="HP:0001337", prefix="HP"),
        FoundTerm(term_id="HP:0001332", prefix="HP"),
    ])

    by_id = {c.term_id: c for c in report.checked_terms}
    assert by_id["HP:0001337"].status == TermStatus.UNVERIFIABLE
    assert by_id["HP:0001337"].message == SERVICE_UNREACHABLE_MESSAGE
    assert by_id["HP:0001332"].status == TermStatus.VERIFIED
    assert [t.term_id for t in report.service_unreachable_terms] == ["HP:0001337"]
    # One term timing out must not brand its whole prefix as having no resolver.
    assert "HP" not in report.unresolvable_prefixes


def test_a_total_outage_completes_without_aborting(monkeypatch, tmp_path):
    """Every term unreachable still returns a report (no traceback), with every
    term UNVERIFIABLE and none accused of confabulation."""
    from deep_research_client.validation.term_validator import TermValidator
    from deep_research_client.validation.term_models import TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()

    class DeadOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            raise ServiceUnavailable("service is down")

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=False)
    monkeypatch.setattr(validator, "_build_ontology_access", lambda: DeadOntology())

    report = validator.validate_terms([
        FoundTerm(term_id="HP:0000001", prefix="HP"),
        FoundTerm(term_id="GO:0000002", prefix="GO"),
    ])

    assert report.total_terms == 2
    assert all(c.status == TermStatus.UNVERIFIABLE for c in report.checked_terms)
    assert len(report.service_unreachable_terms) == 2
    assert report.not_found_count == 0  # an outage is never read as fabrication
    assert report.unresolvable_prefixes == []  # not "no resolver" either


def test_a_pass_two_synonym_outage_does_not_abort_the_run(monkeypatch, tmp_path):
    """Issue #111 pass two: a term whose label resolves but whose synonym lookup
    goes unreachable must not abort the run. The term stays VERIFIED and its
    label is left NOT_ASSESSED rather than raising a false MISMATCH."""
    from deep_research_client.validation.term_validator import TermValidator
    from deep_research_client.validation.term_datamodel import LabelAgreement, TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()

    class FlakyAdapter:
        def entity_alias_map(self, curie):
            raise ServiceUnavailable("synonym lookup timed out")

    class FakeOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            return "Dystonia"  # resolves, but differs from the reported label

        def is_obsolete(self, curie):
            return False

        def get_adapter(self, prefix):
            return FlakyAdapter()

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=True)
    monkeypatch.setattr(validator, "_build_ontology_access", lambda: FakeOntology())

    report = validator.validate_terms([
        FoundTerm(term_id="HP:0001332", prefix="HP", labels=("Chorea",)),
    ])

    check = report.checked_terms[0]
    assert check.status == TermStatus.VERIFIED  # the identifier resolved
    assert check.agreement == LabelAgreement.NOT_ASSESSED  # name could not be judged
    assert report.service_unreachable_terms == []  # it resolved, so not unreachable


def test_an_is_obsolete_outage_keeps_the_term_but_flags_the_gap(monkeypatch, tmp_path):
    """The label resolved but the obsolescence check could not be reached: keep
    the term VERIFIED, but say obsolescence is unknown so an obsolete term is not
    quietly reported as clean."""
    from deep_research_client.validation.term_validator import TermValidator
    from deep_research_client.validation.term_datamodel import TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()

    class FakeOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            return "Dystonia"

        def is_obsolete(self, curie):
            raise ServiceUnavailable("obsolescence check timed out")

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=False)
    monkeypatch.setattr(validator, "_build_ontology_access", lambda: FakeOntology())

    report = validator.validate_terms([FoundTerm(term_id="HP:0001332", prefix="HP")])

    check = report.checked_terms[0]
    assert check.status == TermStatus.VERIFIED
    assert "obsolete could not be checked" in (check.message or "")
    assert report.not_found_count == 0
    # The gap must reach the markdown report and summary, not only the message.
    md = report.to_markdown()
    assert "obsolescence could not be checked" in md
    assert "HP:0001332" in md
    assert report.summary()["obsolescence_unchecked"] == 1


def test_the_breaker_still_resolves_cached_terms(monkeypatch, tmp_path):
    """Issue #111 re-review: once the breaker trips, cached terms must still
    resolve -- otherwise "re-run resumes from the cache" is a false promise."""
    from deep_research_client.validation.term_validator import (
        TermValidator,
        _CIRCUIT_BREAKER_THRESHOLD,
    )
    from deep_research_client.validation.term_datamodel import TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()
    CACHED = "HP:0001250"

    class LiveOntology:  # the live service: every network lookup fails
        oak_config: dict = {}

        def get_label(self, curie):
            raise ServiceUnavailable("down")

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

    class CacheOntology:  # offline=True resolver: answers only the cached term
        oak_config: dict = {}

        def get_label(self, curie):
            return "Seizure" if curie == CACHED else None

        def is_obsolete(self, curie):
            return False

    def build(offline=False):
        return CacheOntology() if offline else LiveOntology()

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=False)
    monkeypatch.setattr(validator, "_build_ontology_access", build)

    terms = [FoundTerm(term_id=f"HP:{i:07d}", prefix="HP")
             for i in range(_CIRCUIT_BREAKER_THRESHOLD)]
    terms.append(FoundTerm(term_id=CACHED, prefix="HP"))
    report = validator.validate_terms(terms)

    by_id = {c.term_id: c for c in report.checked_terms}
    assert by_id[CACHED].status == TermStatus.VERIFIED  # cache answered after the trip
    assert len(report.service_unreachable_terms) == _CIRCUIT_BREAKER_THRESHOLD


def test_pass_two_uses_the_cache_after_the_breaker_trips(monkeypatch, tmp_path):
    """Issue #111 re-review 2: after the breaker trips, pass two (synonyms /
    replacement) must also avoid the dead live service, or a cached term with a
    variant label pays a full network timeout -- the cost the breaker removes."""
    from deep_research_client.validation.term_validator import (
        TermValidator,
        _CIRCUIT_BREAKER_THRESHOLD,
    )
    from deep_research_client.validation.term_datamodel import LabelAgreement, TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()
    CACHED = "HP:0001332"
    live_pass2 = {"n": 0}

    class LiveOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            raise ServiceUnavailable("down")

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

        def get_adapter(self, prefix):  # a pass-two lookup reaching the live service
            live_pass2["n"] += 1
            raise ServiceUnavailable("down")

    class CacheOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            return "Dystonia" if curie == CACHED else None

        def is_obsolete(self, curie):
            return False

        def get_adapter(self, prefix):
            return None  # no synonyms offline, and no network

    def build(offline=False):
        return CacheOntology() if offline else LiveOntology()

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=True)
    monkeypatch.setattr(validator, "_build_ontology_access", build)

    terms = [FoundTerm(term_id=f"HP:{i:07d}", prefix="HP")
             for i in range(_CIRCUIT_BREAKER_THRESHOLD)]
    terms.append(FoundTerm(term_id=CACHED, prefix="HP", labels=("Chorea",)))
    report = validator.validate_terms(terms)

    by_id = {c.term_id: c for c in report.checked_terms}
    assert by_id[CACHED].status == TermStatus.VERIFIED  # resolved from the cache
    assert live_pass2["n"] == 0  # pass two never touched the live service after the trip
    # Its differing label is left unjudged, not called a MISMATCH on no synonyms.
    assert by_id[CACHED].agreement == LabelAgreement.NOT_ASSESSED


def test_a_pre_trip_term_keeps_its_synonyms_after_a_later_trip(monkeypatch, tmp_path):
    """A term resolved live before the breaker trips keeps the live accessor in
    pass two (its OLS payload is memoised, costs nothing), so a later outage does
    not strip its synonyms or downgrade a correct name to NOT_ASSESSED."""
    from deep_research_client.validation.term_validator import (
        TermValidator,
        _CIRCUIT_BREAKER_THRESHOLD,
    )
    from deep_research_client.validation.term_datamodel import LabelAgreement, TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()
    GOOD = "HP:0001250"

    class SynAdapter:
        def entity_alias_map(self, curie):  # memoised synonyms, no network
            return {"rdfs:label": ["Seizure"], "oio:hasExactSynonym": ["Seizures"]}

    class LiveOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            if curie == GOOD:
                return "Seizure"
            raise ServiceUnavailable("down")

        def is_obsolete(self, curie):
            return False

        def get_adapter(self, prefix):
            return SynAdapter()

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=True)
    monkeypatch.setattr(validator, "_build_ontology_access", lambda offline=False: LiveOntology())

    # GOOD resolves live first (reported as an exact synonym), then a run of
    # failures trips the breaker.
    terms = [FoundTerm(term_id=GOOD, prefix="HP", labels=("Seizures",))]
    terms += [FoundTerm(term_id=f"HP:{i:07d}", prefix="HP")
              for i in range(_CIRCUIT_BREAKER_THRESHOLD)]
    report = validator.validate_terms(terms)

    good = {c.term_id: c for c in report.checked_terms}[GOOD]
    assert good.status == TermStatus.VERIFIED
    # The exact synonym still matches via the live accessor's memoised payload.
    assert good.agreement == LabelAgreement.MATCH


def test_a_pre_trip_obsolete_unknown_term_skips_the_network_after_a_trip(monkeypatch, tmp_path):
    """A term resolved live before the trip whose is_obsolete failed has no
    memoised payload, so a post-trip synonym fetch would hit the dead service.
    Such a term is marked synonyms-unreachable: its non-exact label is left
    NOT_ASSESSED and no network call is made."""
    from deep_research_client.validation.term_validator import (
        TermValidator,
        _CIRCUIT_BREAKER_THRESHOLD,
    )
    from deep_research_client.validation.term_datamodel import LabelAgreement, TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()
    GOOD = "HP:0001250"
    live_syn = {"n": 0}

    class LiveOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            if curie == GOOD:
                return "Seizure"
            raise ServiceUnavailable("down")

        def is_obsolete(self, curie):
            raise ServiceUnavailable("obsolescence check down")  # -> obsolete_unknown

        def get_adapter(self, prefix):
            live_syn["n"] += 1  # a pass-two synonym fetch reaching the live service
            raise ServiceUnavailable("down")

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=True)
    monkeypatch.setattr(validator, "_build_ontology_access", lambda offline=False: LiveOntology())

    terms = [FoundTerm(term_id=GOOD, prefix="HP", labels=("Chorea",))]  # label differs
    terms += [FoundTerm(term_id=f"HP:{i:07d}", prefix="HP")
              for i in range(_CIRCUIT_BREAKER_THRESHOLD)]
    report = validator.validate_terms(terms)

    good = {c.term_id: c for c in report.checked_terms}[GOOD]
    assert good.status == TermStatus.VERIFIED
    assert good.agreement == LabelAgreement.NOT_ASSESSED  # not judged without synonyms
    assert live_syn["n"] == 0  # no synonym fetch to the dead service


def test_an_offline_lookup_that_raises_is_tolerated(monkeypatch, tmp_path):
    """If the offline resolver raises instead of returning None for an uncached
    term, the post-trip term is still marked unreachable, not aborted."""
    from deep_research_client.validation.term_validator import (
        TermValidator,
        _CIRCUIT_BREAKER_THRESHOLD,
    )
    from deep_research_client.validation.term_datamodel import TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()

    class LiveOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            raise ServiceUnavailable("down")

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

    class RaisingCache:
        oak_config: dict = {}

        def get_label(self, curie):
            raise ServiceUnavailable("offline resolver refused")

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

    def build(offline=False):
        return RaisingCache() if offline else LiveOntology()

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=False)
    monkeypatch.setattr(validator, "_build_ontology_access", build)

    terms = [FoundTerm(term_id=f"HP:{i:07d}", prefix="HP")
             for i in range(_CIRCUIT_BREAKER_THRESHOLD + 1)]
    report = validator.validate_terms(terms)  # must not raise

    assert all(c.status == TermStatus.UNVERIFIABLE for c in report.checked_terms)
    assert len(report.service_unreachable_terms) == len(terms)


def test_a_replacement_outage_on_an_obsolete_term_does_not_abort(monkeypatch, tmp_path):
    """An obsolete term whose replacement lookup goes unreachable stays OBSOLETE
    with no replacement, rather than aborting the run."""
    from deep_research_client.validation.term_validator import TermValidator
    from deep_research_client.validation.term_datamodel import TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()

    class FakeOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            return "Old term"

        def is_obsolete(self, curie):
            return True

        def get_adapter(self, prefix):
            return object()

        def _is_ols_adapter(self, adapter):
            return True

        def _ols_term_dict(self, adapter, curie):
            raise ServiceUnavailable("replacement lookup down")

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=False)
    monkeypatch.setattr(validator, "_build_ontology_access", lambda offline=False: FakeOntology())

    report = validator.validate_terms([FoundTerm(term_id="HP:0001250", prefix="HP")])

    check = report.checked_terms[0]
    assert check.status == TermStatus.OBSOLETE
    assert check.replaced_by is None  # replacement unreachable, not a crash


def test_the_circuit_breaker_stops_calling_the_live_service(monkeypatch, tmp_path):
    """A total outage must not wait out one network timeout per term: after a run
    of consecutive failures the live service is not called again. The cache is
    still consulted (for free), so with an empty cache the rest come back
    unreachable without further network waits."""
    from deep_research_client.validation.term_validator import (
        TermValidator,
        _CIRCUIT_BREAKER_THRESHOLD,
    )
    from deep_research_client.validation.term_datamodel import TermStatus
    from deep_research_client.validation.term_extraction import FoundTerm

    ServiceUnavailable = _service_error_type()
    live_calls = {"n": 0}

    class LiveOntology:  # the network: every lookup fails and is counted
        oak_config: dict = {}

        def get_label(self, curie):
            live_calls["n"] += 1
            raise ServiceUnavailable("down")

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

    class EmptyCache:  # offline=True resolver: nothing cached, no network
        oak_config: dict = {}

        def get_label(self, curie):
            return None

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

    def build(offline=False):
        return EmptyCache() if offline else LiveOntology()

    validator = TermValidator(cache_dir=tmp_path / "cache", check_labels=False)
    monkeypatch.setattr(validator, "_build_ontology_access", build)

    terms = [FoundTerm(term_id=f"HP:{i:07d}", prefix="HP")
             for i in range(_CIRCUIT_BREAKER_THRESHOLD + 5)]
    report = validator.validate_terms(terms)

    # The live service was hit at most the breaker threshold times, not once per term.
    assert live_calls["n"] == _CIRCUIT_BREAKER_THRESHOLD
    assert all(c.status == TermStatus.UNVERIFIABLE for c in report.checked_terms)
    assert len(report.service_unreachable_terms) == len(terms)


def test_cli_validate_terms_survives_a_total_outage(monkeypatch, tmp_path):
    """End to end: an outage no longer exits 3, and --in-place leaves an existing
    file untouched rather than overwriting it with an all-unverifiable section."""
    from deep_research_client.validation.term_validator import TermValidator

    ServiceUnavailable = _service_error_type()

    class DeadOntology:
        oak_config: dict = {}

        def get_label(self, curie):
            raise ServiceUnavailable("down")

        def is_obsolete(self, curie):  # pragma: no cover - never reached
            return False

    monkeypatch.setattr(
        TermValidator, "_build_ontology_access", lambda self: DeadOntology()
    )

    report = tmp_path / "report.md"
    original = "# R\n\n| Seizure | HP:0001250 |\n"
    report.write_text(original, encoding="utf-8")

    result = CliRunner().invoke(app, ["validate-terms", str(report), "--in-place"])

    assert result.exit_code == 0, result.output  # was exit 3 before #111
    assert report.read_text(encoding="utf-8") == original  # file left untouched


def test_to_markdown_flags_unreachable_terms():
    """The rendered report names the terms the service could not be reached for
    and tells the reader a re-run may resolve them."""
    from deep_research_client.validation.term_models import (
        SERVICE_UNREACHABLE_MESSAGE,
        TermCheck,
        TermStatus,
        TermValidationReport,
    )

    report = TermValidationReport(terms=[
        TermCheck(
            term_id="UBERON:0002107", prefix="UBERON",
            status=TermStatus.UNVERIFIABLE, occurrences=3,
            message=SERVICE_UNREACHABLE_MESSAGE,
        ),
    ])
    md = report.to_markdown()
    assert "could not be reached" in md
    assert "UBERON:0002107" in md
    assert "re-run" in md.lower()


# --------------------------------------------------------------------------
# Generated model
# --------------------------------------------------------------------------


def test_term_datamodel_matches_linkml_schema() -> None:
    """term_datamodel.py is generated; regenerate it with `just gen-term-datamodel`.

    Guards against the checked-in Pydantic model drifting from the LinkML schema
    that is its source of truth.
    """
    import shutil
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    schema = Path("src/deep_research_client/validation/term_validation.yaml")
    generated = repo_root / "src/deep_research_client/validation/term_datamodel.py"

    gen_pydantic = shutil.which("gen-pydantic", path=str(Path(sys.executable).parent))
    if not gen_pydantic:
        pytest.skip("linkml is not installed; install the dev dependency group to check drift")

    completed = subprocess.run(
        [gen_pydantic, str(schema)],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, f"gen-pydantic failed:\n{completed.stderr}"

    assert completed.stdout == generated.read_text(encoding="utf-8"), (
        "term_datamodel.py does not match term_validation.yaml. Either the schema "
        "changed or linkml was upgraded; run `just gen-term-datamodel` and review the diff."
    )


# --------------------------------------------------------------------------
# Integration: these need a live ontology service
# --------------------------------------------------------------------------


@pytest.mark.integration
def test_live_ols_does_not_resolve_mesh_ids_to_its_first_term(tmp_path: Path) -> None:
    """A real and a made-up MeSH ID are both unverifiable through OLS (issue #125).

    Before the check, both came back as "bevonium", and the made-up one counted
    as resolved. HP, which OLS can expand, still resolves in the same run.
    """
    validator = TermValidator(cache_dir=tmp_path / "cache")

    report = validator.validate_markdown(
        "| Default Mode Network | MESH:D000082702 |\n"
        "| Made up | MESH:D999999999 |\n"
        "| Seizure | HP:0001250 |\n"
    )

    statuses = {check.term_id: check.status for check in report.checked_terms}
    assert statuses == {
        "MESH:D000082702": TermStatus.UNVERIFIABLE,
        "MESH:D999999999": TermStatus.UNVERIFIABLE,
        "HP:0001250": TermStatus.VERIFIED,
    }
    assert report.unresolvable_prefixes == ["MESH"]


@pytest.mark.integration
def test_live_lookup_catches_the_malaysia_case(tmp_path: Path) -> None:
    validator = TermValidator(cache_dir=tmp_path / "cache")

    report = validator.validate_markdown("| Echocardiography Test | NCIT:C16814 |")

    check = report.checked_terms[0]
    assert check.status == TermStatus.VERIFIED
    assert check.ontology_label == "Malaysia"
    assert check.agreement == LabelAgreement.MISMATCH


@pytest.mark.integration
def test_live_synonyms_prevent_a_false_mismatch(tmp_path: Path) -> None:
    """A report naming a term by a real synonym must not be accused.

    "Long fingers" is what HP:0001166 means; against the label "Arachnodactyly"
    alone it scores below the threshold and reads as a mismatch. The ontology
    lists it, so consulting synonyms is what keeps the check honest here.
    """
    validator = TermValidator(cache_dir=tmp_path / "cache")

    report = validator.validate_markdown("| Long fingers | HP:0001166 |")

    check = report.checked_terms[0]
    assert check.status == TermStatus.VERIFIED
    assert check.agreement != LabelAgreement.MISMATCH
    assert check.matched_synonym
    assert not report.has_problems


@pytest.mark.integration
def test_live_synonyms_do_not_rescue_a_wrong_identifier(tmp_path: Path) -> None:
    """The Malaysia case must survive synonym lookup untouched."""
    validator = TermValidator(cache_dir=tmp_path / "cache")

    check = validator.validate_markdown(
        "| Echocardiography Test | NCIT:C16814 |"
    ).checked_terms[0]

    assert check.agreement == LabelAgreement.MISMATCH
    assert check.ontology_label == "Malaysia"


@pytest.mark.integration
def test_live_exact_synonyms_are_matches(tmp_path: Path) -> None:
    """An exact synonym is one of the term's own names, not a near miss.

    The reported name has to be one that does *not* fold onto the label, or the
    test proves nothing: "Seizures" against HP:0001250's "Seizure" scores 1.0 on
    the plural fold alone, so `_compare` skips the synonym fetch and
    `compare_labels` returns at the canonical short-circuit without reading a
    synonym at all. "Long slender fingers" shares no words with
    "Arachnodactyly", so reaching MATCH is only possible by resolving the
    synonym and reading its scope as exact.

    That makes this the one test covering the OLS payload's bare
    `hasExactSynonym` spelling, which is what every default-adapter run depends
    on: drop it from `_EXACT_SYNONYM_PREDICATES` and every exact synonym demotes
    to related, turning this MATCH into a VARIANT.
    """
    validator = TermValidator(cache_dir=tmp_path / "cache")

    check = validator.validate_markdown(
        "| Long slender fingers | HP:0001166 |"
    ).checked_terms[0]

    assert check.agreement == LabelAgreement.MATCH
    assert check.matched_synonym == "Long slender fingers"


@pytest.mark.integration
@pytest.mark.parametrize(
    "reported, expected_synonym",
    [
        # The worked example in docs/how-to/validate-terms.md, otherwise the one
        # bullet in the docs no test holds up.
        ("FGF receptor signalling", "FGF receptor signalling pathway"),
        # Far enough from the label ("fibroblast growth factor receptor signaling
        # pathway", 0.42) that only the synonym keeps it out of MISMATCH. This is
        # the row that shows what losing the fallback would cost.
        ("FGFR signalling", "FGFR signaling pathway"),
        # Verbatim, which scores 1.0 against the synonym: the exact loop returns
        # MATCH on a 1.0 score, the related path yields VARIANT at the same
        # score. So this row pins the *bucket* rather than the presence -
        # promoting these names to exact would turn it MATCH, and the docs
        # promise that an unscoped name is only ever under-credited would be
        # false with the rest of the suite still green.
        ("FGF receptor signalling pathway", "FGF receptor signalling pathway"),
    ],
)
def test_live_unscoped_synonyms_still_count(
    tmp_path: Path, reported: str, expected_synonym: str
) -> None:
    """OLS returns some ontologies' synonyms with no scope, and they still count.

    The only coverage of the unscoped fallback in `_names_from_ols_payload` -
    names taken from the payload's flat `synonyms` list, which carries no scope
    and so is read as related. Every synonym GO:0008543 carries arrives that
    way, so nothing else in this suite reaches that branch.

    It matters more than the exact-scope branch, because it fails in the
    accusing direction. Losing the exact spelling costs a MATCH that reads as a
    VARIANT, which is a hedge. Losing this costs a VARIANT that reads as a
    MISMATCH: a correctly cited term listed under "Terms the report names
    something else", tripping --fail-on-unresolved. That is the accusation this
    module exists to avoid, and the second case above is where it lands - the
    first stays VARIANT on label similarity alone and pins only the synonym.

    All three rows score below 1.0 against the *label*, so they reach VARIANT
    through `best_score` rather than the exact shortcut - which means they would
    pass whether these names arrived scoped or not. So the precondition is
    asserted rather than assumed, and asserted at the *source*: `related` has
    two feeds, scoped `obo_synonym` entries that are not exact and the flat
    `synonyms` list the fallback appends, and only the second is the branch
    under test. Checking `names.related` alone would not tell them apart, so a
    future OLS that scoped GO's synonyms narrowly would leave this green while
    the fallback quietly lost its only coverage.
    """
    validator = TermValidator(cache_dir=tmp_path / "cache")
    ontology = validator._build_ontology_access()

    payload = ontology._ols_term_dict(ontology.get_adapter("GO"), "GO:0008543")
    assert not payload.get("obo_synonym"), "GO:0008543's synonyms carry no scope at all"
    assert expected_synonym in payload["synonyms"]

    names = _synonyms_for(ontology, "GO:0008543")
    assert names.exact == ()
    assert expected_synonym in names.related

    report = validator.validate_markdown(f"| {reported} | GO:0008543 |")

    check = report.checked_terms[0]
    assert check.agreement == LabelAgreement.VARIANT
    assert check.matched_synonym == expected_synonym
    # The point of the branch: a term named by one of its own listed names is
    # not accused, and does not fail a build.
    assert not report.mislabelled_terms
    assert not report.has_problems


@pytest.mark.integration
def test_live_lookup_reports_an_invented_identifier(tmp_path: Path) -> None:
    """A live ontology is the only thing that can say a term does not exist."""
    validator = TermValidator(cache_dir=tmp_path / "cache")

    report = validator.validate_markdown("Cites HP:0001250 and HP:9999999.")

    by_id = {t.term_id: t for t in report.checked_terms}
    assert by_id["HP:0001250"].status == TermStatus.VERIFIED
    assert by_id["HP:9999999"].status == TermStatus.NOT_FOUND
    assert report.has_problems


@pytest.mark.integration
def test_live_lookup_reports_an_obsolete_term(tmp_path: Path) -> None:
    validator = TermValidator(cache_dir=tmp_path / "cache")

    check = validator.validate_markdown("Cites GO:0008022.").checked_terms[0]

    assert check.status == TermStatus.OBSOLETE
    assert check.replaced_by == "GO:0005515"


@pytest.mark.integration
def test_live_lookup_caches_labels_for_reuse(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    TermValidator(cache_dir=cache_dir).validate_markdown("Cites HP:0001250.")

    # The second run is offline, so it can only answer from what the first wrote.
    offline = TermValidator(cache_dir=cache_dir, offline=True, cache_labels=False)
    check = offline.validate_markdown("| Seizure | HP:0001250 |").checked_terms[0]

    assert check.status == TermStatus.VERIFIED
    assert check.agreement == LabelAgreement.MATCH
