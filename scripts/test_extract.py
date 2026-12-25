"""Run from the project root: python scripts/test_extract.py"""

from extract import drop_headers_footers

# five short pages without headers
BODIES = [["alpha", "beta", "gamma"], ["delta", "epsilon", "zeta"], ["eta", "theta", "iota"],
          ["kappa", "lambda", "mu"], ["nu", "xi", "omicron"]]


def test_keeps_table_values_at_page_break() -> None:
    """The header and the page numbers 1 to 5 go, other numbers at the page edges stay."""
    pages = [["Header", str(n), *body] for n, body in enumerate(BODIES, 1)]
    pages[3] += ["6", "9"]  # table row cut by the page break
    pages[2] += ["2025", "tail"]  # four digits: never a page number
    pages[4] += ["5", "end"]  # table value equal to its page number
    expected = [*BODIES[:2], [*BODIES[2], "2025", "tail"], [*BODIES[3], "6", "9"], [*BODIES[4], "5", "end"]]
    assert drop_headers_footers(pages) == expected


def test_without_page_numbers() -> None:
    """Numbers stay when the document has no page numbers at all."""
    pages = [["Header", *body] for body in BODIES]
    pages[1] += ["16", "24"]
    assert drop_headers_footers(pages) == [BODIES[0], [*BODIES[1], "16", "24"], *BODIES[2:]]


if __name__ == "__main__":
    test_keeps_table_values_at_page_break()
    test_without_page_numbers()
    print("ok")
