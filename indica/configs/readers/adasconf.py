ADF15 = {
    # H: the Balmer file holds the Balmer series down to 368 nm (n = 3-17 -> 2)
    "h": {str(charge): dict(file_type="balmer", year="12") for charge in range(0, 1)},
    "he": {
        # He I: unresolved (singlet and triplet metastables folded in)
        "0": dict(
            file_type="pju",
            year="96",
        ),
        "1": dict(
            file_type="bnd",
            year="96",
        ),
    },
    "li": {str(charge): dict(file_type="pju", year="96") for charge in range(0, 3)},
    "ne": {str(charge): dict(file_type="pju", year="96") for charge in range(0, 8)},
    # Carbon: all metastable-unresolved, i.e. normalised to the charge-state density
    # (as given by e.g. SOLPS). Resolved files (*r) must not be used: get_adf15 does not
    # read the driving metastable (INDM) and format_pecs keeps only the first block per
    # (type, wavelength), so only the ground-metastable contribution would survive.
    # C I-III: vsu, the visible lines (pju holds only VUV lines < 230 nm for C I-III).
    # C IV-V: pju (excit, recom, chexc). C VI: bnd, the only file with its visible lines.
    "c": {
        "0": dict(file_type="vsu", year="96"),
        "1": dict(file_type="vsu", year="96"),
        "2": dict(file_type="vsu", year="96"),
        "3": dict(file_type="pju", year="96"),
        "4": dict(file_type="pju", year="96"),
        "5": dict(file_type="bnd", year="96"),
    },
    "b": {str(charge): dict(file_type="llu", year="93") for charge in range(0, 4)},
    "ar": {
        str(charge): dict(file_type="llu", year="transport") for charge in range(16, 18)
    },
    # Mo I: llu (unresolved). No ADF15 for Mo II and above on OpenADAS.
    "mo": {
        "0": dict(
            file_type="llu",
            year="93",
        ),
    },
}

ADF11: dict = {
    "h": {
        "scd": "96",
        "acd": "96",
        "ccd": "96",
        "plt": "96",
        "prb": "96",
        "prc": "96",
        "pls": "15",
        "prs": "15",
    },
    "he": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "89",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "li": {
        "scd": "96",
        "acd": "96",
        "ccd": "89",
        "plt": "96",
        "prb": "96",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "be": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "89",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "b": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "89",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "c": {
        "scd": "96",
        "acd": "96",
        "ccd": "89",
        "plt": "89",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
        "qcd": "96",
    },
    "o": {
        "scd": "96",
        "acd": "96",
        "ccd": "89",
        "plt": "96",
        "prb": "96",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "ne": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "89",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "ar": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "42",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "ni": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "89",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "kr": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "42",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "xe": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "42",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
    "mo": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "89",
        "prb": "89",
        "prc": "89",
    },
    "w": {
        "scd": "89",
        "acd": "89",
        "ccd": "89",
        "plt": "42",
        "prb": "89",
        "prc": "89",
        "pls": "15",
        "prs": "15",
    },
}
