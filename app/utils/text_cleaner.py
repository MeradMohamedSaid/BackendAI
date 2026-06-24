import re


def clean_text(text: str) -> str:
    if not text:
        return ""

    # -------------------------------
    # 1) Normalize common unicode junk
    # -------------------------------
    replacements = {
        "\xa0": " ",   # non-breaking space
        "\u200b": "",  # zero-width space
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",  # BOM
        "–": "-",      # en dash
        "—": "-",      # em dash
        "−": "-",      # minus sign
        "•": "•",      # keep bullet unified
        "●": "•",
        "▪": "•",
        "◦": "•",
        "·": "•",
        "’": "'",
        "“": '"',
        "”": '"',
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # -------------------------------
    # 2) Remove markdown heading markers only at line start
    #    ## SUMMARY -> SUMMARY
    #    ### INTERNSHIPS -> INTERNSHIPS
    # -------------------------------
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)

    # -------------------------------
    # 3) Normalize bullets at line start
    #    "- • text" -> "• text"
    #    "- text"   -> "• text"
    # -------------------------------
    text = re.sub(r"(?m)^\s*-\s*•\s*", "• ", text)
    text = re.sub(r"(?m)^\s*-\s+", "• ", text)

    # -------------------------------
    # 4) Remove decorative separators but keep useful symbols
    #    Keep: @ . + # / : - ( ) |
    #    because they matter for emails, phones, dates, C++, C#, URLs
    # -------------------------------
    text = re.sub(r"[ \t]+", " ", text)

    # -------------------------------
    # 5) Fix spacing around pipes
    #    "email | phone" => "email | phone"
    # -------------------------------
    text = re.sub(r"\s*\|\s*", " | ", text)

    # -------------------------------
    # 6) Collapse excessive punctuation (but protect C++, C#, ellipses not needed)
    # -------------------------------
    # multiple pipes
    text = re.sub(r"\|{2,}", "|", text)

    # multiple bullets
    text = re.sub(r"(?:•\s*){2,}", "• ", text)

    # multiple spaces again
    text = re.sub(r"[ \t]+", " ", text)

    # -------------------------------
    # 7) Clean empty / noisy lines
    # -------------------------------
    lines = []
    for line in text.splitlines():
        line = line.strip()

        # remove lines that are just punctuation noise
        if not line:
            lines.append("")
            continue

        if re.fullmatch(r"[-_=~|•\s]+", line):
            continue

        lines.append(line)

    text = "\n".join(lines)

    # -------------------------------
    # 8) Collapse too many blank lines
    #    Keep section structure
    # -------------------------------
    text = re.sub(r"\n{3,}", "\n\n", text)

    # -------------------------------
    # 9) Final trim
    # -------------------------------
    return text.strip()