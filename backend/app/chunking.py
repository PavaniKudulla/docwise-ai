"""Step 3 of RAG: cut the text into small passages that can be searched."""
import re

MAX_CHARS = 700


# A dot after these does not end a sentence: "Rs. 499", "Dr. Rao", "No. 5", "J. Smith".
NOT_AN_END = "".join(rf"(?<!\b{word}\.)" for word in
                     ("[A-Z]", "Rs", "No", "Mr", "Ms", "Dr", "St", "vs", "Mrs", "Fig", "Prof", "approx", "e\\.g", "i\\.e"))
SENTENCE_END = re.compile(rf"(?<=[.!?]){NOT_AN_END}\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[tuple[str, str]]:
    """Return (heading, passage) pairs. A heading includes the ones above it: "Results > Costs".

    A passage never crosses a heading. Neighbouring passages share one sentence,
    so a fact that sits on the border is not lost. Line breaks are kept, so table
    rows and list items stay separate.
    """
    chunks: list[tuple[str, str]] = []
    heading, current, size = "", [], 0
    path: dict[int, str] = {}  # the open heading of each level
    empty = False  # is there a heading without text so far?

    def save():
        if current:
            chunks.append((heading, "".join(current).strip()))

    for line in re.split(r"\n+", text):
        line = line.strip()
        if match := re.match(r"(#{1,6})\s+(.*)", line):
            save()
            level, title = len(match[1]), match[2].strip()
            if empty and level <= max(path):
                chunks.append((heading, path[max(path)]))  # nothing below it: keep the words of the heading itself
            path = {n: t for n, t in path.items() if n < level} | {level: title}
            heading, current, size, empty = " > ".join(path.values()), [], 0, True
            continue
        empty = empty and not line
        separator = "\n"
        for sentence in split_sentences(line):
            # A "sentence" can be a huge table row, so cut very long ones.
            for start in range(0, len(sentence), max_chars - 1):
                piece = separator + sentence[start : start + max_chars - 1]
                separator = " "
                if current and size + len(piece) > max_chars:
                    save()
                    last = current[-1]
                    current = [last] if len(last) + len(piece) <= max_chars else []
                    size = sum(map(len, current))
                current.append(piece)
                size += len(piece)
    save()
    if empty:
        chunks.append((heading, path[max(path)]))
    return chunks
