// Turns the text of an answer into blocks that can be shown without raw HTML.
// Known marks: "- " or "1. " for a list item, **bold**, and [1] for a source.
function pieces(line) {
  return line.split(/(\*\*[^*]+\*\*|\[\d+\])/).filter(Boolean).map((part) => {
    if (/^\[\d+\]$/.test(part)) return { number: Number(part.slice(1, -1)) }
    if (/^\*\*[^*]+\*\*$/.test(part)) return { text: part.slice(2, -2), bold: true }
    return { text: part.replaceAll('**', '') }
  })
}

export function answerBlocks(text) {
  const blocks = []
  for (const line of text.split('\n')) {
    if (!line.trim()) continue
    const item = line.match(/^\s*([-*•]|\d+[.)])\s+(.*)$/)
    const type = !item ? 'p' : /\d/.test(item[1]) ? 'ol' : 'ul'
    // A full stop looks better before the source number than after it.
    const content = pieces((item ? item[2] : line).replace(/\s*((?:\[\d+\]\s*)+)\./g, '. $1').trimEnd())
    const last = blocks.at(-1)
    if (type !== 'p' && last?.type === type) last.items.push(content)
    else if (type !== 'p') blocks.push({ type, items: [content], start: parseInt(item[1]) || 1 })
    else blocks.push({ type, items: [content] })
  }
  return blocks
}
