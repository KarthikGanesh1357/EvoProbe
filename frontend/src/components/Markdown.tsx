import { createElement } from 'react'
import type { ReactNode } from 'react'

const INLINE_PATTERN =
  /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^)\s]+\))/g

function renderInline(text: string): ReactNode[] {
  const nodes: ReactNode[] = []
  let lastIndex = 0
  for (const match of text.matchAll(INLINE_PATTERN)) {
    const index = match.index ?? 0
    if (index > lastIndex) nodes.push(text.slice(lastIndex, index))
    const token = match[0]
    const key = `${index}-${token.length}`
    if (token.startsWith('**')) {
      nodes.push(<strong key={key}>{token.slice(2, -2)}</strong>)
    } else if (token.startsWith('`')) {
      nodes.push(<code key={key}>{token.slice(1, -1)}</code>)
    } else if (token.startsWith('*')) {
      nodes.push(<em key={key}>{token.slice(1, -1)}</em>)
    } else {
      const link = /^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/.exec(token)
      if (link) {
        nodes.push(
          <a key={key} href={link[2]} target="_blank" rel="noreferrer noopener">
            {link[1]}
          </a>,
        )
      } else {
        nodes.push(token)
      }
    }
    lastIndex = index + token.length
  }
  if (lastIndex < text.length) nodes.push(text.slice(lastIndex))
  return nodes
}

function tableCells(row: string): string[] {
  return row
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim())
}

function renderBlocks(text: string): ReactNode[] {
  const blocks: ReactNode[] = []
  const paragraph: string[] = []
  let list: { ordered: boolean; items: string[] } | null = null
  let code: string[] | null = null
  let table: string[] | null = null

  const flushParagraph = () => {
    if (paragraph.length === 0) return
    const nodes: ReactNode[] = []
    paragraph.forEach((line, index) => {
      const hardBreak = line.endsWith('  ')
      nodes.push(...renderInline(line.trimEnd()))
      if (index < paragraph.length - 1) {
        nodes.push(hardBreak ? <br key={`br-${index}`} /> : ' ')
      }
    })
    blocks.push(<p key={`p-${blocks.length}`}>{nodes}</p>)
    paragraph.length = 0
  }
  const flushList = () => {
    if (!list) return
    const items = list.items.map((item, index) => <li key={index}>{renderInline(item)}</li>)
    blocks.push(
      list.ordered ? (
        <ol key={`ol-${blocks.length}`}>{items}</ol>
      ) : (
        <ul key={`ul-${blocks.length}`}>{items}</ul>
      ),
    )
    list = null
  }
  const flushTable = () => {
    if (!table) return
    const rows = table
    table = null
    const isSeparator = (row: string) =>
      tableCells(row).every((cell) => /^:?-{2,}:?$/.test(cell))
    if (rows.length >= 2 && isSeparator(rows[1] ?? '')) {
      blocks.push(
        <div key={`table-${blocks.length}`} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {tableCells(rows[0] ?? '').map((cell, index) => (
                  <th key={index}>{renderInline(cell)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(2).map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {tableCells(row).map((cell, cellIndex) => (
                    <td key={cellIndex}>{renderInline(cell)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      )
    } else {
      rows.forEach((row) =>
        blocks.push(<p key={`p-${blocks.length}`}>{renderInline(row)}</p>),
      )
    }
  }

  for (const line of text.split('\n')) {
    if (line.trim().startsWith('```')) {
      flushTable()
      if (code) {
        blocks.push(
          <pre key={`pre-${blocks.length}`}>
            <code>{code.join('\n')}</code>
          </pre>,
        )
        code = null
      } else {
        flushParagraph()
        flushList()
        code = []
      }
      continue
    }
    if (code) {
      code.push(line)
      continue
    }
    const trimmed = line.trim()
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      flushParagraph()
      flushList()
      table = table ?? []
      table.push(trimmed)
      continue
    }
    flushTable()
    const heading = /^(#{1,6})\s+(.*)$/.exec(line)
    if (heading) {
      flushParagraph()
      flushList()
      const level = Math.min((heading[1] ?? '').length + 2, 6)
      blocks.push(
        createElement(`h${level}`, { key: `h-${blocks.length}` }, renderInline(heading[2] ?? '')),
      )
      continue
    }
    const bullet = /^\s*[-*]\s+(.*)$/.exec(line)
    const ordered = /^\s*\d+[.)]\s+(.*)$/.exec(line)
    if (bullet || ordered) {
      flushParagraph()
      const isOrdered = ordered !== null
      const item = ordered?.[1] ?? bullet?.[1] ?? ''
      if (list && list.ordered !== isOrdered) flushList()
      if (!list) list = { ordered: isOrdered, items: [] }
      list.items.push(item)
      continue
    }
    if (trimmed === '') {
      flushParagraph()
      flushList()
      continue
    }
    flushList()
    paragraph.push(line.trimStart())
  }
  flushTable()
  flushParagraph()
  flushList()
  if (code) {
    blocks.push(
      <pre key={`pre-${blocks.length}`}>
        <code>{code.join('\n')}</code>
      </pre>,
    )
  }
  return blocks
}

export function Markdown({ text }: { text: string }) {
  return <div className="markdown">{renderBlocks(text)}</div>
}
