import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { Markdown } from './Markdown'

describe('Markdown', () => {
  it('renders headings, lists, code blocks, and inline formatting', () => {
    render(
      <Markdown
        text={'## Results\n\n- **bold** item\n- `code` item\n\n```\nx = 1\n```'}
      />,
    )
    expect(screen.getByRole('heading', { level: 4 })).toHaveTextContent('Results')
    expect(screen.getByText('bold').tagName).toBe('STRONG')
    expect(screen.getByText('code').tagName).toBe('CODE')
    expect(screen.getByText('x = 1')).toBeInTheDocument()
    expect(screen.getAllByRole('listitem')).toHaveLength(2)
  })

  it('escapes raw html instead of rendering it', () => {
    render(<Markdown text={'<img src=x onerror=alert(1)>'} />)
    expect(document.querySelector('img')).toBeNull()
    expect(screen.getByText('<img src=x onerror=alert(1)>')).toBeInTheDocument()
  })

  it('renders http links only', () => {
    render(<Markdown text={'[docs](https://example.org) [bad](javascript:alert(1))'} />)
    expect(screen.getByRole('link', { name: 'docs' })).toHaveAttribute(
      'href',
      'https://example.org',
    )
    expect(screen.queryByRole('link', { name: 'bad' })).toBeNull()
  })

  it('renders tables', () => {
    render(<Markdown text={'| A | B |\n|---|---|\n| 1 | **two** |'} />)
    expect(screen.getByRole('table')).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'A' })).toBeInTheDocument()
    expect(screen.getByText('two').tagName).toBe('STRONG')
  })

  it('renders hard line breaks', () => {
    const { container } = render(<Markdown text={'first  \nsecond'} />)
    expect(container.querySelector('br')).not.toBeNull()
  })
})
