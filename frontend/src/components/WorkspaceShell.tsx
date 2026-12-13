import type { ReactNode } from 'react'

import type { Provenance } from '../lib/api'
import { Icon } from './Icon'
import { ProvenanceBadge } from './ProvenanceBadge'

export type WorkspaceScreen = 'configuration' | 'results'
export type RunStatus = 'Not started' | 'Running' | 'Complete'

interface WorkspaceShellProps {
  screen: WorkspaceScreen
  onScreenChange: (screen: WorkspaceScreen) => void
  title: string
  description: string
  runStatus: RunStatus
  provenance: Provenance
  seed: string
  populationSize: string
  children: ReactNode
}

const NAV_ITEMS: Array<{
  id: WorkspaceScreen
  label: string
  icon: 'tune' | 'monitoring'
}> = [
  {
    id: 'configuration',
    label: 'Simulation configuration',
    icon: 'tune',
  },
  {
    id: 'results',
    label: 'Analysis results',
    icon: 'monitoring',
  },
]

export function WorkspaceShell({
  screen,
  onScreenChange,
  title,
  description,
  runStatus,
  provenance,
  seed,
  populationSize,
  children,
}: WorkspaceShellProps) {
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="sidebar__top">
          <div className="brand">
            <span className="brand__mark" aria-hidden="true">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                <path
                  d="M4 17C8 17 9 7 13 7C17 7 16 14 20 14"
                  stroke="#20D6C2"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
                <path
                  d="M4 10C8 10 10 18 14 18C17.5 18 18 11 20 11"
                  stroke="#67E8F9"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeDasharray="2 2"
                />
                <circle cx="13" cy="7" r="2.2" fill="#F59E0B" />
              </svg>
            </span>
            <span className="brand__text">
              <span className="brand__name">EvoProbe</span>
              <span className="brand__subtitle">Evolutionary Surveillance</span>
            </span>
          </div>

          <nav className="sidebar__nav" aria-label="Workspace navigation">
            <span className="sidebar__nav-label">Surveillance workflow</span>
            {NAV_ITEMS.map((item) => {
              const isActive = screen === item.id
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`sidebar__nav-item${isActive ? ' is-active' : ''}`}
                  onClick={() => onScreenChange(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                >
                  <Icon name={item.icon} className="sidebar__nav-icon" />
                  <span>{item.label}</span>
                </button>
              )
            })}
          </nav>
        </div>

        <div className="sidebar__run">
          <div className="sidebar__run-heading">
            <span>Active run</span>
            <span className={`run-status run-status--${slug(runStatus)}`}>
              {runStatus}
            </span>
          </div>
          <div className="sidebar__run-grid">
            <span className="sidebar__run-stat">
              <span>Seed</span>
              <strong>{seed || '—'}</strong>
            </span>
            <span className="sidebar__run-stat">
              <span>Pop. Ne</span>
              <strong>{populationSize || '—'}</strong>
            </span>
          </div>
        </div>
      </aside>

      <div className="workspace">
        <header className="hero">
          <div className="hero__inner">
            <div className="hero__copy">
              <ProvenanceBadge provenance={provenance} />
              <div className="hero__heading">
                <div className="hero__title-row">
                  <h1>{title}</h1>
                  {screen === 'results' && (
                    <span className="mode-label">Demonstration mode</span>
                  )}
                </div>
                <p>{description}</p>
              </div>
            </div>

            <div className="hero__visual">
              <ConceptualVisual />
            </div>
          </div>
        </header>

        <main className="workspace__content">{children}</main>
      </div>
    </div>
  )
}

function ConceptualVisual() {
  return (
    <div className="concept-panel">
      <div className="concept-panel__tags" aria-hidden="true">
        <span className="concept-chip concept-chip--teal">
          <span className="concept-chip__dot" />
          Bacterial population loop
        </span>
        <span className="concept-chip concept-chip--amber">
          <span className="concept-chip__dot concept-chip__dot--amber" />
          Variant lineage
        </span>
      </div>

      <svg
        className="concept-panel__art"
        viewBox="0 0 560 250"
        role="img"
        aria-labelledby="concept-illustration-title concept-illustration-desc"
      >
        <title id="concept-illustration-title">
          Conceptual animation of rod-shaped bacteria dividing and inheriting a
          highlighted genetic variant
        </title>
        <desc id="concept-illustration-desc">
          An abstract population grows from one cell to two daughter cells and then four
          granddaughter cells. Some cells carry an amber variant marker. The variant
          share indicator rises and falls. This is a conceptual illustration, not observed
          data.
        </desc>
        <defs>
          <radialGradient id="hero-field-glow" cx="50%" cy="50%" r="55%">
            <stop offset="0%" stopColor="#20D6C2" stopOpacity="0.12" />
            <stop offset="100%" stopColor="#071426" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="hero-cell-body" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#173754" />
            <stop offset="100%" stopColor="#0B1C33" />
          </linearGradient>
          <linearGradient id="hero-variant-share" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#20D6C2" />
            <stop offset="100%" stopColor="#F59E0B" />
          </linearGradient>
        </defs>

        <rect width="560" height="250" fill="#071426" />
        <ellipse cx="280" cy="122" rx="250" ry="112" fill="url(#hero-field-glow)" />
        <ellipse
          cx="280"
          cy="122"
          rx="238"
          ry="102"
          fill="none"
          stroke="#173451"
          strokeDasharray="3 8"
          strokeOpacity="0.55"
        />
        <g className="concept-field" opacity="0.55">
          <circle cx="58" cy="62" r="2" fill="#67E8F9" />
          <circle cx="506" cy="56" r="2.4" fill="#20D6C2" />
          <circle cx="494" cy="202" r="2" fill="#F59E0B" />
          <circle cx="72" cy="196" r="2.5" fill="#CBD5E1" />
          <circle cx="414" cy="34" r="1.8" fill="#67E8F9" />
          <circle cx="132" cy="34" r="1.8" fill="#F59E0B" />
        </g>

        <g transform="translate(280 122)">
          <Bacterium variant className="bacterium bacterium--parent" />
        </g>

        <g transform="translate(200 122)">
          <Bacterium
            variant
            className="bacterium bacterium--daughter bacterium--daughter-a"
          />
        </g>
        <g transform="translate(360 122)">
          <Bacterium className="bacterium bacterium--daughter bacterium--daughter-b" />
        </g>

        <g transform="translate(145 82) rotate(-8)">
          <Bacterium
            variant
            className="bacterium bacterium--grand bacterium--grand-a"
          />
        </g>
        <g transform="translate(250 170) rotate(6)">
          <Bacterium className="bacterium bacterium--grand bacterium--grand-b" />
        </g>
        <g transform="translate(312 78) rotate(7)">
          <Bacterium className="bacterium bacterium--grand bacterium--grand-c" />
        </g>
        <g transform="translate(425 166) rotate(-5)">
          <Bacterium
            variant
            className="bacterium bacterium--grand bacterium--grand-d"
          />
        </g>
      </svg>

      <div className="concept-panel__frequency" aria-hidden="true">
        <span className="concept-panel__frequency-label">Variant share</span>
        <span className="concept-panel__frequency-track">
          <span />
        </span>
      </div>

      <div className="concept-panel__caption">
        <span>Binary fission &amp; variant inheritance</span>
        <span>Conceptual illustration</span>
      </div>
      <div className="concept-panel__progress" aria-hidden="true">
        <span />
      </div>
    </div>
  )
}

function Bacterium({
  variant = false,
  className,
}: {
  variant?: boolean
  className: string
}) {
  return (
    <g className={className}>
      <ellipse cx="0" cy="1" rx="50" ry="24" fill="#20D6C2" opacity="0.065" />
      <rect
        x="-43"
        y="-15"
        width="86"
        height="30"
        rx="15"
        fill="url(#hero-cell-body)"
        stroke={variant ? '#8D5F12' : '#294A6B'}
        strokeWidth="1.3"
      />
      <path
        d="M-27 0c9-9 19-10 28-4s17 8 25 1"
        stroke={variant ? '#F0B24A' : '#67E8F9'}
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeOpacity="0.72"
      />
      <path
        d="M-24 7c8 6 16 8 24 4s14-7 21-4"
        stroke="#20D6C2"
        strokeWidth="1.3"
        strokeLinecap="round"
        strokeDasharray="3 3"
        strokeOpacity="0.56"
      />
      {variant && (
        <g className="bacterium__variant">
          <circle cx="8" cy="0" r="8" fill="#F59E0B" opacity="0.2" />
          <circle cx="8" cy="0" r="3.4" fill="#F59E0B" />
        </g>
      )}
    </g>
  )
}

function slug(value: string) {
  return value.toLowerCase().replace(/\s+/g, '-')
}
