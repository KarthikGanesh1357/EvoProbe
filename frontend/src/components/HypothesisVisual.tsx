import type { Hypothesis } from '../lib/api'

interface HypothesisVisualProps {
  hypothesis: Hypothesis
}

export function HypothesisVisual({ hypothesis }: HypothesisVisualProps) {
  return (
    <span
      className={`hypothesis-visual hypothesis-visual--${hypothesis}`}
      data-testid="hypothesis-visual"
      aria-hidden="true"
    >
      <svg viewBox="0 0 180 64" focusable="false">
        {hypothesis === 'drift' && <DriftVisual />}
        {hypothesis === 'selection' && <SelectionVisual />}
        {hypothesis === 'mutation' && <MutationVisual />}
        {hypothesis === 'migration' && <MigrationVisual />}
      </svg>
    </span>
  )
}

function DriftVisual() {
  return (
    <>
      <line
        x1="18"
        y1="50"
        x2="162"
        y2="50"
        stroke="#224166"
        strokeWidth="1"
      />
      <path
        d="M20 36C34 18 47 48 62 30S88 44 104 20S132 46 150 28l10 6"
        fill="none"
        stroke="#20D6C2"
        strokeWidth="2"
        strokeLinecap="round"
        className="drift-path"
      />
      <circle cx="20" cy="36" r="2.8" fill="#67E8F9" className="drift-node drift-node--1" />
      <circle cx="62" cy="30" r="2.8" fill="#20D6C2" className="drift-node drift-node--2" />
      <circle cx="104" cy="20" r="2.8" fill="#F59E0B" className="drift-node drift-node--3" />
      <circle cx="150" cy="28" r="2.8" fill="#67E8F9" className="drift-node drift-node--4" />
      <text
        x="90"
        y="61"
        textAnchor="middle"
        fill="#7C92AA"
        fontSize="7.5"
        letterSpacing="0.5"
      >
        RANDOM FLUCTUATION
      </text>
    </>
  )
}

function SelectionVisual() {
  return (
    <>
      <line
        x1="18"
        y1="50"
        x2="162"
        y2="50"
        stroke="#224166"
        strokeWidth="1"
      />
      <rect
        x="30"
        y="38"
        width="16"
        height="12"
        rx="3"
        fill="#1D5B61"
        className="selection-bar selection-bar--1"
      />
      <rect
        x="54"
        y="32"
        width="16"
        height="18"
        rx="3"
        fill="#1A726F"
        className="selection-bar selection-bar--2"
      />
      <rect
        x="78"
        y="24"
        width="16"
        height="26"
        rx="3"
        fill="#1A9187"
        className="selection-bar selection-bar--3"
      />
      <rect
        x="102"
        y="14"
        width="16"
        height="36"
        rx="3"
        fill="#20D6C2"
        className="selection-bar selection-bar--4"
      />
      <path
        d="M146 42V17m0 0-6 7m6-7 6 7"
        fill="none"
        stroke="#F59E0B"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        className="selection-arrow"
      />
      <circle cx="146" cy="13" r="3.2" fill="#F59E0B" className="selection-marker" />
      <text
        x="90"
        y="61"
        textAnchor="middle"
        fill="#7C92AA"
        fontSize="7.5"
        letterSpacing="0.5"
      >
        FITNESS ADVANTAGE
      </text>
    </>
  )
}

function MutationVisual() {
  return (
    <>
      <g fill="#3C7E8B">
        <circle cx="40" cy="28" r="3.2" className="mutation-cell mutation-cell--1" />
        <circle cx="56" cy="20" r="2.8" className="mutation-cell mutation-cell--2" />
        <circle cx="62" cy="38" r="3.4" className="mutation-cell mutation-cell--3" />
        <circle cx="78" cy="27" r="2.8" className="mutation-cell mutation-cell--4" />
        <circle cx="94" cy="20" r="3.1" className="mutation-cell mutation-cell--5" />
        <circle cx="96" cy="42" r="2.7" className="mutation-cell mutation-cell--6" />
        <circle cx="112" cy="31" r="3.2" className="mutation-cell mutation-cell--7" />
        <circle cx="146" cy="24" r="2.8" className="mutation-cell mutation-cell--8" />
        <circle cx="150" cy="42" r="3.1" className="mutation-cell mutation-cell--9" />
      </g>
      <circle cx="128" cy="31" r="13" fill="#F59E0B" opacity="0.12" className="mutation-halo" />
      <circle cx="128" cy="31" r="4.2" fill="#F59E0B" className="mutation-spark" />
      <path
        d="M128 17v-3m0 29v3m-14-14h-3m29 0h3"
        stroke="#F59E0B"
        strokeWidth="1.4"
        strokeLinecap="round"
        className="mutation-rays"
      />
      <text
        x="90"
        y="61"
        textAnchor="middle"
        fill="#7C92AA"
        fontSize="7.5"
        letterSpacing="0.5"
      >
        NEW VARIANT
      </text>
    </>
  )
}

function MigrationVisual() {
  return (
    <>
      <g fill="#F59E0B">
        <circle cx="27" cy="24" r="3" />
        <circle cx="39" cy="34" r="3.4" />
        <circle cx="28" cy="43" r="2.6" />
      </g>
      <g fill="#3C7E8B">
        <circle cx="132" cy="23" r="2.8" />
        <circle cx="146" cy="32" r="3.4" />
        <circle cx="158" cy="22" r="2.7" />
        <circle cx="135" cy="43" r="2.9" />
        <circle cx="154" cy="45" r="2.6" />
        <circle cx="118" cy="34" r="2.6" />
      </g>
      <path
        d="M54 33c16-14 30-14 47 0"
        fill="none"
        stroke="#8B6A2B"
        strokeWidth="1.4"
        strokeDasharray="3 4"
        className="migration-route"
      />
      <path
        d="m95 27 7 6-7 6"
        fill="none"
        stroke="#F59E0B"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
        className="migration-arrow"
      />
      <circle cx="58" cy="27" r="2.8" fill="#F59E0B" className="migration-particle migration-particle--1" />
      <circle cx="72" cy="37" r="2.4" fill="#F59E0B" className="migration-particle migration-particle--2" />
      <text
        x="90"
        y="61"
        textAnchor="middle"
        fill="#7C92AA"
        fontSize="7.5"
        letterSpacing="0.5"
      >
        EXTERNAL GENE FLOW
      </text>
    </>
  )
}
