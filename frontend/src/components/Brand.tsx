export function Brand({ className = '' }: { className?: string }) {
  return (
    <div className={`brand ${className}`.trim()}>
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
  )
}
