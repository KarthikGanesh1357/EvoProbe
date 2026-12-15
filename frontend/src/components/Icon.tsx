import type { SVGProps } from 'react'

export type IconName =
  | 'tune'
  | 'monitoring'
  | 'science'
  | 'casino'
  | 'play'
  | 'warning'
  | 'factCheck'
  | 'terminal'
  | 'edit'
  | 'refresh'
  | 'arrowRight'
  | 'spark'
  | 'history'
  | 'plus'
  | 'trash'
  | 'maximize'
  | 'minimize'

interface IconProps extends Omit<SVGProps<SVGSVGElement>, 'name'> {
  name: IconName
}

export function Icon({ name, ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...props}
    >
      {name === 'tune' && (
        <>
          <path d="M4 7h7M15 7h5M4 17h3M11 17h9" />
          <circle cx="13" cy="7" r="2" />
          <circle cx="9" cy="17" r="2" />
        </>
      )}
      {name === 'monitoring' && (
        <>
          <path d="M3 19V5M3 19h18" />
          <path d="m6 15 4-5 3 3 5-7" />
          <circle cx="18" cy="6" r="1.4" fill="currentColor" stroke="none" />
        </>
      )}
      {name === 'science' && (
        <>
          <path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3" />
          <path d="M7.5 15h9" />
        </>
      )}
      {name === 'casino' && (
        <>
          <rect x="4" y="4" width="16" height="16" rx="3" />
          <circle cx="9" cy="9" r="1" fill="currentColor" stroke="none" />
          <circle cx="15" cy="9" r="1" fill="currentColor" stroke="none" />
          <circle cx="12" cy="12" r="1" fill="currentColor" stroke="none" />
          <circle cx="9" cy="15" r="1" fill="currentColor" stroke="none" />
          <circle cx="15" cy="15" r="1" fill="currentColor" stroke="none" />
        </>
      )}
      {name === 'play' && (
        <path d="m8 5 11 7-11 7V5Z" fill="currentColor" stroke="none" />
      )}
      {name === 'warning' && (
        <>
          <path d="M12 3 2.5 20h19L12 3Z" />
          <path d="M12 9v5M12 17.5v.1" />
        </>
      )}
      {name === 'factCheck' && (
        <>
          <path d="M5 4h14v16H5z" />
          <path d="m8 12 2.5 2.5L16 8.5" />
        </>
      )}
      {name === 'terminal' && (
        <>
          <rect x="3" y="4" width="18" height="16" rx="2" />
          <path d="m7 9 3 3-3 3M13 15h4" />
        </>
      )}
      {name === 'edit' && (
        <>
          <path d="m4 20 4.5-1 10-10a2.1 2.1 0 0 0-3-3l-10 10L4 20Z" />
          <path d="m13.5 8.5 2 2" />
        </>
      )}
      {name === 'refresh' && (
        <>
          <path d="M20 11a8 8 0 0 0-14.8-4L4 9" />
          <path d="M4 4v5h5M4 13a8 8 0 0 0 14.8 4L20 15" />
          <path d="M20 20v-5h-5" />
        </>
      )}
      {name === 'arrowRight' && <path d="M5 12h14M14 7l5 5-5 5" />}
      {name === 'spark' && (
        <path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M18 6l-2.5 2.5M8.5 15.5 6 18" />
      )}
      {name === 'history' && (
        <>
          <path d="M3 12a9 9 0 1 0 2.6-6.4L3 8" />
          <path d="M3 3v5h5" />
          <path d="M12 7v5l3 2" />
        </>
      )}
      {name === 'plus' && <path d="M12 5v14M5 12h14" />}
      {name === 'trash' && (
        <>
          <path d="M4 7h16" />
          <path d="M10 11v6M14 11v6" />
          <path d="M6 7l1 13h10l1-13" />
          <path d="M9 7V4h6v3" />
        </>
      )}
      {name === 'maximize' && (
        <path d="M9 4H4v5M15 4h5v5M9 20H4v-5M15 20h5v-5" />
      )}
      {name === 'minimize' && (
        <path d="M4 9h5V4M20 9h-5V4M4 15h5v5M20 15h-5v5" />
      )}
    </svg>
  )
}
