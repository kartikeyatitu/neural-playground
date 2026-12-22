import type { SVGProps } from "react";

export type IconProps = SVGProps<SVGSVGElement>;

/** Shared defaults: decorative, inherits text colour, 20px unless overridden. */
function Icon({ children, ...props }: IconProps) {
  return (
    <svg
      width={20}
      height={20}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...props}
    >
      {children}
    </svg>
  );
}

/** Brand mark and Self-Attention glyph: half brain, half circuit. */
export function BrainCircuitIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M12 4.5a3 3 0 0 0-5.6-1.2A3 3 0 0 0 3.6 7a3.2 3.2 0 0 0 .2 5.5 3.2 3.2 0 0 0 1.7 5.4A3 3 0 0 0 12 19.5z" />
      <path d="M12 4.5v15M7.2 9.4a2.6 2.6 0 0 1 2.4 2.6M7.6 15.2a2.4 2.4 0 0 0 2.2-1.4" />
      <path d="M12 8h3l2-2M12 12h5.5M12 16h3l2 2" />
      <circle cx="18" cy="5" r="1.25" />
      <circle cx="19" cy="12" r="1.25" />
      <circle cx="18" cy="19" r="1.25" />
    </Icon>
  );
}

/** Tokenization: text becoming discrete symbols. */
export function BinaryIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <rect x="3.5" y="3" width="5" height="7.5" rx="2.5" />
      <path d="M15 4.5 17 3v7.5M15 10.5h4" />
      <path d="M5 14.5 7 13v7.5M5 20.5h4" />
      <rect x="14.5" y="13" width="5" height="7.5" rx="2.5" />
    </Icon>
  );
}

/** Embeddings: points related in a vector space. */
export function NodesIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="5" r="2.25" />
      <circle cx="5.5" cy="18.5" r="2.25" />
      <circle cx="18.5" cy="18.5" r="2.25" />
      <path d="M12 7.25v4.25M12 11.5l-5.2 5.1M12 11.5l5.2 5.1" />
    </Icon>
  );
}

/** Transformers: stacked building blocks. */
export function BlocksIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <rect x="3.5" y="12.5" width="8" height="8" rx="1.5" />
      <rect x="12.5" y="12.5" width="8" height="8" rx="1.5" />
      <rect x="3.5" y="3.5" width="8" height="8" rx="1.5" />
      <rect x="14" y="2.5" width="7" height="7" rx="1.5" transform="rotate(12 17.5 6)" />
    </Icon>
  );
}

export function DashboardIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="13.5" width="7" height="7" rx="1.5" />
    </Icon>
  );
}

export function BookIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5z" />
      <path d="M4 20.5A2.5 2.5 0 0 0 6.5 23H20v-5" />
    </Icon>
  );
}

export function FlaskIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M9 3h6M10 3v6.5L4.8 18.4A1.75 1.75 0 0 0 6.3 21h11.4a1.75 1.75 0 0 0 1.5-2.6L14 9.5V3" />
      <path d="M7.5 15h9" />
    </Icon>
  );
}

export function CodeIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="m8 7-5 5 5 5M16 7l5 5-5 5M13.5 4l-3 16" />
    </Icon>
  );
}

export function MenuIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M4 6h16M4 12h16M4 18h16" />
    </Icon>
  );
}

export function CloseIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M6 6l12 12M18 6 6 18" />
    </Icon>
  );
}

export function SearchIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="11" cy="11" r="6.5" />
      <path d="m20 20-4.2-4.2" />
    </Icon>
  );
}

export function BellIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M6 9a6 6 0 1 1 12 0c0 6 2.5 7.5 2.5 7.5h-17S6 15 6 9" />
      <path d="M10.3 20a1.9 1.9 0 0 0 3.4 0" />
    </Icon>
  );
}

export function InfoIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5.5M12 7.75v.01" />
    </Icon>
  );
}

export function UserIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="8.5" r="3.75" />
      <path d="M4.5 20.5a7.5 7.5 0 0 1 15 0" />
    </Icon>
  );
}

export function ChevronRightIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="m9 6 6 6-6 6" />
    </Icon>
  );
}
