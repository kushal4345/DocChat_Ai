interface BrandMarkProps {
  size?: 'sm' | 'md' | 'lg';
  showWordmark?: boolean;
  inverted?: boolean;
}

export function BrandMark({
  size = 'md',
  showWordmark = true,
  inverted = false,
}: BrandMarkProps) {
  const boxClass =
    size === 'sm' ? 'w-8 h-8 rounded-lg' : size === 'lg' ? 'w-11 h-11 rounded-xl' : 'w-9 h-9 rounded-xl';
  const svgClass = size === 'sm' ? 'w-4 h-4' : size === 'lg' ? 'w-6 h-6' : 'w-5 h-5';

  return (
    <div className="inline-flex items-center gap-2.5 select-none">
      <div
        className={`${boxClass} flex items-center justify-center shrink-0`}
        style={{
          backgroundColor: inverted ? '#132035' : '#0F172A',
          border: '1px solid rgba(20, 184, 166, 0.35)',
          boxShadow: '0 2px 8px rgba(15, 23, 42, 0.18)',
        }}
      >
        <svg viewBox="0 0 36 36" className={svgClass} fill="none" aria-hidden="true">
          <path
            d="M8.5 7.5H19C24.8 7.5 28.5 11.8 28.5 18C28.5 24.2 24.8 28.5 19 28.5H8.5V7.5Z"
            stroke="#F8FAFC"
            strokeWidth="2.5"
            strokeLinejoin="round"
          />
          <path d="M14.5 12.5V23.5" stroke="#14B8A6" strokeWidth="2.5" strokeLinecap="round" />
          <circle cx="21.5" cy="18" r="2.7" fill="#14B8A6" />
        </svg>
      </div>

      {showWordmark && (
        <span
          className="font-display font-bold tracking-tight text-[17px]"
          style={{ color: inverted ? '#F8FAFC' : 'var(--ink-primary)' }}
        >
          DocChat<span style={{ color: '#14B8A6' }}>.ai</span>
        </span>
      )}
    </div>
  );
}
