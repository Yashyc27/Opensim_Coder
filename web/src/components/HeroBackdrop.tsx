export function HeroBackdrop() {
  return (
    <svg
      className="hero-parallax-art"
      data-gsap="parallax"
      viewBox="0 0 1200 420"
      fill="none"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
    >
      <defs>
        <radialGradient id="apple-orb-blue" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#93C5FD" stopOpacity="0.34" />
          <stop offset="100%" stopColor="#93C5FD" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="apple-orb-teal" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#67E8F9" stopOpacity="0.32" />
          <stop offset="100%" stopColor="#67E8F9" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="apple-orb-warm" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#FDBA74" stopOpacity="0.24" />
          <stop offset="100%" stopColor="#FDBA74" stopOpacity="0" />
        </radialGradient>
      </defs>
      <circle cx="210" cy="80" r="240" fill="url(#apple-orb-blue)" />
      <circle cx="980" cy="90" r="250" fill="url(#apple-orb-teal)" />
      <circle cx="620" cy="340" r="210" fill="url(#apple-orb-warm)" />
      <circle cx="960" cy="110" r="145" stroke="#BAE6FD" strokeWidth="1" opacity="0.65" />
      <circle cx="220" cy="120" r="165" stroke="#DBEAFE" strokeWidth="1" opacity="0.7" />
    </svg>
  );
}
