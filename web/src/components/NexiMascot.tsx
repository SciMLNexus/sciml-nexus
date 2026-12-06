import React from "react";

export type NexiMood = "happy" | "thinking" | "oops" | "sleepy";

interface NexiProps {
  mood?: NexiMood;
  size?: number;
  label?: string;
}

export const NexiMascot: React.FC<NexiProps> = ({ mood = "happy", size = 56, label }) => {
  const cheekColor = mood === "oops" ? "#FF8A9B" : "#FFB39A";
  const bodyColor = mood === "oops" ? "#FFE7EC" : mood === "thinking" ? "#ECE9FF" : "#EFEAFF";
  const strokeColor = "#8B7CFF";

  return (
    <div className="inline-flex items-center gap-3">
      <svg
        width={size}
        height={size}
        viewBox="0 0 64 64"
        role="img"
        aria-label={label ?? `Nexi mascot feeling ${mood}`}
        className="nexi-float shrink-0"
      >
        <path
          d="M12 36 C10 20, 20 10, 32 10 C45 10, 54 20, 52 36 C51 49, 44 54, 32 54 C20 54, 13 49, 12 36 Z"
          fill={bodyColor}
          stroke={strokeColor}
          strokeWidth="2.5"
        />
        {/* Little antenna / physics spark */}
        <line x1="32" y1="10" x2="32" y2="5" stroke={strokeColor} strokeWidth="2.5" strokeLinecap="round" />
        <circle cx="32" cy="4" r="2.5" fill="#6BCB9B" />

        {/* Cheeks */}
        <circle cx="20" cy="36" r="3" fill={cheekColor} opacity="0.7" />
        <circle cx="44" cy="36" r="3" fill={cheekColor} opacity="0.7" />

        {/* Eyes & Mouth by mood */}
        {mood === "happy" && (
          <>
            <circle cx="24" cy="30" r="2.6" fill="#2B2833" />
            <circle cx="40" cy="30" r="2.6" fill="#2B2833" />
            <path d="M27 37 Q32 42 37 37" fill="none" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
          </>
        )}
        {mood === "thinking" && (
          <>
            <circle cx="24" cy="29" r="2.4" fill="#2B2833" />
            <path d="M37 29 L43 29" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
            <circle cx="34" cy="38" r="2" fill="#2B2833" />
          </>
        )}
        {mood === "oops" && (
          <>
            <path d="M21 27 L27 33 M27 27 L21 33" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
            <path d="M37 27 L43 33 M43 27 L37 33" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
            <path d="M27 40 Q32 36 37 40" fill="none" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
          </>
        )}
        {mood === "sleepy" && (
          <>
            <path d="M21 31 Q24 34 27 31" fill="none" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
            <path d="M37 31 Q40 34 43 31" fill="none" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
            <line x1="29" y1="39" x2="35" y2="39" stroke="#2B2833" strokeWidth="2.2" strokeLinecap="round" />
          </>
        )}
      </svg>
      {label && <span className="text-sm font-medium text-[var(--text-muted)]">{label}</span>}
    </div>
  );
};
