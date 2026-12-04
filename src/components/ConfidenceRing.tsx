"use client";

import React from "react";

interface ConfidenceRingProps {
  percentage: number;
  color: string;
}

export function ConfidenceRing({ percentage, color }: ConfidenceRingProps) {
  const radius = 42;
  const stroke = 8;
  const normalizedRadius = radius - stroke / 2;
  const circumference = normalizedRadius * 2 * Math.PI;
  const clamped = Math.max(0, Math.min(100, percentage));
  const strokeDashoffset = circumference - (clamped / 100) * circumference;

  return (
    <div className="relative inline-flex items-center justify-center">
      <svg height={radius * 2} width={radius * 2} className="-rotate-90">
        <circle
          stroke="#F1F5F9"
          fill="transparent"
          strokeWidth={stroke}
          r={normalizedRadius}
          cx={radius}
          cy={radius}
        />
        <circle
          stroke={color}
          fill="transparent"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${circumference} ${circumference}`}
          style={{
            strokeDashoffset,
            transition: "stroke-dashoffset 500ms cubic-bezier(0.22, 1, 0.36, 1)",
          }}
          r={normalizedRadius}
          cx={radius}
          cy={radius}
        />
      </svg>
      <div className="absolute flex flex-col items-center justify-center text-center">
        <span className="font-mono text-base font-bold tracking-tight text-[#111827] tabular-nums">
          {Math.round(clamped)}%
        </span>
        <span className="text-[9px] font-medium uppercase tracking-wider text-[#6B7280]">
          Score
        </span>
      </div>
    </div>
  );
}
