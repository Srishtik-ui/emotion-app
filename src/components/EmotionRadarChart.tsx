"use client";

import React from "react";
import type { EmotionProbability } from "@/lib/emotion-engine";
import { EMOTION_THEMES } from "@/lib/emotion-meta";

interface EmotionRadarChartProps {
  probabilities: EmotionProbability[];
  accentColor: string;
}

const ORDER = ["joy", "love", "surprise", "fear", "sadness", "anger"] as const;

export function EmotionRadarChart({
  probabilities,
  accentColor,
}: EmotionRadarChartProps) {
  const size = 240;
  const center = size / 2;
  const maxRadius = 82;

  const probMap = new Map(probabilities.map((p) => [p.emotion, p.probability]));

  const getPoint = (index: number, ratio: number) => {
    const angle = (Math.PI * 2 * index) / ORDER.length - Math.PI / 2;
    const r = ratio * maxRadius;
    return {
      x: center + r * Math.cos(angle),
      y: center + r * Math.sin(angle),
    };
  };

  const rings = [0.25, 0.5, 0.75, 1];

  const dataPoints = ORDER.map((emotion, idx) => {
    const p = probMap.get(emotion) ?? 0;
    const visualRatio = Math.max(0.06, Math.min(1, p));
    return getPoint(idx, visualRatio);
  });

  const polygonPoints = dataPoints.map((pt) => `${pt.x},${pt.y}`).join(" ");

  return (
    <div className="flex items-center justify-center">
      <svg
        viewBox={`0 0 ${size} ${size}`}
        className="h-[220px] w-[220px] overflow-visible"
        role="img"
        aria-label="Six-axis emotion probability radar chart"
      >
        {rings.map((ring) => {
          const pts = ORDER.map((_, idx) => getPoint(idx, ring))
            .map((p) => `${p.x},${p.y}`)
            .join(" ");
          return (
            <polygon
              key={ring}
              points={pts}
              fill="none"
              stroke="#E5E7EB"
              strokeWidth="1"
            />
          );
        })}

        {ORDER.map((emotion, idx) => {
          const outer = getPoint(idx, 1);
          const labelPt = getPoint(idx, 1.25);
          const theme = EMOTION_THEMES[emotion];
          const pct = Math.round((probMap.get(emotion) ?? 0) * 100);

          return (
            <g key={emotion}>
              <line
                x1={center}
                y1={center}
                x2={outer.x}
                y2={outer.y}
                stroke="#E5E7EB"
                strokeWidth="1"
              />
              <text
                x={labelPt.x}
                y={labelPt.y}
                textAnchor="middle"
                dominantBaseline="middle"
                className="fill-[#374151] text-[10.5px] font-medium"
              >
                {theme.label}
              </text>
              <text
                x={labelPt.x}
                y={labelPt.y + 12}
                textAnchor="middle"
                dominantBaseline="middle"
                className="fill-[#6B7280] font-mono text-[9px] tabular-nums"
              >
                {pct}%
              </text>
            </g>
          );
        })}

        <polygon
          points={polygonPoints}
          fill={accentColor}
          fillOpacity="0.14"
          stroke={accentColor}
          strokeWidth="2"
          strokeLinejoin="round"
          className="transition-all duration-500 ease-out"
        />

        {dataPoints.map((pt, idx) => (
          <circle
            key={ORDER[idx]}
            cx={pt.x}
            cy={pt.y}
            r="3.5"
            fill={accentColor}
            stroke="#FFFFFF"
            strokeWidth="1.5"
            className="transition-all duration-500 ease-out"
          />
        ))}
      </svg>
    </div>
  );
}
