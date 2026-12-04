"use client";

import React, { useState, useMemo } from "react";
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  Check,
  Code2,
  Copy,
  History,
  Layers,
  Moon,
  Sparkles,
  Sun,
  Trash2,
  Zap,
} from "lucide-react";
import type { EmotionPredictionResult } from "@/lib/emotion-engine";
import { EMOTION_THEMES, SAMPLE_PROMPTS } from "@/lib/emotion-meta";
import { ConfidenceRing } from "./ConfidenceRing";
import { EmotionRadarChart } from "./EmotionRadarChart";

interface HistoryEntry extends EmotionPredictionResult {
  id: string;
  timestamp: string;
}

type ActiveTab = "analyzer" | "batch" | "telemetry";

const INITIAL_RESULT: EmotionPredictionResult = {
  text: "I am so happy and excited about launching this new project today!",
  prediction: "joy",
  confidence: 96.42,
  probabilities: [
    { emotion: "joy", probability: 0.9642, percentage: 96.42 },
    { emotion: "love", probability: 0.0151, percentage: 1.51 },
    { emotion: "surprise", probability: 0.0098, percentage: 0.98 },
    { emotion: "sadness", probability: 0.0049, percentage: 0.49 },
    { emotion: "anger", probability: 0.0036, percentage: 0.36 },
    { emotion: "fear", probability: 0.0024, percentage: 0.24 },
  ],
  topDrivers: [
    { term: "excited", weight: 1.842 },
    { term: "happy", weight: 1.621 },
    { term: "happy and", weight: 0.412 },
  ],
  matchedTermsCount: 11,
  tokenCount: 12,
  latencyMs: 1.2,
};

function MiniSparkline({ color, points }: { color: string; points: number[] }) {
  const w = 64;
  const h = 24;
  const min = Math.min(...points);
  const max = Math.max(...points);
  const range = max - min || 1;
  const coords = points
    .map((p, i) => {
      const x = (i / (points.length - 1)) * w;
      const y = h - ((p - min) / range) * (h - 4) - 2;
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <svg width={w} height={h} className="overflow-visible">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={coords}
      />
    </svg>
  );
}

export function EmotionDashboard() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("analyzer");
  const [isDark, setIsDark] = useState(false);
  const [inputText, setInputText] = useState(INITIAL_RESULT.text);
  const [result, setResult] = useState<EmotionPredictionResult>(INITIAL_RESULT);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([
    {
      ...INITIAL_RESULT,
      id: "init-1",
      timestamp: "Just now",
    },
  ]);

  const [batchInput, setBatchInput] = useState(
    [
      "I am so happy and excited about launching this new project today!",
      "This constant delay makes me so angry and frustrated.",
      "I feel really sad and lonely after saying goodbye.",
      "Whoa, I never expected such an amazing surprise!",
    ].join("\n")
  );
  const [batchResults, setBatchResults] = useState<EmotionPredictionResult[]>([]);
  const [isBatchRunning, setIsBatchRunning] = useState(false);
  const [copiedCode, setCopiedCode] = useState(false);

  const theme = EMOTION_THEMES[result.prediction];
  const runnerUp = result.probabilities[1];

  // Polarity breakdown (Positive = Joy + Love, Surprise = Neutral/Arousal, Negative = Anger + Sadness + Fear)
  const polarity = useMemo(() => {
    const map = new Map(result.probabilities.map((p) => [p.emotion, p.percentage]));
    const positive = Number(((map.get("joy") ?? 0) + (map.get("love") ?? 0)).toFixed(1));
    const neutral = Number((map.get("surprise") ?? 0).toFixed(1));
    const negative = Number(
      ((map.get("anger") ?? 0) + (map.get("sadness") ?? 0) + (map.get("fear") ?? 0)).toFixed(1)
    );
    return { positive, neutral, negative };
  }, [result.probabilities]);

  const kpis = useMemo(() => {
    const count = history.length;
    const avgConf =
      count > 0
        ? history.reduce((acc, item) => acc + item.confidence, 0) / count
        : 0;
    const avgLatency =
      count > 0
        ? history.reduce((acc, item) => acc + item.latencyMs, 0) / count
        : 0;

    const counts: Record<string, number> = {};
    for (const h of history) {
      counts[h.prediction] = (counts[h.prediction] ?? 0) + 1;
    }
    const dominant =
      Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0] ??
      result.prediction;

    return {
      count,
      avgConf: avgConf.toFixed(1),
      avgLatency: avgLatency.toFixed(2),
      dominant:
        EMOTION_THEMES[dominant as keyof typeof EMOTION_THEMES]?.label ?? "Joy",
    };
  }, [history, result.prediction]);

  // Highlight trigger words in the analyzed sentence
  const highlightedTokens = useMemo(() => {
    const driverWords = new Set(
      result.topDrivers.flatMap((d) => d.term.toLowerCase().split(" "))
    );
    return result.text.split(/(\s+)/).map((part, i) => {
      const clean = part.toLowerCase().replace(/[^\p{L}\p{N}_]/gu, "");
      const isTrigger = clean.length >= 2 && driverWords.has(clean);
      return { part, isTrigger, key: `${i}-${part}` };
    });
  }, [result.text, result.topDrivers]);

  async function analyzeText(textToAnalyze: string) {
    const trimmed = textToAnalyze.trim();
    if (!trimmed) {
      setError("Please enter a sentence or phrase to analyze.");
      return;
    }

    setError(null);
    setIsAnalyzing(true);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: trimmed }),
      });

      const data = await res.json();
      if (!res.ok) {
        setError(data?.error ?? "Failed to analyze text.");
        return;
      }

      const prediction = data as EmotionPredictionResult;
      setResult(prediction);

      const entry: HistoryEntry = {
        ...prediction,
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
      };
      setHistory((prev) => [entry, ...prev].slice(0, 20));
    } catch {
      setError("Network error while contacting /api/predict.");
    } finally {
      setIsAnalyzing(false);
    }
  }

  async function runBatchAnalysis() {
    const lines = batchInput
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean)
      .slice(0, 25);

    if (lines.length === 0) return;

    setIsBatchRunning(true);
    try {
      const responses = await Promise.all(
        lines.map(async (line) => {
          const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: line }),
          });
          return (await res.json()) as EmotionPredictionResult;
        })
      );
      setBatchResults(responses);
    } finally {
      setIsBatchRunning(false);
    }
  }

  function handleCopyCurl() {
    const snippet = `curl -X POST https://your-app.vercel.app/api/predict \\\n  -H "Content-Type: application/json" \\\n  -d '{"text": "I am so excited about this launch!"}'`;
    navigator.clipboard.writeText(snippet);
    setCopiedCode(true);
    setTimeout(() => setCopiedCode(false), 1800);
  }

  const surfaceCard = isDark
    ? "border-white/[0.08] bg-[#141821] text-slate-100"
    : "border-[#E2E8F0] bg-white text-[#111827] shadow-[0_1px_3px_rgba(15,23,42,0.05)]";

  const mutedText = isDark ? "text-slate-400" : "text-[#64748B]";
  const innerBox = isDark
    ? "border-white/[0.07] bg-[#0D1017]"
    : "border-[#E2E8F0] bg-[#F8FAFC]";

  return (
    <div
      className={`flex min-h-screen transition-colors duration-200 ${
        isDark ? "bg-[#0B0E14] text-slate-100" : "bg-[#EEF2F6] text-[#111827]"
      }`}
    >
      {/* Left Navigation Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col justify-between bg-[#0F1115] p-5 text-white lg:flex">
        <div>
          <div className="flex items-center gap-3 px-2 py-1.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-white text-[#0F1115] shadow-sm">
              <Activity className="h-4 w-4 stroke-[2.5]" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-white">
                EmotiSense
              </div>
              <div className="text-[11px] text-zinc-400">
                Sentiment Workspace
              </div>
            </div>
          </div>

          <div className="mt-8 px-2.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Workspace
          </div>
          <nav className="mt-2.5 space-y-1">
            <button
              onClick={() => setActiveTab("analyzer")}
              className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-[13px] font-medium transition ${
                activeTab === "analyzer"
                  ? "bg-white text-[#111827] shadow-sm"
                  : "text-zinc-400 hover:bg-white/[0.06] hover:text-white"
              }`}
            >
              <Sparkles className="h-4 w-4" />
              Overview
            </button>
            <button
              onClick={() => setActiveTab("batch")}
              className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-[13px] font-medium transition ${
                activeTab === "batch"
                  ? "bg-white text-[#111827] shadow-sm"
                  : "text-zinc-400 hover:bg-white/[0.06] hover:text-white"
              }`}
            >
              <Layers className="h-4 w-4" />
              Batch Processor
            </button>
            <button
              onClick={() => setActiveTab("telemetry")}
              className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-[13px] font-medium transition ${
                activeTab === "telemetry"
                  ? "bg-white text-[#111827] shadow-sm"
                  : "text-zinc-400 hover:bg-white/[0.06] hover:text-white"
              }`}
            >
              <Code2 className="h-4 w-4" />
              Model &amp; API
            </button>
          </nav>

          {/* Mini Emotion Legend in Sidebar */}
          <div className="mt-8 px-2.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Emotion Classes
          </div>
          <div className="mt-2.5 grid grid-cols-2 gap-1.5 px-1">
            {(Object.keys(EMOTION_THEMES) as Array<keyof typeof EMOTION_THEMES>).map(
              (key) => (
                <div
                  key={key}
                  className="flex items-center gap-2 rounded-lg bg-white/[0.04] px-2.5 py-1.5 text-[11px] text-zinc-300"
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: EMOTION_THEMES[key].color }}
                  />
                  {EMOTION_THEMES[key].label}
                </div>
              )
            )}
          </div>
        </div>

        <div className="space-y-2.5">
          <div className="rounded-xl border border-white/10 bg-white/[0.04] p-3.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium text-zinc-400">
                Inference API
              </span>
              <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-emerald-400">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                Ready
              </span>
            </div>
            <p className="mt-1.5 text-xs font-medium text-zinc-200">
              TF-IDF + LogisticRegression
            </p>
            <p className="mt-0.5 font-mono text-[10px] text-zinc-500">
              10,000 features • 6 classes
            </p>
          </div>

          <a
            href="https://github.com/Srishtik-ui/emotion-app"
            target="_blank"
            rel="noreferrer"
            className="flex items-center justify-between rounded-xl border border-white/10 px-3.5 py-2.5 text-xs font-medium text-zinc-300 transition hover:bg-white/[0.06] hover:text-white"
          >
            <span>Srishtik-ui/emotion-app</span>
            <ArrowUpRight className="h-3.5 w-3.5 text-zinc-400" />
          </a>
        </div>
      </aside>

      {/* Main Workspace */}
      <main className="flex-1 overflow-y-auto">
        {/* Top Header */}
        <header
          className={`sticky top-0 z-20 flex flex-wrap items-center justify-between gap-4 border-b px-5 py-3.5 backdrop-blur-md lg:px-8 ${
            isDark
              ? "border-white/[0.08] bg-[#0B0E14]/90"
              : "border-[#E2E8F0] bg-white/90"
          }`}
        >
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#0F1115] text-white lg:hidden">
              <Activity className="h-4 w-4" />
            </div>
            <div>
              <div className={`flex items-center gap-1.5 text-xs ${mutedText}`}>
                <span>Workspace</span>
                <span>/</span>
                <span
                  className={`font-medium ${
                    isDark ? "text-white" : "text-[#111827]"
                  }`}
                >
                  Emotion Intelligence
                </span>
              </div>
              <h1 className="text-base font-bold tracking-tight">
                Sentiment &amp; Emotion Analytics
              </h1>
            </div>
          </div>

          {/* Mobile Tab Switcher */}
          <div
            className={`flex items-center gap-1 rounded-lg p-1 lg:hidden ${
              isDark ? "bg-white/[0.06]" : "bg-[#F1F5F9]"
            }`}
          >
            {(["analyzer", "batch", "telemetry"] as const).map((tab) => (
              <button
                key={tab}
                onClick={() => setActiveTab(tab)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition ${
                  activeTab === tab
                    ? isDark
                      ? "bg-white text-[#111827]"
                      : "bg-white text-[#111827] shadow-sm"
                    : mutedText
                }`}
              >
                {tab}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2.5">
            <span
              className={`hidden items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono text-[11px] font-medium tabular-nums sm:inline-flex ${
                isDark
                  ? "border-white/10 bg-white/[0.04] text-slate-300"
                  : "border-[#E2E8F0] bg-[#F8FAFC] text-[#334155]"
              }`}
            >
              <Zap className="h-3.5 w-3.5 text-[#10B981]" />
              {result.latencyMs} ms
            </span>

            <button
              type="button"
              onClick={() => setIsDark((d) => !d)}
              title="Toggle Light / Dark theme"
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                isDark
                  ? "border-white/10 bg-white/[0.06] text-slate-200 hover:bg-white/10"
                  : "border-[#E2E8F0] bg-[#F8FAFC] text-[#334155] hover:bg-[#F1F5F9]"
              }`}
            >
              {isDark ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-amber-400" />
                  Light
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-slate-600" />
                  Dark
                </>
              )}
            </button>
          </div>
        </header>

        <div className="mx-auto max-w-7xl space-y-5 p-5 lg:p-8">
          {/* Unified KPI Strip with Mini Sparklines */}
          <section
            className={`grid grid-cols-2 divide-y overflow-hidden rounded-2xl border lg:grid-cols-4 lg:divide-x lg:divide-y-0 ${
              isDark
                ? "divide-white/[0.07] border-white/[0.08] bg-[#141821]"
                : "divide-[#E2E8F0] border-[#E2E8F0] bg-white shadow-[0_1px_3px_rgba(15,23,42,0.05)]"
            }`}
          >
            <div className="flex items-end justify-between p-5">
              <div>
                <div className={`text-xs font-medium ${mutedText}`}>
                  Session Analyses
                </div>
                <div className="mt-2 font-mono text-2xl font-bold tracking-tight tabular-nums">
                  {kpis.count}
                </div>
                <div className={`mt-1 text-[11px] ${mutedText}`}>
                  Requests processed
                </div>
              </div>
              <MiniSparkline color="#6366F1" points={[2, 4, 3, 6, 5, 8]} />
            </div>

            <div className="flex items-end justify-between p-5">
              <div>
                <div className={`text-xs font-medium ${mutedText}`}>
                  Dominant Mood
                </div>
                <div className="mt-2 flex items-center gap-2 text-2xl font-bold tracking-tight">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: theme.color }}
                  />
                  {kpis.dominant}
                </div>
                <div className={`mt-1 text-[11px] ${mutedText}`}>
                  Most frequent class
                </div>
              </div>
              <MiniSparkline color={theme.color} points={[3, 5, 4, 7, 8, 9]} />
            </div>

            <div className="flex items-end justify-between p-5">
              <div>
                <div className={`text-xs font-medium ${mutedText}`}>
                  Avg Confidence
                </div>
                <div className="mt-2 font-mono text-2xl font-bold tracking-tight tabular-nums">
                  {kpis.avgConf}%
                </div>
                <div className={`mt-1 text-[11px] ${mutedText}`}>
                  Softmax certainty
                </div>
              </div>
              <MiniSparkline color="#10B981" points={[72, 78, 84, 80, 88, 92]} />
            </div>

            <div className="flex items-end justify-between p-5">
              <div>
                <div className={`text-xs font-medium ${mutedText}`}>
                  Avg Latency
                </div>
                <div className="mt-2 font-mono text-2xl font-bold tracking-tight tabular-nums">
                  {kpis.avgLatency} ms
                </div>
                <div className={`mt-1 text-[11px] ${mutedText}`}>
                  Serverless speed
                </div>
              </div>
              <MiniSparkline color="#0EA5E9" points={[4, 3, 2.5, 2, 1.8, 1.5]} />
            </div>
          </section>

          {activeTab === "analyzer" && (
            <>
              {/* Hero Row */}
              <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {/* Text Input Studio */}
                <div
                  className={`flex flex-col justify-between rounded-2xl border p-6 lg:col-span-7 ${surfaceCard}`}
                >
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h2 className="text-sm font-semibold">Text Input Studio</h2>
                        <p className={`text-xs ${mutedText}`}>
                          Type a sentence or choose a preset to run live NLP
                          emotion classification.
                        </p>
                      </div>
                      <span className={`font-mono text-[11px] tabular-nums ${mutedText}`}>
                        {inputText.length} / 5000
                      </span>
                    </div>

                    {/* Colored-Dot Sample Presets */}
                    <div className="mt-4 flex flex-wrap gap-2">
                      {SAMPLE_PROMPTS.map((sample) => {
                        const sTheme = EMOTION_THEMES[sample.emotion];
                        const isSelected = inputText.trim() === sample.text.trim();
                        return (
                          <button
                            key={sample.label}
                            type="button"
                            onClick={() => {
                              setInputText(sample.text);
                              analyzeText(sample.text);
                            }}
                            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                              isSelected
                                ? isDark
                                  ? "border-white/30 bg-white/10 text-white"
                                  : "border-[#111827] bg-[#111827] text-white"
                                : isDark
                                ? "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.08]"
                                : "border-[#E2E8F0] bg-[#F8FAFC] text-[#334155] hover:bg-[#F1F5F9]"
                            }`}
                          >
                            <span
                              className="h-2 w-2 rounded-full"
                              style={{ backgroundColor: sTheme.color }}
                            />
                            {sample.label}
                          </button>
                        );
                      })}
                    </div>

                    <textarea
                      value={inputText}
                      onChange={(e) => setInputText(e.target.value)}
                      onKeyDown={(e) => {
                        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                          analyzeText(inputText);
                        }
                      }}
                      rows={4}
                      placeholder="Type or paste a sentence to analyze..."
                      className={`mt-4 w-full resize-none rounded-xl border p-3.5 text-sm leading-relaxed focus:outline-none ${
                        isDark
                          ? "border-white/10 bg-[#0D1017] text-white placeholder:text-slate-600 focus:border-white/30"
                          : "border-[#E2E8F0] bg-[#F8FAFC] text-[#111827] placeholder:text-[#94A3B8] focus:border-[#111827] focus:bg-white"
                      }`}
                    />

                    {/* Inline Token Highlight Preview */}
                    <div className={`mt-3 rounded-xl border p-3 ${innerBox}`}>
                      <div className={`mb-1.5 text-[10px] font-semibold uppercase tracking-wider ${mutedText}`}>
                        Analyzed Token Highlight
                      </div>
                      <p className="text-xs leading-relaxed">
                        {highlightedTokens.map((tok) =>
                          tok.isTrigger ? (
                            <mark
                              key={tok.key}
                              className="rounded px-1 py-0.5 font-semibold"
                              style={{
                                backgroundColor: theme.bgTint,
                                color: theme.textTint,
                              }}
                            >
                              {tok.part}
                            </mark>
                          ) : (
                            <span key={tok.key}>{tok.part}</span>
                          )
                        )}
                      </p>
                    </div>

                    {error && (
                      <p className="mt-2 text-xs text-[#EF4444]">{error}</p>
                    )}
                  </div>

                  {/* Key Signals + Primary CTA */}
                  <div
                    className={`mt-5 flex flex-wrap items-center justify-between gap-4 border-t pt-4 ${
                      isDark ? "border-white/[0.08]" : "border-[#E2E8F0]"
                    }`}
                  >
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className={`mr-1 text-[11px] font-medium ${mutedText}`}>
                        Top Signals:
                      </span>
                      {result.topDrivers.length > 0 ? (
                        result.topDrivers.slice(0, 4).map((driver) => (
                          <span
                            key={driver.term}
                            className="inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium"
                            style={{
                              backgroundColor: theme.bgTint,
                              borderColor: theme.borderTint,
                              color: theme.textTint,
                            }}
                          >
                            <span>{driver.term}</span>
                            <span className="opacity-70">
                              +{driver.weight.toFixed(2)}
                            </span>
                          </span>
                        ))
                      ) : (
                        <span className={`text-xs ${mutedText}`}>
                          No strong vocabulary triggers
                        </span>
                      )}
                    </div>

                    <button
                      type="button"
                      disabled={isAnalyzing}
                      onClick={() => analyzeText(inputText)}
                      className={`inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 ${
                        isDark
                          ? "bg-white text-[#111827] hover:bg-slate-200"
                          : "bg-[#111827] text-white hover:bg-[#1E293B]"
                      }`}
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      {isAnalyzing ? "Analyzing..." : "Analyze Emotion"}
                    </button>
                  </div>
                </div>

                {/* Primary Emotion Readout Card (Tinted Header + Polarity Bar) */}
                <div
                  className={`flex flex-col justify-between overflow-hidden rounded-2xl border lg:col-span-5 ${surfaceCard}`}
                >
                  {/* Softly Tinted Top Banner */}
                  <div
                    className="border-b p-6"
                    style={{
                      backgroundColor: isDark ? "rgba(255,255,255,0.02)" : theme.bgTint,
                      borderColor: isDark ? "rgba(255,255,255,0.07)" : theme.borderTint,
                    }}
                  >
                    <div className="flex items-start justify-between gap-4">
                      <div>
                        <span
                          className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider"
                          style={{
                            backgroundColor: isDark ? theme.bgTint : "#FFFFFF",
                            borderColor: theme.borderTint,
                            color: theme.textTint,
                          }}
                        >
                          <span
                            className="h-1.5 w-1.5 rounded-full"
                            style={{ backgroundColor: theme.color }}
                          />
                          Primary Prediction
                        </span>
                        <h2
                          className="mt-3 text-3xl font-bold tracking-tight"
                          style={{ color: isDark ? "#FFFFFF" : "#111827" }}
                        >
                          {theme.label}
                        </h2>
                        <p className={`mt-1.5 max-w-xs text-xs leading-relaxed ${mutedText}`}>
                          {theme.tagline}
                        </p>
                      </div>

                      <ConfidenceRing
                        percentage={result.confidence}
                        color={theme.color}
                      />
                    </div>
                  </div>

                  {/* Polarity Balance Bar + Metadata */}
                  <div className="space-y-5 p-6">
                    <div>
                      <div className="mb-2 flex items-center justify-between text-xs">
                        <span className="font-medium">Sentiment Polarity Split</span>
                        <span className={`font-mono text-[11px] tabular-nums ${mutedText}`}>
                          {polarity.positive}% Pos • {polarity.negative}% Neg
                        </span>
                      </div>
                      <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-[#E2E8F0]">
                        <div
                          className="h-full bg-[#10B981] transition-all duration-500"
                          style={{ width: `${polarity.positive}%` }}
                          title={`Positive (Joy + Love): ${polarity.positive}%`}
                        />
                        <div
                          className="h-full bg-[#6366F1] transition-all duration-500"
                          style={{ width: `${polarity.neutral}%` }}
                          title={`Surprise: ${polarity.neutral}%`}
                        />
                        <div
                          className="h-full bg-[#EF4444] transition-all duration-500"
                          style={{ width: `${polarity.negative}%` }}
                          title={`Negative (Anger + Sadness + Fear): ${polarity.negative}%`}
                        />
                      </div>
                      <div className={`mt-2 flex items-center gap-4 text-[11px] ${mutedText}`}>
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-full bg-[#10B981]" />
                          Positive
                        </span>
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-full bg-[#6366F1]" />
                          Surprise
                        </span>
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-full bg-[#EF4444]" />
                          Negative
                        </span>
                      </div>
                    </div>

                    <div
                      className={`grid grid-cols-3 divide-x rounded-xl border py-3 ${
                        isDark
                          ? "divide-white/[0.07] border-white/[0.07] bg-[#0D1017]"
                          : "divide-[#E2E8F0] border-[#E2E8F0] bg-[#F8FAFC]"
                      }`}
                    >
                      <div className="px-3.5">
                        <div className={`text-[10px] font-medium uppercase tracking-wider ${mutedText}`}>
                          Runner-Up
                        </div>
                        <div className="mt-1 text-xs font-semibold tabular-nums">
                          {EMOTION_THEMES[runnerUp.emotion].label} (
                          {runnerUp.percentage}%)
                        </div>
                      </div>
                      <div className="px-3.5">
                        <div className={`text-[10px] font-medium uppercase tracking-wider ${mutedText}`}>
                          Vocab Match
                        </div>
                        <div className="mt-1 font-mono text-xs font-semibold tabular-nums">
                          {result.matchedTermsCount} terms
                        </div>
                      </div>
                      <div className="px-3.5">
                        <div className={`text-[10px] font-medium uppercase tracking-wider ${mutedText}`}>
                          Tokens
                        </div>
                        <div className="mt-1 font-mono text-xs font-semibold tabular-nums">
                          {result.tokenCount} words
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {/* Bottom Analytics Row */}
              <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {/* Probability Distribution (Distinct Tasteful Colors) */}
                <div className={`rounded-2xl border p-6 lg:col-span-4 ${surfaceCard}`}>
                  <h3 className="text-sm font-semibold">Class Probabilities</h3>
                  <p className={`text-xs ${mutedText}`}>
                    Softmax distribution across all 6 classes
                  </p>

                  <div className="mt-5 space-y-3.5">
                    {result.probabilities.map((item) => {
                      const eTheme = EMOTION_THEMES[item.emotion];
                      return (
                        <div key={item.emotion}>
                          <div className="mb-1.5 flex items-center justify-between text-xs">
                            <span className="flex items-center gap-2 font-medium">
                              <span
                                className="h-2 w-2 rounded-full"
                                style={{ backgroundColor: eTheme.color }}
                              />
                              {eTheme.label}
                            </span>
                            <span className={`font-mono tabular-nums ${mutedText}`}>
                              {item.percentage.toFixed(1)}%
                            </span>
                          </div>
                          <div
                            className={`h-2 w-full overflow-hidden rounded-full ${
                              isDark ? "bg-white/[0.06]" : "bg-[#F1F5F9]"
                            }`}
                          >
                            <div
                              className="h-full rounded-full transition-all duration-500 ease-out"
                              style={{
                                width: `${Math.max(3, item.percentage)}%`,
                                backgroundColor: eTheme.color,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Radar Chart */}
                <div
                  className={`flex flex-col justify-between rounded-2xl border p-6 lg:col-span-4 ${surfaceCard}`}
                >
                  <div>
                    <h3 className="text-sm font-semibold">Emotional Spectrum</h3>
                    <p className={`text-xs ${mutedText}`}>
                      6-axis probability geometry
                    </p>
                  </div>
                  <div className="my-2">
                    <EmotionRadarChart
                      probabilities={result.probabilities}
                      accentColor={theme.color}
                    />
                  </div>
                </div>

                {/* Recent Analyses Feed */}
                <div
                  className={`flex flex-col rounded-2xl border p-6 lg:col-span-4 ${surfaceCard}`}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <History className={`h-4 w-4 ${mutedText}`} />
                      <h3 className="text-sm font-semibold">Recent Analyses</h3>
                    </div>
                    {history.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setHistory([])}
                        className={`inline-flex items-center gap-1 text-[11px] font-medium transition hover:text-[#EF4444] ${mutedText}`}
                      >
                        <Trash2 className="h-3 w-3" />
                        Clear
                      </button>
                    )}
                  </div>

                  <div className="mt-4 max-h-[250px] flex-1 space-y-2.5 overflow-y-auto pr-1">
                    {history.length === 0 ? (
                      <div
                        className={`flex h-36 items-center justify-center rounded-xl border border-dashed text-xs ${mutedText}`}
                      >
                        No analyses recorded yet.
                      </div>
                    ) : (
                      history.map((item) => {
                        const hTheme = EMOTION_THEMES[item.prediction];
                        return (
                          <button
                            key={item.id}
                            type="button"
                            onClick={() => {
                              setInputText(item.text);
                              setResult(item);
                            }}
                            className={`w-full rounded-xl border p-3 text-left transition ${
                              isDark
                                ? "border-white/[0.07] bg-[#0D1017] hover:border-white/20"
                                : "border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#CBD5E1] hover:bg-white"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span
                                className="inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[10px] font-semibold"
                                style={{
                                  backgroundColor: hTheme.bgTint,
                                  borderColor: hTheme.borderTint,
                                  color: hTheme.textTint,
                                }}
                              >
                                <span
                                  className="h-1.5 w-1.5 rounded-full"
                                  style={{ backgroundColor: hTheme.color }}
                                />
                                {hTheme.label}
                              </span>
                              <span className={`font-mono text-[10px] tabular-nums ${mutedText}`}>
                                {item.confidence.toFixed(1)}% • {item.timestamp}
                              </span>
                            </div>
                            <p className="mt-1.5 line-clamp-2 text-xs">
                              {item.text}
                            </p>
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>
              </section>
            </>
          )}

          {activeTab === "batch" && (
            <section className="space-y-5">
              <div className={`rounded-2xl border p-6 ${surfaceCard}`}>
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h2 className="text-base font-semibold">
                      Batch Emotion Processor
                    </h2>
                    <p className={`text-xs ${mutedText}`}>
                      Paste up to 25 sentences (one per line) to classify
                      feedback or messages in parallel.
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={isBatchRunning}
                    onClick={runBatchAnalysis}
                    className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition disabled:opacity-50 ${
                      isDark
                        ? "bg-white text-[#111827] hover:bg-slate-200"
                        : "bg-[#111827] text-white hover:bg-[#1E293B]"
                    }`}
                  >
                    <Layers className="h-4 w-4" />
                    {isBatchRunning ? "Processing..." : "Run Batch Analysis"}
                  </button>
                </div>

                <textarea
                  value={batchInput}
                  onChange={(e) => setBatchInput(e.target.value)}
                  rows={6}
                  className={`mt-4 w-full rounded-xl border p-4 font-mono text-xs leading-relaxed focus:outline-none ${
                    isDark
                      ? "border-white/10 bg-[#0D1017] text-white"
                      : "border-[#E2E8F0] bg-[#F8FAFC] text-[#111827] focus:border-[#111827] focus:bg-white"
                  }`}
                />
              </div>

              {batchResults.length > 0 && (
                <div className={`overflow-hidden rounded-2xl border ${surfaceCard}`}>
                  <div
                    className={`border-b px-6 py-4 ${
                      isDark ? "border-white/[0.08]" : "border-[#E2E8F0]"
                    }`}
                  >
                    <h3 className="text-sm font-semibold">
                      Batch Results ({batchResults.length} items)
                    </h3>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead
                        className={`border-b ${
                          isDark
                            ? "border-white/[0.08] bg-white/[0.02] text-slate-400"
                            : "border-[#E2E8F0] bg-[#F8FAFC] text-[#64748B]"
                        }`}
                      >
                        <tr>
                          <th className="px-6 py-3 font-medium">Input Text</th>
                          <th className="px-6 py-3 font-medium">Emotion</th>
                          <th className="px-6 py-3 font-medium">Confidence</th>
                          <th className="px-6 py-3 font-medium">Top Signal</th>
                        </tr>
                      </thead>
                      <tbody
                        className={`divide-y ${
                          isDark ? "divide-white/[0.06]" : "divide-[#E2E8F0]"
                        }`}
                      >
                        {batchResults.map((row, i) => {
                          const rTheme = EMOTION_THEMES[row.prediction];
                          return (
                            <tr key={i}>
                              <td className="max-w-md px-6 py-3.5">{row.text}</td>
                              <td className="px-6 py-3.5">
                                <span
                                  className="inline-flex items-center gap-1.5 rounded-md border px-2.5 py-0.5 text-[11px] font-semibold"
                                  style={{
                                    backgroundColor: rTheme.bgTint,
                                    borderColor: rTheme.borderTint,
                                    color: rTheme.textTint,
                                  }}
                                >
                                  <span
                                    className="h-1.5 w-1.5 rounded-full"
                                    style={{ backgroundColor: rTheme.color }}
                                  />
                                  {rTheme.label}
                                </span>
                              </td>
                              <td className="px-6 py-3.5 font-mono tabular-nums">
                                {row.confidence.toFixed(1)}%
                              </td>
                              <td className={`px-6 py-3.5 font-mono ${mutedText}`}>
                                {row.topDrivers[0]?.term ?? "—"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>
          )}

          {activeTab === "telemetry" && (
            <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <div className={`rounded-2xl border p-6 ${surfaceCard}`}>
                <h2 className="text-base font-semibold">
                  ML Pipeline Architecture
                </h2>
                <p className={`mt-1 text-xs ${mutedText}`}>
                  Ported directly from your scikit-learn model for zero-cold-start
                  Vercel Serverless execution.
                </p>

                <dl className="mt-5 space-y-2.5 text-xs">
                  <div className={`flex justify-between rounded-xl border px-4 py-3 ${innerBox}`}>
                    <dt className={mutedText}>Vectorizer</dt>
                    <dd className="font-mono font-medium">
                      TfidfVectorizer (1–2 n-grams, L2 norm)
                    </dd>
                  </div>
                  <div className={`flex justify-between rounded-xl border px-4 py-3 ${innerBox}`}>
                    <dt className={mutedText}>Vocabulary Size</dt>
                    <dd className="font-mono font-medium">10,000 terms</dd>
                  </div>
                  <div className={`flex justify-between rounded-xl border px-4 py-3 ${innerBox}`}>
                    <dt className={mutedText}>Classifier</dt>
                    <dd className="font-mono font-medium">
                      LogisticRegression (Multinomial Softmax)
                    </dd>
                  </div>
                  <div className={`flex justify-between rounded-xl border px-4 py-3 ${innerBox}`}>
                    <dt className={mutedText}>Target Classes</dt>
                    <dd className="font-mono font-medium">
                      anger, fear, joy, love, sadness, surprise
                    </dd>
                  </div>
                </dl>
              </div>

              <div className={`rounded-2xl border p-6 ${surfaceCard}`}>
                <div className="flex items-center justify-between">
                  <div>
                    <h2 className="text-base font-semibold">REST API Endpoint</h2>
                    <p className={`mt-1 text-xs ${mutedText}`}>
                      Call <code className="font-mono">POST /api/predict</code>{" "}
                      from any client or webhook.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={handleCopyCurl}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      isDark
                        ? "border-white/10 bg-white/[0.05] text-slate-200 hover:bg-white/10"
                        : "border-[#E2E8F0] bg-[#F8FAFC] text-[#334155] hover:bg-[#F1F5F9]"
                    }`}
                  >
                    {copiedCode ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-[#10B981]" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5" />
                        Copy cURL
                      </>
                    )}
                  </button>
                </div>

                <pre className="mt-4 overflow-x-auto rounded-xl bg-[#0F1115] p-4 font-mono text-xs leading-relaxed text-zinc-200">
{`curl -X POST https://your-app.vercel.app/api/predict \\
  -H "Content-Type: application/json" \\
  -d '{"text": "I am so excited about this launch!"}'`}
                </pre>
              </div>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}
