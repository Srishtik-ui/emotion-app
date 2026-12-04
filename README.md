# EmotiSense AI — Emotion Detection Dashboard

A professional, Dribbble-inspired NLP Emotion Detection Dashboard built with **Next.js (App Router)**, **Tailwind CSS**, and **TypeScript**, powered by the exact trained `TfidfVectorizer` + `LogisticRegression` model from [Srishtik-ui/emotion-app](https://github.com/Srishtik-ui/emotion-app).

## Features
- **Live Emotion Analyzer**: Real-time classification across 6 emotions (`joy`, `love`, `surprise`, `fear`, `sadness`, `anger`) with confidence ring and runner-up breakdown.
- **Explainable AI Signals**: Highlights exact unigrams and bigrams driving each prediction.
- **Emotional Spectrum Radar & Distribution**: Interactive 6-axis SVG radar chart and probability bars.
- **Batch Processor**: Analyze up to 25 sentences at once in a clean results table.
- **Vercel-Ready Serverless API**: `POST /api/predict` runs exact TF-IDF + Softmax inference in TypeScript with ~1–2ms latency and zero Python dependency bloat.

## Deploy to Vercel

1. Push this repository to GitHub (`Srishtik-ui/emotion-app`).
2. Import the repository in [Vercel](https://vercel.com/new) — Next.js is auto-detected with zero extra configuration.
3. Or deploy from the CLI:
   ```bash
   npx vercel --prod
   ```

## Local Development

```bash
npm install
npm run dev
```
