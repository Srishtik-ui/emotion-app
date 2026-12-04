import modelData from "@/data/emotion_model.json";

export type EmotionLabel = "anger" | "fear" | "joy" | "love" | "sadness" | "surprise";

export interface EmotionProbability {
  emotion: EmotionLabel;
  probability: number;
  percentage: number;
}

export interface TokenContribution {
  term: string;
  weight: number;
}

export interface EmotionPredictionResult {
  text: string;
  prediction: EmotionLabel;
  confidence: number;
  probabilities: EmotionProbability[];
  topDrivers: TokenContribution[];
  matchedTermsCount: number;
  tokenCount: number;
  latencyMs: number;
}

interface SerializedModel {
  classes: EmotionLabel[];
  intercept: number[];
  idf: number[];
  vocab: Record<string, number>;
  coef: number[][];
}

const model = modelData as SerializedModel;

const TOKEN_REGEX = /[\p{L}\p{N}_]{2,}/gu;

/**
 * Tokenizes text using the exact equivalent of scikit-learn's
 * `token_pattern='(?u)\\b\\w\\w+\\b'` with `lowercase=True` and `ngram_range=(1, 2)`.
 */
function extractNgrams(text: string): { tokens: string[]; ngrams: string[] } {
  const lower = text.toLowerCase();
  const tokens = lower.match(TOKEN_REGEX) ?? [];
  const ngrams: string[] = [...tokens];

  for (let i = 0; i < tokens.length - 1; i++) {
    ngrams.push(`${tokens[i]} ${tokens[i + 1]}`);
  }

  return { tokens, ngrams };
}

/**
 * Runs exact TF-IDF vectorization + LogisticRegression softmax inference
 * matching `tfidf_vectorizer.pkl` and `emotion_model.pkl`.
 */
export function predictEmotion(text: string): EmotionPredictionResult {
  const start = performance.now();
  const { tokens, ngrams } = extractNgrams(text);

  // 1. Term frequency over known vocabulary
  const tfMap = new Map<number, { term: string; tf: number }>();
  for (const gram of ngrams) {
    const idx = model.vocab[gram];
    if (idx !== undefined) {
      const existing = tfMap.get(idx);
      if (existing) {
        existing.tf += 1;
      } else {
        tfMap.set(idx, { term: gram, tf: 1 });
      }
    }
  }

  // 2. Multiply by IDF and compute L2 norm
  const tfidfEntries: Array<{ idx: number; term: string; value: number }> = [];
  let normSq = 0;

  for (const [idx, { term, tf }] of tfMap.entries()) {
    const val = tf * model.idf[idx];
    tfidfEntries.push({ idx, term, value: val });
    normSq += val * val;
  }

  const norm = Math.sqrt(normSq);
  if (norm > 0) {
    for (const entry of tfidfEntries) {
      entry.value /= norm;
    }
  }

  // 3. Compute class logits: intercept[c] + dot(tfidf, coef[c])
  const numClasses = model.classes.length;
  const logits = new Array<number>(numClasses);

  for (let c = 0; c < numClasses; c++) {
    let sum = model.intercept[c];
    const weights = model.coef[c];
    for (const entry of tfidfEntries) {
      sum += entry.value * weights[entry.idx];
    }
    logits[c] = sum;
  }

  // 4. Softmax
  const maxLogit = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - maxLogit));
  const sumExp = exps.reduce((acc, v) => acc + v, 0);
  const probs = exps.map((e) => e / sumExp);

  // 5. Rank probabilities
  const probabilities: EmotionProbability[] = model.classes
    .map((emotion, i) => ({
      emotion,
      probability: probs[i],
      percentage: Number((probs[i] * 100).toFixed(2)),
    }))
    .sort((a, b) => b.probability - a.probability);

  const top = probabilities[0];
  const predictedClassIdx = model.classes.indexOf(top.emotion);
  const predictedWeights = model.coef[predictedClassIdx];

  // 6. Compute top contributing terms for explainability
  const topDrivers: TokenContribution[] = tfidfEntries
    .map((entry) => ({
      term: entry.term,
      weight: Number((entry.value * predictedWeights[entry.idx]).toFixed(4)),
    }))
    .filter((d) => d.weight > 0)
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 6);

  const latencyMs = Number((performance.now() - start).toFixed(2));

  return {
    text,
    prediction: top.emotion,
    confidence: top.percentage,
    probabilities,
    topDrivers,
    matchedTermsCount: tfidfEntries.length,
    tokenCount: tokens.length,
    latencyMs,
  };
}
