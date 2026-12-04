import type { EmotionLabel } from "./emotion-engine";

export interface EmotionTheme {
  label: string;
  color: string;
  bgTint: string;
  borderTint: string;
  textTint: string;
  tagline: string;
}

export const EMOTION_THEMES: Record<EmotionLabel, EmotionTheme> = {
  joy: {
    label: "Joy",
    color: "#10B981",
    bgTint: "#ECFDF5",
    borderTint: "#A7F3D0",
    textTint: "#047857",
    tagline: "Positive, upbeat, or celebratory tone detected.",
  },
  love: {
    label: "Love",
    color: "#EC4899",
    bgTint: "#FDF2F8",
    borderTint: "#FBCFE8",
    textTint: "#BE185D",
    tagline: "Warmth, affection, or strong appreciation detected.",
  },
  surprise: {
    label: "Surprise",
    color: "#6366F1",
    bgTint: "#EEF2FF",
    borderTint: "#C7D2FE",
    textTint: "#4338CA",
    tagline: "Unexpected reaction or sudden astonishment.",
  },
  fear: {
    label: "Fear",
    color: "#0EA5E9",
    bgTint: "#F0F9FF",
    borderTint: "#BAE6FD",
    textTint: "#0369A1",
    tagline: "Apprehension, concern, or anxious phrasing.",
  },
  sadness: {
    label: "Sadness",
    color: "#3B82F6",
    bgTint: "#EFF6FF",
    borderTint: "#BFDBFE",
    textTint: "#1D4ED8",
    tagline: "Disappointment, melancholy, or low-energy tone.",
  },
  anger: {
    label: "Anger",
    color: "#EF4444",
    bgTint: "#FEF2F2",
    borderTint: "#FECACA",
    textTint: "#B91C1C",
    tagline: "Frustration, hostility, or strong dissatisfaction.",
  },
};

export const SAMPLE_PROMPTS: Array<{
  label: string;
  emotion: EmotionLabel;
  text: string;
}> = [
  {
    label: "Joyful",
    emotion: "joy",
    text: "I am so happy and excited about launching this new project today!",
  },
  {
    label: "Affectionate",
    emotion: "love",
    text: "I love spending quiet evenings with my family, it truly warms my heart.",
  },
  {
    label: "Surprised",
    emotion: "surprise",
    text: "Whoa, I never expected them to throw such an amazing surprise party!",
  },
  {
    label: "Anxious",
    emotion: "fear",
    text: "I am terrified of what might happen if the server crashes during the demo.",
  },
  {
    label: "Melancholic",
    emotion: "sadness",
    text: "I feel really sad and lonely after saying goodbye at the airport.",
  },
  {
    label: "Frustrated",
    emotion: "anger",
    text: "This constant delay makes me so angry and completely frustrated!",
  },
];
