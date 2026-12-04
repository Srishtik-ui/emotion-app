import { NextRequest, NextResponse } from "next/server";
import { predictEmotion } from "@/lib/emotion-engine";

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const text = typeof body?.text === "string" ? body.text.trim() : "";

    if (!text) {
      return NextResponse.json(
        { error: "Please provide a non-empty text string to analyze." },
        { status: 400 }
      );
    }

    if (text.length > 5000) {
      return NextResponse.json(
        { error: "Input text must be 5,000 characters or fewer." },
        { status: 400 }
      );
    }

    const result = predictEmotion(text);
    return NextResponse.json(result, { status: 200 });
  } catch {
    return NextResponse.json(
      { error: "Invalid request payload." },
      { status: 400 }
    );
  }
}

export async function GET() {
  return NextResponse.json({
    status: "ok",
    model: "LogisticRegression + TfidfVectorizer (10,000 features, 1-2 ngrams)",
    classes: ["anger", "fear", "joy", "love", "sadness", "surprise"],
  });
}
