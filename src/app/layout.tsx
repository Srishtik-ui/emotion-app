import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EmotiSense — Emotion Analytics Dashboard",
  description:
    "NLP Emotion Analytics Dashboard powered by TF-IDF & Logistic Regression. Ready for Vercel deployment.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#f7f8fa] font-sans text-[#111827] antialiased selection:bg-slate-900 selection:text-white">
        {children}
      </body>
    </html>
  );
}
