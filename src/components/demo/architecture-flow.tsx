"use client";

import { useEffect, useState } from "react";

const STAGES = [
  { id: "in", label: "Features", sub: "raw input" },
  { id: "front", label: "Front MLP", sub: "choose cluster" },
  { id: "split", label: "Split", sub: "cluster · position" },
  { id: "bottle", label: "5×5 funnel", sub: "shared codes" },
  { id: "emb", label: "Embedding", sub: "C + slot" },
];

export function ArchitectureFlow() {
  const [active, setActive] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => {
      setActive((a) => (a + 1) % STAGES.length);
    }, 1600);
    return () => window.clearInterval(id);
  }, []);

  return (
    <div className="relative w-full overflow-hidden rounded-none border border-[var(--ink-line)] bg-[var(--ink-panel)]/70 p-4 backdrop-blur-sm sm:p-6">
      <div className="pointer-events-none absolute inset-0 opacity-40 [background-image:radial-gradient(circle_at_1px_1px,rgba(255,255,255,0.09)_1px,transparent_0)] [background-size:18px_18px]" />
      <div className="relative flex flex-col gap-3 sm:flex-row sm:items-stretch sm:justify-between sm:gap-2">
        {STAGES.map((stage, i) => {
          const on = i === active;
          return (
            <div key={stage.id} className="flex flex-1 items-center gap-2 sm:flex-col sm:gap-3">
              <div
                className={[
                  "flex h-14 w-full flex-col justify-center border px-3 transition-all duration-500 sm:h-24",
                  on
                    ? "border-[var(--ember)] bg-[var(--ember)]/15 shadow-[0_0_0_1px_var(--ember)]"
                    : "border-[var(--ink-line)] bg-black/20",
                ].join(" ")}
              >
                <span
                  className={[
                    "font-[family-name:var(--font-display)] text-sm tracking-wide sm:text-base",
                    on ? "text-[var(--ember)]" : "text-[var(--ink-mute)]",
                  ].join(" ")}
                >
                  {stage.label}
                </span>
                <span className="text-[11px] uppercase tracking-[0.14em] text-[var(--ink-faint)]">
                  {stage.sub}
                </span>
              </div>
              {i < STAGES.length - 1 ? (
                <div
                  className={[
                    "hidden h-px w-full transition-colors duration-500 sm:block",
                    i < active ? "bg-[var(--ember)]" : "bg-[var(--ink-line)]",
                  ].join(" ")}
                  aria-hidden
                />
              ) : null}
            </div>
          );
        })}
      </div>
      <p className="relative mt-4 font-mono text-[11px] leading-relaxed text-[var(--ink-faint)] sm:text-xs">
        Nondeterministic match: each of 5 axes samples 5 options via Gumbel-Softmax.
        Same option set for every cluster → shared within-cluster geometry.
      </p>
    </div>
  );
}
