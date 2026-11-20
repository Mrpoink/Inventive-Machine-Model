"use client";

import { useMemo } from "react";

import type { TrainRow } from "@/lib/results";

type Props = {
  history: TrainRow[];
};

export function TrainingChart({ history }: Props) {
  const layout = useMemo(() => {
    const width = 640;
    const height = 300;
    const pad = { top: 18, right: 48, bottom: 36, left: 44 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;

    const steps = history.map((h) => h.step);
    const losses = history.map((h) => h.loss);
    const accs = history.map((h) => h.token_acc * 100);

    const minStep = Math.min(...steps, 0);
    const maxStep = Math.max(...steps, 1);
    const maxLoss = Math.max(...losses, 1);
    const minLoss = 0;

    const sx = (step: number) =>
      pad.left + ((step - minStep) / (maxStep - minStep || 1)) * innerW;
    const syLoss = (loss: number) =>
      pad.top + (1 - (loss - minLoss) / (maxLoss - minLoss || 1)) * innerH;
    const syAcc = (acc: number) =>
      pad.top + (1 - acc / 100) * innerH;

    const lossPath = history
      .map((h, i) => `${i === 0 ? "M" : "L"} ${sx(h.step)} ${syLoss(h.loss)}`)
      .join(" ");
    const accPath = history
      .map(
        (h, i) =>
          `${i === 0 ? "M" : "L"} ${sx(h.step)} ${syAcc(h.token_acc * 100)}`
      )
      .join(" ");

    const phaseBreak = history.find((h) => h.phase === "transformer")?.step;

    return {
      width,
      height,
      pad,
      sx,
      syLoss,
      syAcc,
      lossPath,
      accPath,
      maxLoss,
      maxStep,
      phaseBreak,
      accs,
    };
  }, [history]);

  if (!history.length) {
    return (
      <p className="py-8 text-center font-mono text-xs text-[var(--ink-faint)]">
        No training history yet.
      </p>
    );
  }

  return (
    <div className="w-full">
      <div className="mb-2 flex flex-wrap gap-4 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-faint)]">
        <span className="inline-flex items-center gap-2">
          <span className="inline-block h-0.5 w-4 bg-[var(--ember)]" /> Loss
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="inline-block h-0.5 w-4 bg-[var(--mint)]" /> Accuracy %
        </span>
      </div>
      <svg
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        className="h-auto w-full"
        role="img"
        aria-label="Training loss and accuracy over steps"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y =
            layout.pad.top +
            t * (layout.height - layout.pad.top - layout.pad.bottom);
          return (
            <line
              key={t}
              x1={layout.pad.left}
              x2={layout.width - layout.pad.right}
              y1={y}
              y2={y}
              stroke="rgba(255,255,255,0.08)"
            />
          );
        })}
        {layout.phaseBreak != null ? (
          <g>
            <line
              x1={layout.sx(layout.phaseBreak)}
              x2={layout.sx(layout.phaseBreak)}
              y1={layout.pad.top}
              y2={layout.height - layout.pad.bottom}
              stroke="rgba(240,163,94,0.35)"
              strokeDasharray="4 4"
            />
            <text
              x={layout.sx(layout.phaseBreak) + 6}
              y={layout.pad.top + 12}
              fill="#f0a35e"
              fontSize="10"
              fontFamily="ui-monospace, monospace"
            >
              transformer
            </text>
          </g>
        ) : null}
        <path
          d={layout.lossPath}
          fill="none"
          stroke="#f0a35e"
          strokeWidth={2.25}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        <path
          d={layout.accPath}
          fill="none"
          stroke="#5ec2a8"
          strokeWidth={2.25}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        <text
          x={layout.pad.left}
          y={layout.pad.top - 4}
          fill="#8a9a94"
          fontSize="10"
          fontFamily="ui-monospace, monospace"
        >
          {layout.maxLoss.toFixed(1)}
        </text>
        <text
          x={layout.width - layout.pad.right}
          y={layout.pad.top - 4}
          textAnchor="end"
          fill="#8a9a94"
          fontSize="10"
          fontFamily="ui-monospace, monospace"
        >
          100%
        </text>
        <text
          x={layout.pad.left}
          y={layout.height - 10}
          fill="#6d7f78"
          fontSize="10"
          fontFamily="ui-monospace, monospace"
        >
          step 0
        </text>
        <text
          x={layout.width - layout.pad.right}
          y={layout.height - 10}
          textAnchor="end"
          fill="#6d7f78"
          fontSize="10"
          fontFamily="ui-monospace, monospace"
        >
          {layout.maxStep}
        </text>
      </svg>
    </div>
  );
}
