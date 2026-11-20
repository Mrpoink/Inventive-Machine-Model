"use client";

import { useMemo } from "react";

import { CLUSTER_COLORS, type TokenPoint } from "@/lib/results";

type Props = {
  points: TokenPoint[];
  highlightCluster: number | "all";
};

function extent(values: number[], pad = 0.12): [number, number] {
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) {
    return [min - 1, max + 1];
  }
  const span = max - min;
  return [min - span * pad, max + span * pad];
}

export function EmbeddingScatter({ points, highlightCluster }: Props) {
  const visible = useMemo(
    () =>
      highlightCluster === "all"
        ? points
        : points.filter((p) => p.true_cluster === highlightCluster),
    [points, highlightCluster]
  );

  const layout = useMemo(() => {
    const xs = visible.map((p) => p.x);
    const ys = visible.map((p) => p.y);
    const [x0, x1] = extent(xs.length ? xs : [0, 1]);
    const [y0, y1] = extent(ys.length ? ys : [0, 1]);
    const width = 640;
    const height = 360;
    const pad = { top: 16, right: 16, bottom: 36, left: 44 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;
    const sx = (x: number) => pad.left + ((x - x0) / (x1 - x0 || 1)) * innerW;
    const sy = (y: number) => pad.top + (1 - (y - y0) / (y1 - y0 || 1)) * innerH;
    return { width, height, pad, sx, sy, x0, x1, y0, y1 };
  }, [visible]);

  return (
    <div className="w-full overflow-hidden">
      <svg
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        className="h-auto w-full"
        role="img"
        aria-label="PCA scatter of invented embeddings"
      >
        <rect
          x={0}
          y={0}
          width={layout.width}
          height={layout.height}
          fill="transparent"
        />
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const x = layout.pad.left + t * (layout.width - layout.pad.left - layout.pad.right);
          const y = layout.pad.top + t * (layout.height - layout.pad.top - layout.pad.bottom);
          return (
            <g key={t}>
              <line
                x1={x}
                x2={x}
                y1={layout.pad.top}
                y2={layout.height - layout.pad.bottom}
                stroke="rgba(255,255,255,0.08)"
              />
              <line
                x1={layout.pad.left}
                x2={layout.width - layout.pad.right}
                y1={y}
                y2={y}
                stroke="rgba(255,255,255,0.08)"
              />
            </g>
          );
        })}
        <text
          x={layout.width / 2}
          y={layout.height - 8}
          textAnchor="middle"
          fill="#6d7f78"
          fontSize="11"
          fontFamily="ui-monospace, monospace"
        >
          PC1
        </text>
        <text
          x={14}
          y={layout.height / 2}
          textAnchor="middle"
          fill="#6d7f78"
          fontSize="11"
          fontFamily="ui-monospace, monospace"
          transform={`rotate(-90 14 ${layout.height / 2})`}
        >
          PC2
        </text>
        {visible.map((p) => (
          <g key={p.token_id}>
            <circle
              cx={layout.sx(p.x)}
              cy={layout.sy(p.y)}
              r={7}
              fill={CLUSTER_COLORS[p.true_cluster % CLUSTER_COLORS.length]}
              stroke="rgba(7,17,14,0.85)"
              strokeWidth={1.5}
            >
              <title>{`token ${p.token_id} · c${p.true_cluster}/s${p.true_slot} · [${p.pred_code.join(",")}]`}</title>
            </circle>
            <text
              x={layout.sx(p.x)}
              y={layout.sy(p.y) + 3.5}
              textAnchor="middle"
              fill="#07110e"
              fontSize="8"
              fontFamily="ui-monospace, monospace"
              fontWeight={600}
              pointerEvents="none"
            >
              {p.true_slot}
            </text>
          </g>
        ))}
      </svg>
      {!visible.length ? (
        <p className="py-8 text-center font-mono text-xs text-[var(--ink-faint)]">
          No points for this filter.
        </p>
      ) : null}
    </div>
  );
}
