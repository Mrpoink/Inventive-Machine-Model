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
  const selected =
    highlightCluster === "all" ? null : Number(highlightCluster);

  const layout = useMemo(() => {
    // Always frame the full space so filtering does not jump the axes
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const [x0, x1] = extent(xs.length ? xs : [0, 1]);
    const [y0, y1] = extent(ys.length ? ys : [0, 1]);
    const width = 640;
    const height = 360;
    const pad = { top: 16, right: 16, bottom: 36, left: 44 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;
    const sx = (x: number) => pad.left + ((x - x0) / (x1 - x0 || 1)) * innerW;
    const sy = (y: number) => pad.top + (1 - (y - y0) / (y1 - y0 || 1)) * innerH;
    return { width, height, pad, sx, sy };
  }, [points]);

  const ordered = useMemo(() => {
    if (selected == null) return points;
    // Draw muted points first, selected on top
    return [
      ...points.filter((p) => p.true_cluster !== selected),
      ...points.filter((p) => p.true_cluster === selected),
    ];
  }, [points, selected]);

  const activeCount =
    selected == null
      ? points.length
      : points.filter((p) => p.true_cluster === selected).length;

  return (
    <div className="w-full overflow-hidden">
      <svg
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        className="h-auto w-full"
        role="img"
        aria-label={
          selected == null
            ? `PCA scatter of all ${activeCount} embeddings`
            : `PCA scatter highlighting cluster ${selected} (${activeCount} tokens)`
        }
        data-active-cluster={selected == null ? "all" : String(selected)}
        data-active-count={activeCount}
      >
        <rect
          x={0}
          y={0}
          width={layout.width}
          height={layout.height}
          fill="transparent"
        />
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const x =
            layout.pad.left +
            t * (layout.width - layout.pad.left - layout.pad.right);
          const y =
            layout.pad.top +
            t * (layout.height - layout.pad.top - layout.pad.bottom);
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
        {ordered.map((p) => {
          const isActive = selected == null || p.true_cluster === selected;
          const color = CLUSTER_COLORS[p.true_cluster % CLUSTER_COLORS.length];
          return (
            <g
              key={p.token_id}
              opacity={isActive ? 1 : 0.14}
              data-cluster={p.true_cluster}
              data-active={isActive ? "true" : "false"}
            >
              <circle
                cx={layout.sx(p.x)}
                cy={layout.sy(p.y)}
                r={isActive ? 8 : 5}
                fill={color}
                stroke="rgba(7,17,14,0.85)"
                strokeWidth={isActive ? 1.5 : 1}
              >
                <title>{`token ${p.token_id} · c${p.true_cluster}/s${p.true_slot} · [${p.pred_code.join(",")}]`}</title>
              </circle>
              {isActive ? (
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
              ) : null}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
